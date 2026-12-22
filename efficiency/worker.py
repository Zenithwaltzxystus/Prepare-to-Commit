"""Qwen multimodal Worker for exact prefix reuse on one CUDA device."""

import hashlib
import threading
import time

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from .prefill import Input, Prefix, digest
from .vision_cache import VisionCache


class Worker:
    def __init__(self, model_path, device="cuda:0", max_pixels=602112, max_new_tokens=256):
        self.max_pixels = max_pixels
        self.max_new_tokens = max_new_tokens
        model_path = str(model_path)
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = (
            AutoModelForImageTextToText.from_pretrained(
                model_path,
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                device_map={"": device},
            )
            .eval()
            .requires_grad_(False)
        )
        self.identity = digest(
            {
                "path": model_path,
                "config": self.model.config.to_dict(),
                "generation": self.model.generation_config.to_dict(),
                "dtype": "bfloat16",
                "backend": "sdpa",
            }
        )
        self.vision = VisionCache(self.model.model, self.processor, self.identity, device)
        self.lock = threading.Lock()
        self.prepare_lock = threading.RLock()
        self.generation_waiting = threading.Event()
        self.gpu_spans = []

    def reset(self):
        self.vision.reset()
        self.gpu_spans = []

    @torch.inference_mode()
    def prepare(self, messages, images, times, session, request, max_pixels=None):
        with self.prepare_lock:
            return self._prepare(messages, images, times, session, request, max_pixels)

    def _prepare(self, messages, images, times, session, request, max_pixels=None):
        frames = self.vision.prepare(images, times, max_pixels or self.max_pixels)
        batch, text = self.vision.pack(messages, frames)
        ids = batch["input_ids"]
        types = batch.get("mm_token_type_ids", ids.eq(self.model.config.image_token_id).long())
        batch["mm_token_type_ids"] = types
        pos, _ = self.model.model.get_rope_index(
            ids,
            types,
            image_grid_thw=batch["image_grid_thw"],
            attention_mask=batch.get("attention_mask"),
        )
        positions = torch.cat([torch.arange(ids.shape[1]).reshape(1, 1, -1), pos], dim=0)
        mask = types[0].eq(1).tolist()
        ranges = []
        i = 0
        while i < len(mask):
            if not mask[i]:
                i += 1
                continue
            a = i
            while i < len(mask) and mask[i]:
                i += 1
            ranges.append((a, i))
        assert len(ranges) == len(frames) > 0
        last_end = ranges[-1][1]
        # Include the vision end marker and exclude mutable closing text.
        limit = last_end + int(
            last_end < ids.shape[1] and ids[0, last_end] == self.model.config.vision_end_token_id
        )
        return Input(
            session,
            request,
            batch,
            frames,
            positions,
            ranges,
            limit,
            self.identity,
            hashlib.sha256(text.encode()).hexdigest(),
        )

    @torch.inference_mode()
    def _embedding(self, inp, start, end):
        ids = inp.batch["input_ids"][:, start:end].to(self.device)
        emb = self.model.get_input_embeddings()(ids)
        for (a, b), frame in zip(inp.image_ranges, inp.frames):
            lo, hi = (max(a, start), min(b, end))
            if lo >= hi:
                continue
            feature = self.vision.get([frame]).pooler_output[0]
            assert feature.shape[0] == b - a
            emb[:, lo - start : hi - start] = feature[lo - a : hi - a].to(emb.dtype)
        return emb

    @torch.inference_mode()
    def chunk(self, inp, start, end, prefix=None, phase="prefill"):
        assert 0 <= start < end <= inp.length
        if not (
            (prefix is None and start == 0)
            or (
                prefix is not None
                and prefix.n == start
                and prefix.signature == inp.prefix_signature(start)
            )
        ):
            raise ValueError("Incompatible prefill state")
        with torch.cuda.device(self.device), self.lock:
            t = time.perf_counter()
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            emb = self._embedding(inp, start, end)
            output = self.model.model.language_model(
                inputs_embeds=emb,
                position_ids=inp.positions[:, :, start:end].to(self.device),
                attention_mask=torch.ones((1, end), dtype=torch.long, device=self.device),
                past_key_values=None if prefix is None else prefix.cache,
                use_cache=True,
            )
            b.record()
            b.synchronize()
            self.gpu_spans.append(
                {
                    "phase": phase,
                    "start": t,
                    "end": time.perf_counter(),
                    "cuda_span_ms": a.elapsed_time(b),
                    "tokens": end - start,
                }
            )
        assert output.past_key_values.get_seq_length() == end
        return Prefix(
            end, inp.prefix_signature(end), output.past_key_values, output.last_hidden_state[:, -1:]
        )

    @torch.inference_mode()
    def answer(self, inp, prefix=None, max_new_tokens=None, on_visible=None):
        n = prefix.n if prefix else 0
        if prefix is not None and prefix.signature != inp.prefix_signature(n):
            raise ValueError("Incompatible answer state")
        if n < inp.length:
            prefix = self.chunk(inp, n, inp.length, prefix, "answer_prefill")
        eos = self.model.generation_config.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos or [])
        tokens = []
        first_visible = None
        max_new_tokens = max_new_tokens or self.max_new_tokens
        assert (self.model.generation_config.repetition_penalty or 1.0) == 1.0
        for name in [
            "min_length",
            "min_new_tokens",
            "no_repeat_ngram_size",
            "bad_words_ids",
            "force_words_ids",
            "suppress_tokens",
            "begin_suppress_tokens",
            "forced_bos_token_id",
            "forced_eos_token_id",
        ]:
            assert not getattr(self.model.generation_config, name, None), (
                "Unsupported non-default generation processor",
                name,
            )
        for i in range(max_new_tokens):
            with torch.cuda.device(self.device), self.lock:
                t = time.perf_counter()
                a = torch.cuda.Event(enable_timing=True)
                b = torch.cuda.Event(enable_timing=True)
                a.record()
                logits = self.model.lm_head(prefix.hidden[:, -1])
                token = int(logits.argmax(-1).item())
                b.record()
                b.synchronize()
                self.gpu_spans.append(
                    {
                        "phase": "answer_projection",
                        "start": t,
                        "end": time.perf_counter(),
                        "cuda_span_ms": a.elapsed_time(b),
                        "tokens": 1,
                    }
                )
            tokens.append(token)
            text = self.processor.tokenizer.decode(
                tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            if first_visible is None and text.strip():
                first_visible = time.perf_counter()
                if on_visible:
                    on_visible(first_visible, text)
            if token in eos:
                break
            if i + 1 == max_new_tokens:
                break
            with torch.cuda.device(self.device), self.lock:
                t = time.perf_counter()
                a = torch.cuda.Event(enable_timing=True)
                b = torch.cuda.Event(enable_timing=True)
                a.record()
                spatial = int(inp.positions[1:].max()) + 1 + i
                pos = torch.tensor(
                    [inp.length + i, spatial, spatial, spatial], device=self.device
                ).reshape(4, 1, 1)
                output = self.model.model.language_model(
                    input_ids=torch.tensor([[token]], device=self.device),
                    position_ids=pos,
                    attention_mask=torch.ones(
                        (1, inp.length + i + 1), dtype=torch.long, device=self.device
                    ),
                    past_key_values=prefix.cache,
                    use_cache=True,
                )
                prefix = Prefix(
                    inp.length + i + 1,
                    "decode-only",
                    output.past_key_values,
                    output.last_hidden_state,
                )
                b.record()
                b.synchronize()
                self.gpu_spans.append(
                    {
                        "phase": "answer_decode",
                        "start": t,
                        "end": time.perf_counter(),
                        "cuda_span_ms": a.elapsed_time(b),
                        "tokens": 1,
                    }
                )
        return {
            "text": text,
            "token_ids": tokens,
            "first_visible_at": first_visible,
            "empty_output": first_visible is None,
            "prompt_sha256": inp.prompt_sha256,
            "input_tokens": inp.length,
            "reused_tokens": n,
        }
