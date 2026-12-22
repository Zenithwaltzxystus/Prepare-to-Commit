"""Session-local exact per-frame preprocessing and post-encoder feature caches."""

import collections
import hashlib
from dataclasses import dataclass

import torch
from transformers.feature_extraction_utils import BatchFeature
from transformers.modeling_outputs import BaseModelOutputWithPooling


@dataclass
class Frame:
    image: object
    time: float
    key: str
    pixels: torch.Tensor
    grid: torch.Tensor


class PreparedImageProcessor:
    def __init__(self, original, frames):
        self.original, self.frames = (original, frames)

    def __getattr__(self, k):
        return getattr(self.original, k)

    def __call__(self, *args, **kwargs):
        return BatchFeature(
            {
                "pixel_values": torch.cat([f.pixels for f in self.frames]),
                "image_grid_thw": torch.cat([f.grid for f in self.frames]),
            }
        )


class VisionCache:
    def __init__(self, model, processor, identity, device, capacity=120):
        self.model, self.processor, self.identity, self.device = (
            model,
            processor,
            identity,
            device,
        )
        self.capacity = capacity
        self.processed = collections.OrderedDict()
        self.features = collections.OrderedDict()
        self.encodes = 0
        self.hits = 0

    def reset(self):
        self.processed.clear()
        self.features.clear()
        self.encodes = self.hits = 0

    def prepare(self, images, times, max_pixels):
        if len(images) != len(times):
            raise ValueError("Pass one timestamp per image")
        frames = []
        for im, t in zip(images, times):
            rgb = im.convert("RGB")
            key = hashlib.sha256(
                rgb.tobytes() + str((rgb.size, float(t), 4096, max_pixels, self.identity)).encode()
            ).hexdigest()
            if key not in self.processed:
                p = self.processor.image_processor(
                    images=[rgb], min_pixels=4096, max_pixels=max_pixels, return_tensors="pt"
                )
                self.processed[key] = (p.pixel_values, p.image_grid_thw)
            self.processed.move_to_end(key)
            pixels, grid = self.processed[key]
            frames.append(Frame(rgb, float(t), key, pixels, grid))
        while len(self.processed) > self.capacity:
            self.processed.popitem(last=False)
        return frames

    def pack(self, messages, frames):
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        original = self.processor.image_processor
        self.processor.image_processor = PreparedImageProcessor(original, frames)
        try:
            batch = self.processor(
                text=[text], images=[f.image for f in frames], return_tensors="pt"
            )
        finally:
            self.processor.image_processor = original
        return (dict(batch), text)

    @torch.inference_mode()
    def get(self, frames):
        missing = []
        seen = set()
        for f in frames:
            if f.key not in self.features and f.key not in seen:
                missing.append(f)
                seen.add(f.key)
        if missing:
            p = torch.cat([f.pixels for f in missing]).to(self.device)
            g = torch.cat([f.grid for f in missing]).to(self.device)
            output = self.model.get_image_features(p, g, return_dict=True)
            assert len(output.pooler_output) == len(missing)
            for f, v in zip(missing, output.pooler_output):
                self.features[f.key] = v.detach()
            self.encodes += len(missing)
        self.hits += len(frames) - len(missing)
        out = []
        for f in frames:
            self.features.move_to_end(f.key)
            out.append(self.features[f.key])
        while len(self.features) > self.capacity:
            self.features.popitem(last=False)
        return BaseModelOutputWithPooling(pooler_output=tuple(out))

    def bytes(self):
        return sum((v.numel() * v.element_size() for v in self.features.values()))
