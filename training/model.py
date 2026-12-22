"""Four action vocabulary rows or a matched MLP; no target in the input.

The token projection is exactly the four selected vocabulary logits. The
original vocabulary is frozen; only these four tied input/output rows train.
Checkpoints are self-describing adapter bundles, not standalone base weights.
"""

import json
from pathlib import Path

import torch
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from torch import nn
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

TOKENS = ["<idle>", "<prep>", "<commit>", "<cancel>"]
TARGETS = r".*language_model.layers.\d+\.(self_attn|linear_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj|gate_proj|up_proj|down_proj)"


class ActionEmbedding(nn.Module):
    def __init__(self, original, ids, initial):
        super().__init__()
        self.original = original
        self.register_buffer("ids", torch.tensor(ids, device=original.weight.device))
        self.rows = nn.Parameter(initial.float())
        self.num_embeddings, self.embedding_dim = original.weight.shape

    @property
    def weight(self):
        return self.original.weight

    def forward(self, ids):
        out = self.original(ids)
        for i, token in enumerate(self.ids):
            out = torch.where((ids == token).unsqueeze(-1), self.rows[i].to(out.dtype), out)
        return out


class ActionProjection(nn.Module):
    def __init__(self, embedding):
        super().__init__()
        self.embedding = embedding

    def forward(self, hidden):
        return torch.nn.functional.linear(hidden.float(), self.embedding.rows.float())


class Policy(nn.Module):
    def __init__(self, cfg, device):
        super().__init__()
        self.cfg = dict(cfg)
        self.processor = AutoProcessor.from_pretrained(
            cfg["base"], trust_remote_code=False, local_files_only=True
        )
        tokenizer = self.processor.tokenizer
        tokenizer.add_special_tokens({"additional_special_tokens": TOKENS})
        self.action_ids = tokenizer.convert_tokens_to_ids(TOKENS)
        assert len(set(self.action_ids)) == 4
        for token, ident in zip(TOKENS, self.action_ids):
            assert tokenizer.encode(token, add_special_tokens=False) == [ident]
        base = Qwen3_5ForConditionalGeneration.from_pretrained(
            cfg["base"],
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": device},
        )
        if max(self.action_ids) >= base.get_input_embeddings().weight.shape[0]:
            base.resize_token_embeddings(max(self.action_ids) + 1, mean_resizing=False)
        # Semantic initialization uses original word rows, not random new rows.
        emb = base.get_input_embeddings()
        init = torch.stack(
            [
                emb.weight[tokenizer.encode(x, add_special_tokens=False)].float().mean(0)
                for x in ["idle", "prepare", "commit", "cancel"]
            ]
        )
        base.config.use_cache = False
        self.net = get_peft_model(
            base,
            LoraConfig(
                r=cfg.get("lora_rank", 32),
                lora_alpha=cfg.get("lora_alpha", 64),
                lora_dropout=0.0,
                target_modules=TARGETS,
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
        self.actions = ActionEmbedding(emb, self.action_ids, init)
        base.set_input_embeddings(self.actions)
        if cfg["head"] == "token":
            self.output = ActionProjection(self.actions)
        elif cfg["head"] == "mlp":
            self.output = nn.Sequential(
                nn.LayerNorm(init.shape[1]),
                nn.Linear(init.shape[1], 128),
                nn.SiLU(),
                nn.Linear(128, 4),
            ).to(device=device, dtype=torch.float32)
        else:
            raise ValueError(cfg["head"])
        # Hook casts last-token hidden to FP32 for either head. No full-vocab logits.
        if cfg["head"] == "mlp":
            self.output.register_forward_pre_hook(lambda m, args: (args[0].float(),))
        base.lm_head = self.output
        if cfg.get("gradient_checkpointing", True):
            base.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.trainable_names = [n for n, p in self.named_parameters() if p.requires_grad]
        assert any("lora_B" in n for n in self.trainable_names)
        assert all(("lora_" in n or "rows" in n or "lm_head" in n) for n in self.trainable_names), (
            self.trainable_names
        )

    def forward(self, batch):
        return self.net(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        torch.save(
            get_peft_model_state_dict(self.net, save_embedding_layers=False), path / "lora.pt"
        )
        torch.save(
            {
                "rows": self.actions.rows.detach().cpu(),
                "mlp": self.output.state_dict() if self.cfg["head"] == "mlp" else None,
            },
            path / "action.pt",
        )
        (path / "model.json").write_text(
            json.dumps(
                dict(
                    config=self.cfg,
                    tokens=TOKENS,
                    ids=self.action_ids,
                    trainable_names=self.trainable_names,
                ),
                indent=2,
            )
        )
        self.processor.save_pretrained(path / "processor")

    def restore(self, path):
        path = Path(path)
        meta = json.loads((path / "model.json").read_text())
        assert meta["tokens"] == TOKENS and meta["ids"] == self.action_ids
        assert meta["config"]["head"] == self.cfg["head"]
        # The same backbone may be installed at a different path.
        for key in ["lora_rank", "lora_alpha"]:
            assert meta["config"].get(key) == self.cfg.get(key), ("incompatible adapter", key)
        state_lora = torch.load(path / "lora.pt", weights_only=True, map_location="cpu")
        expected = get_peft_model_state_dict(self.net, save_embedding_layers=False)
        assert state_lora.keys() == expected.keys(), "missing or unexpected adapter tensor"
        assert all(state_lora[k].shape == expected[k].shape for k in expected)
        result = set_peft_model_state_dict(self.net, state_lora)
        assert not result.unexpected_keys, result.unexpected_keys
        state = torch.load(path / "action.pt", weights_only=True, map_location="cpu")
        with torch.no_grad():
            self.actions.rows.copy_(state["rows"])
        if self.cfg["head"] == "mlp":
            self.output.load_state_dict(state["mlp"])
