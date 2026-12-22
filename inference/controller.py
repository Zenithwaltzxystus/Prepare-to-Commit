"""P2C timing controller for one request. All times are seconds on the video clock."""

import json
import math
from pathlib import Path

from efficiency import Episode, decode_action, select_indices
from training.data import GENERIC_TASK, STATES, SYSTEM, conversation


def bounded_history(history):
    """Keep the latest 64 actions plus the older alert and state change, if any."""
    start = max(0, len(history) - 64)
    keep = set(range(start, len(history)))
    for states in (("commit",), ("prep", "commit", "cancel")):
        for i in range(start - 1, -1, -1):
            if history[i]["state"] in states:
                keep.add(i)
                break
    return [{"t": history[i]["t"], "state": history[i]["state"]} for i in sorted(keep)]


def messages_for(request, ask, now, history, images, times, task=GENERIC_TASK):
    """Use the same timestamped prompt as training, without a teacher hint."""
    if not (images and len(images) == len(times)):
        raise ValueError("Provide a nonempty sequence of (image, time) pairs")
    if not all(math.isfinite(t) for t in [ask, now, *times]) or ask > now:
        raise ValueError("Expected finite times and a request at or before this decision")
    if times[-1] > now or list(times) != sorted(times):
        raise ValueError("Only chronological, already arrived frames are allowed")
    if any(not h["t"] < now for h in history):
        raise ValueError("History must precede the next decision")
    example = {
        "input": {
            "system": SYSTEM,
            "request": request,
            "ask_time": float(ask),
            "decision_time": float(now),
            "task_instruction": task,
            "past_states": bounded_history(history),
            "observations": {"kind": "jpeg", "frames": [{"pts": t} for t in times]},
        }
    }
    messages = conversation(example, times)
    for part in messages[1]["content"]:
        if part["type"] == "image":
            part["image"] = images[part.pop("image_index")]
    return messages


class Controller:
    """Restore one trained adapter and retain its own history between calls."""

    def __init__(self, base, checkpoint, request, ask=0, device="cuda:0", frame_budget=None):
        from training.model import Policy

        cfg = json.loads((Path(checkpoint) / "model.json").read_text())["config"]
        cfg.update(base=str(base), gradient_checkpointing=False)
        if cfg["head"] != "token":
            raise ValueError("Expected the four-token P2C adapter")
        self.policy = Policy(cfg, device)
        self.policy.restore(checkpoint)
        self.policy.eval().requires_grad_(False)
        self.device = device
        self.request, self.ask = request, ask
        self.frame_budget = frame_budget
        self.episode = Episode()
        self.history = []

    def step(self, now, images, times, task=GENERIC_TASK):
        """Score a single step. Only a commit authorizes an external response."""
        import torch

        if not images or len(images) != len(times):
            raise ValueError("Images and timestamps must be paired")
        times, images = list(times[-17:]), images[-17:]
        if self.frame_budget is not None:
            chosen = select_indices(
                times, now, "sgtc", self.frame_budget, self.episode.pending, self.episode.since
            )
            times = [times[i] for i in chosen]
            images = [images[i] for i in chosen]
        messages = messages_for(self.request, self.ask, now, self.history, images, times, task)
        processor = self.policy.processor
        prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        batch = processor(
            text=[prompt],
            images=images,
            return_tensors="pt",
            images_kwargs={"min_pixels": 4096, "max_pixels": 65536},
        )
        if batch["input_ids"].shape[1] > 8192:
            raise ValueError("Input exceeds the 8192-token context budget")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state, probs = decode_action(self.policy, batch.to(self.device), self.episode.pending)
        self.history.append({"t": float(now), "state": state})
        self.episode.observe(state, now)
        return state, dict(zip(STATES, probs.tolist()))
