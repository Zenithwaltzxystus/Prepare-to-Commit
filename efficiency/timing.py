"""Single-pass action decoding for the token-head P2C Controller."""

from .selection import STATES


def project_action(hidden, action_rows, pending):
    """Project one last hidden vector against the trained rows in STATES order."""
    import torch
    from torch.nn.functional import linear

    if hidden.ndim != 1 or action_rows.shape != (len(STATES), hidden.shape[0]):
        raise ValueError("Expected hidden [d] and action_rows [4, d]")
    with torch.inference_mode():
        logits = linear(hidden.float(), action_rows.float()).float()
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite action logits")
        if not pending:
            logits[STATES.index("cancel")] = -torch.inf
        probs = logits.softmax(-1)
        return STATES[int(probs.argmax())], probs


def decode_action(policy, batch, pending):
    """Run one unpadded input through a restored training.model.Policy in eval mode."""
    import torch

    if policy.training or policy.cfg["head"] != "token":
        raise ValueError("Use the token-head controller in eval mode")
    if batch["input_ids"].shape[0] != 1:
        raise ValueError("Expected a single input")
    backbone = policy.net.get_base_model().model
    with torch.inference_mode():
        hidden = backbone(**batch, use_cache=False).last_hidden_state[0, -1]
        return project_action(hidden, policy.actions.rows, pending)
