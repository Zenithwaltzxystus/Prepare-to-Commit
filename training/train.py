"""Train an initial four-action controller, continue SFT, or distill online."""

import argparse
import contextlib
import json
import math
import os
from pathlib import Path

import numpy as np

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "training"

from .data import STATES, encode, example, hint, read_rows
from .sampling import (
    csft_schedule,
    native_pools,
    replay_batch,
    select_das,
    select_uniform,
    sft_schedule,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["sft", "csft", "opsd"], required=True)
    for name in ("base", "native", "reviewed", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--init", help="Initial SFT adapter directory for continuation")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument(
        "--loss", choices=["reverse_kl", "forward_kl", "jsd", "hard_ce"], default="reverse_kl"
    )
    parser.add_argument("--selection", choices=["das", "uniform"], default="das")
    parser.add_argument("--hint", choices=["full", "action_only"], default="full")
    args = parser.parse_args()
    if args.stage != "sft" and not args.init:
        parser.error("continuation requires --init")
    if args.stage != "opsd" and (args.loss, args.selection, args.hint) != (
        "reverse_kl",
        "das",
        "full",
    ):
        parser.error("loss, selection and hint ablations require --stage opsd")
    if args.steps is None:
        args.steps = 256 if args.stage == "sft" else 200
    if min(args.steps, args.save_every) < 1:
        parser.error("steps and save interval must be positive")
    return args


def rollout(core, rows, device, rank, world, step, selector):
    """Gather a fresh pool of on-policy decisions across devices."""
    import torch
    import torch.distributed as dist

    from .objectives import forward_logp

    gen = torch.Generator(device=device).manual_seed(788000 + step * world + rank)
    local = []
    core.eval()
    with torch.no_grad():
        for ri in range(rank, len(rows), world):
            row = rows[ri]
            hist = []
            for j, turn in enumerate(row["turns"]):
                e = example(row, j, hist)
                batch, meta = encode(e, core.processor)
                lp = forward_logp(core, batch, meta, device)
                action = int(torch.multinomial(lp.exp(), 1, generator=gen))
                local.append(
                    dict(
                        row=ri,
                        turn=j,
                        history=list(hist),
                        action=action,
                        target=e["target_id"],
                        parent_group=row["parent_group"],
                    )
                )
                hist.append({"t": float(turn["t"]), "state": STATES[action]})
    parts = [local] * world
    if world > 1:
        dist.all_gather_object(parts, local)
    pool = sorted((r for part in parts for r in part), key=lambda r: (r["row"], r["turn"]))
    selected = selector(pool, step)
    if len(selected) != 128:
        raise ValueError("Need 128 distinct turns after the per-group cap")
    return selected[rank::world]


def train(args):
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    from .model import Policy
    from .objectives import distillation_loss, forward_logp, hard_loss

    rank = int(os.getenv("RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    local = int(os.getenv("LOCAL_RANK", "0"))
    initial = args.stage == "sft"
    count = 64 if initial else 128
    if count % world:
        raise ValueError(f"Device count must divide {count}")
    per = count // world
    seed = 731 if initial else 778
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.set_device(local)
    device = f"cuda:{local}"
    if world > 1:
        dist.init_process_group("nccl")

    native = read_rows(args.native, False)
    reviewed = read_rows(args.reviewed, True)

    def flatten(rows):
        return [(r, j) for r in rows for j in range(len(r["turns"]))]

    binary, detailed = flatten(native), flatten(reviewed)
    pools = native_pools(binary)
    replay_rng = np.random.default_rng(seed)
    if initial:
        schedule = sft_schedule(pools, len(detailed), args.steps * count, seed)
    elif args.stage == "csft":
        schedule = csft_schedule(detailed, args.steps)
    selector = select_das if args.selection == "das" else select_uniform
    out = Path(args.output)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=False)
        (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    if world > 1:
        dist.barrier()

    cfg = dict(
        base=args.base, head="token", lora_rank=32, lora_alpha=64, gradient_checkpointing=True
    )
    core = Policy(cfg, device)
    if args.init:
        core.restore(args.init)
    params = [(n, p) for n, p in core.named_parameters() if p.requires_grad]
    lr = 1e-5 if initial else 2e-6
    groups = [
        {"params": [p for n, p in params if ("lora_" in n) == adapter], "base_lr": rate}
        for adapter, rate in [(True, lr), (False, lr * 10)]
    ]
    optimizer = torch.optim.AdamW(groups, lr=lr, weight_decay=0.01)
    model = DDP(core, device_ids=[local], broadcast_buffers=False) if world > 1 else core

    for step in range(1, args.steps + 1):
        items = []
        if initial:
            for flag, i in schedule[(step - 1) * count + rank : step * count : world]:
                entry = (detailed if flag else binary)[i]
                items.append((example(*entry), None, 1.0))
        else:
            if args.stage == "opsd":
                chosen = rollout(core, reviewed, device, rank, world, step, selector)
                for r in chosen:
                    row, j = reviewed[r["row"]], r["turn"]
                    e = example(row, j, r["history"])
                    teacher = None
                    if args.loss != "hard_ce":
                        note = hint(row["turns"][j], e["target_id"], r["history"], args.hint)
                        batch, meta = encode(e, core.processor, hint=note)
                        with torch.no_grad():
                            teacher = forward_logp(core, batch, meta, device)
                    items.append((e, teacher, 0.2))
            else:
                for i in next(schedule)[rank::world]:
                    items.append((example(*detailed[i]), None, 0.2))
            for i in replay_batch(pools, replay_rng)[rank::world]:
                items.append((example(*binary[i]), None, 1.8))

        warm = max(1, int(args.steps * 0.05)) if initial else 5
        progress = (step - warm) / max(1, args.steps - warm)
        factor = step / warm if step <= warm else 0.1 + 0.45 * (1 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * factor
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for micro, (e, teacher, weight) in enumerate(items):
            batch, meta = encode(e, core.processor)
            defer = world > 1 and micro < len(items) - 1
            with model.no_sync() if defer else contextlib.nullcontext():
                lp = forward_logp(model, batch, meta, device)
                loss = (
                    hard_loss(lp, meta)
                    if teacher is None
                    else distillation_loss(lp, teacher, args.loss)
                )
                scaled = loss * weight / per
                scaled.backward()
                total += scaled.detach()
        torch.nn.utils.clip_grad_norm_([p for _, p in params], 1.0, error_if_nonfinite=True)
        optimizer.step()
        if world > 1:
            dist.all_reduce(total)
        if rank == 0:
            print(json.dumps({"step": step, "loss": float(total / world)}), flush=True)
        if step == args.steps or step % args.save_every == 0:
            if rank == 0:
                core.save(out / f"step{step:05d}")
            if world > 1:
                dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    train(parse_args())
