"""Fixed-budget sampling for the three stages."""

import collections

import numpy as np


def select_uniform(candidates, step, budget=128):
    """Same pool and parent cap as DAS, without reading correctness or action.

    Independent NumPy RNG does not advance the PyTorch rollout generator.
    Returns all eligible points if the cap leaves fewer than the budget.
    Formal paired runs assert the predeclared 128 budget, rather than repeat
    points or silently change gradient/replay ratios on unexpected data drift.
    """
    order = np.random.default_rng(77800 + step).permutation(len(candidates))
    selected, counts = [], {}
    for i in order:
        r = candidates[int(i)]
        group = r["parent_group"]
        if counts.get(group, 0) >= 8:
            continue
        selected.append(r)
        counts[group] = counts.get(group, 0) + 1
        if len(selected) == budget:
            break
    return selected


def select_das(candidates, step):
    budget = 128
    rng = np.random.default_rng(77800 + step)
    order = rng.permutation(len(candidates)).tolist()
    err = [i for i in order if candidates[i]["action"] != candidates[i]["target"]]
    pc = [i for i in err if candidates[i]["target"] in (1, 3)][:16]
    fp = [
        i
        for i in err
        if i not in pc and candidates[i]["action"] == 2 and candidates[i]["target"] != 2
    ]
    fn = [
        i
        for i in err
        if i not in pc and candidates[i]["action"] != 2 and candidates[i]["target"] == 2
    ]
    interleaved = []
    for j in range(max(len(fp), len(fn))):
        if j < len(fp):
            interleaved.append(fp[j])
        if j < len(fn):
            interleaved.append(fn[j])
    ordered_error = pc + interleaved + [i for i in err if i not in pc and i not in interleaved]
    good_commit = [i for i in order if candidates[i]["action"] == candidates[i]["target"] == 2]
    good_other = [i for i in order if candidates[i]["action"] == candidates[i]["target"] != 2]
    chosen = []
    used = set()
    groups = {}

    def take(pool, quota):
        count = 0
        for i in pool:
            g = candidates[i]["parent_group"]
            if i in used or groups.get(g, 0) >= 8:
                continue
            chosen.append(i)
            used.add(i)
            groups[g] = groups.get(g, 0) + 1
            count += 1
            if count >= quota:
                return

    take(ordered_error, 64)
    take(good_commit, 32)
    take(good_other, 32)
    if len(chosen) < budget:
        take(order, budget - len(chosen))
    if len(chosen) != budget:
        raise ValueError("DAS needs 128 reviewed turns with at most eight per parent group")
    return [candidates[i] for i in chosen]


def native_pools(entries):
    pools = [[], [], []]
    for i, (row, j) in enumerate(entries):
        turn = row["turns"][j]
        bucket = 2 if turn["commit"] else int(turn.get("anticipate", False))
        pools[bucket].append(i)
    if not all(pools):
        raise ValueError("Need native silence, anticipated silence, and commit sampling buckets")
    return pools


def sft_schedule(pools, reviewed_count, count, seed):
    """Sample 10% reviewed turns, then native silence / anticipated silence / response."""
    rng = np.random.default_rng(seed)
    n = round(count * 0.10)
    blocks = [
        rng.permutation(reviewed_count) for _ in range((n + reviewed_count - 1) // reviewed_count)
    ]
    schedule = [(True, int(i)) for block in blocks for i in block][:n]
    counts = [round((count - n) * ratio) for ratio in (0.55, 0.20, 0.25)]
    counts[0] += count - n - sum(counts)
    for pool, size in zip(pools, counts):
        schedule.extend((False, int(i)) for i in rng.choice(pool, size, replace=size > len(pool)))
    rng.shuffle(schedule)
    return schedule


def replay_batch(pools, rng):
    indices = np.concatenate(
        [rng.choice(pool, n, replace=False) for pool, n in zip(pools, (70, 26, 32))]
    )
    rng.shuffle(indices)
    return indices


def csft_schedule(entries, steps):
    """Visit the least-used eligible points first within each reference action."""
    rng = np.random.default_rng(779)
    pools = [
        [i for i, (r, j) in enumerate(entries) if r["turns"][j]["action"] == action]
        for action in ("idle", "prep", "commit", "cancel")
    ]
    groups = [r["parent_group"] for r, _ in entries]
    visits = [0] * len(entries)
    quotas = [76, 26, 12, 14]
    for _ in range(steps):
        chosen, used, counts = [], set(), collections.Counter()
        for k in rng.permutation(np.repeat(np.arange(4), quotas)):
            eligible = [i for i in pools[k] if i not in used and counts[groups[i]] < 8]
            if not eligible:
                raise ValueError("Insufficient independent reviewed turns for cSFT quotas")
            minimum = min(visits[i] for i in eligible)
            idx = int(rng.choice([i for i in eligible if visits[i] == minimum]))
            chosen.append(idx)
            used.add(idx)
            counts[groups[idx]] += 1
            visits[idx] += 1
        yield chosen
