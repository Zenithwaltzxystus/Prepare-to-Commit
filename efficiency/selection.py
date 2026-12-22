"""Causal whole-frame selection. No labels, images, current action, or future input."""

from dataclasses import dataclass

STATES = ("idle", "prep", "commit", "cancel")


@dataclass
class Episode:
    pending: bool = False
    since: float | None = None
    generation: int = 0

    def observe(self, action, now):
        if action not in STATES:
            raise ValueError("Unknown controller action")
        if action == "prep" and (not self.pending):
            self.pending, self.since = (True, float(now))
            self.generation += 1
        elif action in ("commit", "cancel"):
            self.pending, self.since = (False, None)


def uniform_fill(indices, count):
    if count <= 0:
        return []
    if count >= len(indices):
        return list(indices)
    # Choose the midpoint of each disjoint bin.
    return [indices[(2 * j + 1) * len(indices) // (2 * count)] for j in range(count)]


def select_indices(times, now, mode="full", k=8, pending=False, since=None):
    if not times or any((t > now + 1e-08 for t in times)):
        raise ValueError("Expected a nonempty window of arrived frames")
    if list(times) != sorted(times):
        raise ValueError("Frame chronology must be preserved")
    if mode not in ("full", "sgtc", "uniform") or k < 4:
        raise ValueError("Expected full, sgtc or uniform and k >= 4")
    if mode == "full" or len(times) <= k:
        return list(range(len(times)))
    keep = set(range(max(0, len(times) - 2), len(times)))
    if mode == "sgtc" and pending and (since is not None) and (times[0] <= since < now):
        eligible = [i for i, t in enumerate(times) if t <= since + 1e-08]
        if eligible:
            anchor = eligible[-1]
            keep.add(anchor)
            if anchor > 0:
                keep.add(anchor - 1)
    rest = [i for i in range(len(times)) if i not in keep]
    keep.update(uniform_fill(rest, k - len(keep)))
    assert len(keep) == k
    return sorted(keep)


def episode_from_history(history, now):
    e = Episode()
    for h in history:
        if h["t"] >= now:
            raise ValueError("Current/future decisions cannot choose current frames")
        e.observe(h["state"], h["t"])
    return e
