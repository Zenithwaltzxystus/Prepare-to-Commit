"""Replay one local video with causal one-second polls. Emit one JSONL prediction."""

import argparse
import json
import math
from collections import deque
from contextlib import closing

from .controller import Controller


def floor_samples(frames):
    """Yield (integer second, actual PTS, frame) at the last available PTS <= each tick."""
    previous = None
    tick = 0
    for pts, frame in frames:
        if not math.isfinite(pts):
            raise ValueError("Expected a finite frame timestamp")
        if previous is None and pts > 0:
            raise ValueError("The video must start at or before t=0")
        if previous is not None and pts < previous[0]:
            raise ValueError("Presentation timestamps must be ordered")
        while tick < pts:
            if tick - previous[0] > 1:
                raise ValueError(f"No recent frame at {tick}s")
            yield tick, previous[0], previous[1]
            tick += 1
        previous = pts, frame
    if previous is None:
        raise ValueError("No timestamped frames found")
    if tick <= previous[0]:
        yield tick, previous[0], previous[1]


def samples(path):
    import av

    with av.open(path) as video:
        timed = (
            (float(f.pts * f.time_base), f) for f in video.decode(video=0) if f.pts is not None
        )
        for tick, pts, f in floor_samples(timed):
            yield tick, pts, f.to_image().convert("RGB")


def run(controller, stream, start, end, repeat=False):
    window = deque(maxlen=17)
    commits = []
    seen = False
    for now, pts, image in stream:
        if end is not None and now > end:
            break
        if now < start:
            continue
        window.append((pts, image))
        seen = True
        times, images = zip(*window)
        state, _ = controller.step(now, list(images), list(times))
        if state == "commit":
            commits.append(now)
            if not repeat:
                break
        if end == now:
            break
    if not seen:
        raise ValueError("The video has no samples in the requested interval")
    return commits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "checkpoint", "request", "video", "id"):
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--start", type=int, default=0, help="First poll, in seconds")
    parser.add_argument("--end", type=int, help="Last poll, inclusive")
    parser.add_argument("--sgtc", type=int, metavar="K", help="Compress each window to K frames")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeat", action="store_true", help="Continue after a commit")
    args = parser.parse_args()
    if args.start < 0 or (args.end is not None and args.end < args.start):
        parser.error("Expected 0 <= start <= end")
    if args.sgtc is not None and not 4 <= args.sgtc <= 17:
        parser.error("Choose a frame budget between 4 and 17")
    controller = Controller(
        args.base, args.checkpoint, args.request, args.start, args.device, args.sgtc
    )
    with closing(samples(args.video)) as stream:
        commits = run(controller, stream, args.start, args.end, args.repeat)
    print(json.dumps({"id": args.id, "commit_times": commits, "history": controller.history}))


if __name__ == "__main__":
    main()
