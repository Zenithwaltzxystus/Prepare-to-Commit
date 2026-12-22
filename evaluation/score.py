"""Score fixed predictions against a separate set of benchmark annotations."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from .livepro import headline_average, livepro_id, livepro_result

STATES = ("idle", "prep", "commit", "cancel")
BENCHMARKS = ("pa", "ipi", "pt", "livepro")


def first_commit(row, start=None, end=None):
    """Validate a continuous rollout up to its first commit, or through the end."""
    if row.get("protocol", "continuous") != "continuous":
        raise ValueError("expected a continuous rollout")
    if start is not None and end is not None and start > end:
        raise ValueError("invalid evaluation bounds")
    if "commit_times" in row:
        # Summary predictions retain the first event but cannot prove tick coverage.
        times = row["commit_times"]
        if not isinstance(times, list):
            raise ValueError("expected a list of commit times")
        previous = -math.inf
        for t in times:
            if type(t) not in (int, float) or not math.isfinite(t) or t < 0 or t <= previous:
                raise ValueError("expected increasing, nonnegative commit times")
            if (start is not None and t < start) or (end is not None and t > end):
                raise ValueError("commit outside evaluation bounds")
            previous = t
        first = times[0] if times else None
        if row.get("first_commit", first) != first:
            raise ValueError("first_commit disagrees with commit_times")
        return first
    if start is None or end is None:
        raise ValueError("full decisions require evaluation bounds in the annotations")
    decisions = row["decisions"]
    if not decisions:
        raise ValueError("empty rollout")
    first = None
    pending = False
    for tick, decision in enumerate(decisions, start):
        state = decision["state"]
        if first is not None or tick > end or decision["t"] != tick:
            raise ValueError("missing or extra evaluation tick")
        if state not in STATES or (state == "cancel" and not pending):
            raise ValueError("invalid state transition")
        if state == "prep":
            pending = True
        elif state == "cancel":
            pending = False
        elif state == "commit":
            first = tick
    if first is None and decisions[-1]["t"] != end:
        raise ValueError("silent rollout ended early")
    if row.get("first_commit", first) != first:
        raise ValueError("first_commit disagrees with decisions")
    return first


def timing_outcome(first, lo, hi):
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError("invalid answer interval")
    if first is None:
        return "silent"
    if first < lo:
        return "early"
    if first > hi:
        return "late"
    return "correct"


def pt_pass(row):
    """Omni-MMI PT dialogue adaptation, using the normalized prediction."""
    if "state" in row:
        if row["state"] not in STATES:
            raise ValueError("unknown PT state")
        pred = "RESPONSE" if row["state"] == "commit" else "<2>"
        if row.get("pred", pred) != pred:
            raise ValueError("PT prediction disagrees with state")
    else:
        pred = row["pred"]
    if not isinstance(pred, str):
        raise ValueError("PT pred must be a string")
    return pred == "" or pred.startswith("<2>")


def index_rows(rows, benchmark, gold):
    indexed = {}
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError("expected a JSON object per sample")
        if gold and benchmark == "livepro":
            key = livepro_id(row)
        elif gold and benchmark == "pa":
            key = row.get("id", row.get("original_index", i))
        elif gold:
            key = row["id"]
        else:
            key = row.get("id", row.get("sample_id", row.get("item_id")))
            if row.get("complete", True) is not True or row.get("status", "ok") != "ok":
                raise ValueError("incomplete or failed prediction")
        if type(key) not in (str, int) or key == "" or key in indexed:
            raise ValueError(f"missing, invalid or duplicate sample ID at row {i}")
        indexed[key] = row
    return indexed


def score(benchmark, annotations, predictions):
    if benchmark not in BENCHMARKS:
        raise ValueError("unknown benchmark")
    gold = index_rows(annotations, benchmark, True)
    rows = index_rows(predictions, benchmark, False)
    if not gold or gold.keys() != rows.keys():
        raise ValueError("expected identical, nonempty sample ID sets")

    strata = defaultdict(Counter)
    outcomes = Counter()
    correct = 0
    for key, item in gold.items():
        row = rows[key]
        if benchmark == "livepro":
            group, passed, counts = livepro_result(item, row)
            strata[group].update(counts)
        elif benchmark == "pt":
            passed = pt_pass(row)
            group = None
        else:
            if benchmark == "pa":
                end = item["frame_count"] - 1 if "frame_count" in item else None
                first = first_commit(row, 0, end)
                lo, hi = item["answer"]
                group = None
            else:
                first = first_commit(row, item.get("video_st"), item.get("video_ed"))
                trigger = item["answer"][0]["trigger_time"]
                lo, hi = trigger - 1, trigger + 1
                group = item["task"].rsplit("/", 1)[-1].strip()
                if group not in ("Action", "Event", "Object", "Text"):
                    raise ValueError("unknown IPI category")
            label = timing_outcome(first, lo, hi)
            outcomes[label] += 1
            passed = label == "correct"
        correct += int(passed)
        if group is not None:
            strata[group]["N"] += 1
            strata[group]["correct"] += int(passed)

    n = len(gold)
    result = {
        "benchmark": benchmark,
        "N": n,
        "correct": correct,
        "sample_weighted_accuracy_pct": 100 * correct / n,
    }
    if outcomes:
        result["outcomes"] = dict(outcomes)
    if strata:
        macro = sum(v["correct"] / v["N"] for v in strata.values()) / len(strata)
        if benchmark == "ipi":
            result.update(category_macro_accuracy_pct=100 * macro, strata=dict(strata))
        else:
            result.update(
                task_macro_accuracy_pct=100 * macro,
                headline_avg_pct=headline_average(strata),
                per_task=dict(strata),
            )
    return result


def load_rows(path):
    with path.open(encoding="utf-8") as f:
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in f if line.strip()]
        rows = json.load(f)
    if not isinstance(rows, list):
        raise ValueError("expected a JSON array or a .jsonl file")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=BENCHMARKS)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = score(args.benchmark, load_rows(args.annotations), load_rows(args.predictions))
    except (OSError, KeyError, IndexError, TypeError, ValueError) as exc:
        parser.error(f"cannot score inputs: {exc}")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
