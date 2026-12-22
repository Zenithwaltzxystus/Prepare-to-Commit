"""Compute LiveProBench row pass rates from saved, already polled turns."""

# Use the benchmark's internal names when joining predictions to public test rows.
TASKS = {
    "event_sensitivity": "respond_only_at_first_evidence",
    "onset_response": "respond_at_onset",
    "window_response": "respond_within_window",
    "anomaly_alert": "respond_to_anomaly",
    "sustained_silence": "respond_after_long_silence",
    "duplicate_counting": "count_every_occurrence",
}


def task_name(item):
    name = TASKS.get(item["subtask"], item["subtask"])
    if name not in TASKS.values():
        raise ValueError("unknown LiveProBench subtask")
    return name


def livepro_id(item):
    if "sample_id" in item:
        return item["sample_id"]
    if "video" in item:
        return f"{task_name(item)}:{item['video']['dataset']}:{item['id']}"
    return item["id"]


def livepro_result(item, row):
    """Replay the expected poll schedule on the stream clock, including gaps."""
    task = task_name(item)
    scoring = item["scoring"]
    counts = {}
    turns = row["predictions"]
    by_chunk = {turn["chunk_idx"]: turn for turn in turns}
    if not turns or len(by_chunk) != len(turns):
        raise ValueError("missing or duplicate LiveProBench prediction")
    if any(type(turn["spoke"]) is not bool for turn in turns):
        raise ValueError("expected boolean spoke values")

    def poll(t):
        if t not in by_chunk:
            raise ValueError(f"missing LiveProBench prediction at chunk {t}")
        return by_chunk.pop(t)

    if task == "count_every_occurrence":
        # Counting uses the model's own history, including unscored stream chunks.
        excluded = {x["chunk_idx"] for x in item.get("excluded_turns", [])}
        final = None
        for chunk in item["stream"]:
            t = chunk["chunk_idx"]
            if t in excluded:
                continue
            turn = poll(t)
            if turn["spoke"]:
                count = turn["count"]
                if count is not None:
                    if type(count) is not int:
                        raise ValueError("expected an integer count or null")
                    final = count
        passed = final is not None and final == int(scoring["total_reps"])
    elif task == "respond_only_at_first_evidence":
        # A group stops at the first spoken response. Quiet targets are independent.
        caught = {}
        segments = []
        last_quiet = None
        for target in sorted(item["targets"], key=lambda x: x["chunk_idx"]):
            group = target.get("alert_index")
            t = target["chunk_idx"]
            if target["score_as"] == "silence" and group is None:
                # Each contiguous run of quiet targets is one silence decision.
                if last_quiet is None or t != last_quiet + 1:
                    segments.append(True)
                if poll(t)["spoke"]:
                    segments[-1] = False
                last_quiet = t
            elif target["score_as"] == "speak" and group is not None:
                if not caught.get(group):
                    caught[group] = poll(t)["spoke"]
            else:
                raise ValueError("invalid alert or silence target")
        if not caught or not segments:
            raise ValueError("expected both alerts and silence targets")
        counts = {
            "response_turns": len(caught),
            "responses_spoken": sum(caught.values()),
            "silence_segments": len(segments),
            "silence_segments_clean": sum(segments),
        }
        passed = all(caught.values()) and all(segments)
    else:
        lo, hi = scoring["response_window"]
        if lo > hi:
            raise ValueError("invalid response window")
        passed = False
        for t in sorted(x["chunk_idx"] for x in item["targets"]):
            if t > hi:
                break
            if poll(t)["spoke"]:
                passed = t >= lo
                break
    if by_chunk:
        raise ValueError("unexpected LiveProBench prediction outside the poll schedule")
    return task, passed, counts


def headline_average(per_task):
    """Compute the task scores from pooled counts and return their mean in percent."""
    scores = []
    for task, stats in per_task.items():
        if task == TASKS["event_sensitivity"]:
            response = stats["responses_spoken"] / stats["response_turns"]
            silence = stats["silence_segments_clean"] / stats["silence_segments"]
            stats["response_accuracy_pct"] = 100 * response
            stats["silence_accuracy_pct"] = 100 * silence
            rate = (response * silence) ** 0.5
        else:
            rate = stats["correct"] / stats["N"]
        stats["score_pct"] = 100 * rate
        scores.append(rate)
    return 100 * sum(scores) / len(scores)
