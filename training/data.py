"""Causal video prompts and history-conditioned supervision."""

import copy
import json
from pathlib import Path

from .hard_semantics import pending, target, teacher_hint

STATES = ("idle", "prep", "commit", "cancel")
ACTION_TOKENS = tuple("<" + x + ">" for x in STATES)
GENERIC_TASK = "Monitor the requested event and respond when its specified trigger is visible."
SYSTEM = (
    "Observe the video causally and decide the state of this reminder NOW. "
    "<idle>: no current target-specific preparation. "
    "<prep>: visible target-specific preparation, but the requested event has not occurred. "
    "<commit>: the specified event has now visibly occurred; respond. "
    "<cancel>: withdraw a previously justified pending preparation because new visible "
    "evidence reverses it before fulfillment. This does not cancel the standing request. "
    "Waiting, occlusion, or merely finishing an already fulfilled event is not cancel. "
    "Output exactly one state token."
)


def load_images(observations):
    """Return PIL images + actual PTS; never use nearest future frame or padding.

    Legacy containers may have variable frame rate. Seek backward, then select
    the most recent decoded frame at/before each requested time. Missing/stale
    frames raise instead of silently substituting an image from the future.
    """
    from PIL import Image

    if observations["kind"] == "jpeg":
        import hashlib

        result = []
        for f in observations["frames"]:
            raw = Path(f["path"]).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == f["sha256"]
            with Image.open(f["path"]) as im:
                result.append(im.convert("RGB"))
        return result, [f["pts"] for f in observations["frames"]]
    import av

    wanted = observations["times"]
    images, actual = [], []
    previous, index = None, 0
    with av.open(observations["media"]) as container:
        st = container.streams.video[0]
        st.codec_context.thread_type = "NONE"
        container.seek(max(0, int((wanted[0] - 2) / float(st.time_base))), stream=st, backward=True)
        for frame in container.decode(st):
            if frame.pts is None:
                continue
            pts = float(frame.pts * st.time_base)
            while index < len(wanted) and pts > wanted[index] + 1e-9:
                if previous is None or wanted[index] - previous[0] > 1.0:
                    raise ValueError("no recent causal frame at " + str(wanted[index]))
                actual.append(previous[0])
                images.append(previous[1].to_image().convert("RGB"))
                index += 1
            if index == len(wanted):
                break
            previous = (pts, frame)
        while index < len(wanted) and previous is not None:
            if previous[0] > wanted[index] + 1e-9 or wanted[index] - previous[0] > 1.0:
                break
            actual.append(previous[0])
            images.append(previous[1].to_image().convert("RGB"))
            index += 1
    if len(images) != len(wanted):
        raise ValueError("incomplete causal frame coverage")
    assert all(p <= t + 1e-9 for p, t in zip(actual, wanted))
    return images, actual


def conversation(example, actual_pts=None):
    """Processor-ready content template; image positions refer to load_images().

    Fill each image placeholder with its corresponding PIL image. Apply the
    model chat template with generation prompt. Append only target_token for
    loss; mask ALL prompt/history/image tokens. No annotated answer is exposed.
    """
    inp = example["input"]
    obs = inp["observations"]
    if obs["kind"] == "video" and actual_pts is None:
        raise ValueError("video prompts require actual_pts returned by load_images()")
    times = (
        actual_pts
        if actual_pts is not None
        else ([f["pts"] for f in obs["frames"]] if obs["kind"] == "jpeg" else obs["times"])
    )
    expected_count = len(obs["frames"]) if obs["kind"] == "jpeg" else len(obs["times"])
    assert len(times) == expected_count
    content = [
        {
            "type": "text",
            "text": "Task: "
            + inp["task_instruction"]
            + "\nReminder: "
            + inp["request"]
            + "\nRequest time: "
            + str(inp["ask_time"]),
        }
    ]
    for i, t in enumerate(times):
        assert t <= inp["decision_time"] + 1e-9
        content += [
            {"type": "text", "text": f"Observed frame at {t:.6f} seconds."},
            {"type": "image", "image_index": i},
        ]
    content.append(
        {
            "type": "text",
            "text": "Earlier decisions: "
            + json.dumps(inp["past_states"])
            + "\nCurrent decision time: "
            + str(inp["decision_time"])
            + "\nState:",
        }
    )
    return [{"role": "system", "content": inp["system"]}, {"role": "user", "content": content}]


def encode(example, processor, max_frames=17, pixels=65536, hint=None):
    e = copy.deepcopy(example)
    obs = e["input"]["observations"]
    # Same last-17 observation budget for all methods; no random future rounding.
    if obs["kind"] == "video":
        obs["times"] = obs["times"][-max_frames:]
    else:
        obs["frames"] = obs["frames"][-max_frames:]
    images, pts = load_images(obs)
    assert max(pts) <= e["input"]["decision_time"] + 1e-9
    messages = conversation(e, pts)
    if hint is not None:
        messages[1]["content"][-1]["text"] = (
            messages[1]["content"][-1]["text"].removesuffix("\nState:")
            + "\nTraining-only reviewer note: "
            + hint
            + "\nState:"
        )
    for item in messages[1]["content"]:
        if item["type"] == "image":
            item["image"] = images[item.pop("image_index")]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    batch = processor(
        text=[text],
        images=images,
        return_tensors="pt",
        images_kwargs={"min_pixels": 4096, "max_pixels": pixels},
    )
    if batch["input_ids"].shape[1] > 8192:
        raise ValueError("context exceeds frozen 8192 budget")
    return dict(batch), {
        "target": example["target_id"],
        "pending": pending(e["input"]["past_states"]),
        "objective": example["audit"].get("objective", "four_state"),
        "audit": example["audit"],
        "pts": pts,
    }


def dynamic_target(turn, history):
    if "frequency" in turn:
        return target(turn["fact_phase"], turn.get("event_start"), history, turn["frequency"])
    if turn["fact_phase"] == "withdrawal":
        return 3 if pending(history) else 0
    return {"control": 0, "preparation": 1, "fulfillment": 2}[turn["fact_phase"]]


def hint(turn, target, history=None, mode="full"):
    if mode == "action_only":
        assert history is not None and target == dynamic_target(turn, history)
        assert target != 3 or pending(history)
        return "Correct action at the current decision: <" + STATES[target] + ">."
    assert mode == "full", mode
    if "frequency" in turn:
        assert history is not None
        return teacher_hint(turn, history, target)
    advice = [
        "The requested event is not established, and there is no justified pending preparation to withdraw. Stay idle and do not respond.",
        "The visible preparation is relevant, but the requested event is not yet established. Prepare internally and do not respond.",
        "The requested event is now visibly established. Commit and respond now.",
        "The visible preparation has been withdrawn before fulfillment. Cancel the currently pending preparation; keep the standing request active and do not respond.",
    ][target]
    return (
        "Visible evidence at the current time: "
        + turn["reviewed_fact"]
        + " Decision guidance: "
        + advice
    )


def read_rows(path, reviewed):
    """One request per sequence. Observations are requested times on the media clock."""
    rows = []
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            row["media"] = str(Path(path).parent / row["media"])
            times = row["observation_times"]
            turns = row["turns"]
            if not turns or not times or times != sorted(times):
                raise ValueError("Empty turns or missing/unordered video times")
            history = []
            for turn in turns:
                now = turn["t"]
                if now < max(row["ask_time"], times[0]) or (history and now <= history[-1]["t"]):
                    raise ValueError("Each decision needs a visible prefix and increasing time")
                if reviewed:
                    if "commit" in turn or turn["action"] not in STATES or not row["parent_group"]:
                        raise ValueError("Expected a reference action and parent group")
                    if turn["action"] == "cancel" and not pending(history):
                        raise ValueError("Reference cancel without pending work")
                    if "frequency" in turn and turn["frequency"] not in ("once", "each_event"):
                        raise ValueError("Invalid reminder frequency")
                    history.append({"t": now, "state": turn["action"]})
                else:
                    if (
                        type(turn["commit"]) is not bool
                        or type(turn.get("anticipate", False)) is not bool
                    ):
                        raise ValueError("Native labels must be booleans")
                    history.append({"t": now, "state": "commit" if turn["commit"] else "idle"})
            rows.append(row)
    if not rows:
        raise ValueError(f"No sequences in {path}")
    return rows


def example(row, j, history=None):
    """None uses reference history. An empty list is a valid rollout history."""
    turn = row["turns"][j]
    now = float(turn["t"])
    reviewed = "commit" not in turn
    if reviewed:
        if history is None:
            history = [{"t": float(h["t"]), "state": h["action"]} for h in row["turns"][:j]]
            label = STATES.index(turn["action"])
        else:
            label = dynamic_target(turn, history)
        task = GENERIC_TASK
    else:
        history = [{"t": float(h["t"]), "state": "commit"} for h in row["turns"][:j] if h["commit"]]
        label = 2 if turn["commit"] else 0
        task = "Follow the requested event and its stated response frequency."
    times = [float(t) for t in row["observation_times"] if t <= now][-17:]
    return {
        "input": {
            "system": SYSTEM,
            "request": row["question"],
            "ask_time": float(row["ask_time"]),
            "task_instruction": row.get("task_instruction", task),
            "decision_time": now,
            "observations": {"kind": "video", "media": row["media"], "times": times},
            "past_states": list(history),
        },
        "target_id": label,
        "audit": {"objective": "four_state" if reviewed else "commit_binary"},
    }
