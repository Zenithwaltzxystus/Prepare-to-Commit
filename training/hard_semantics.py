"""Observed phase + actual action history; never pre-enumerate action paths."""


def pending(history):
    p = False
    for h in history:
        if h["state"] == "prep":
            p = True
        elif h["state"] in ("commit", "cancel"):
            p = False
    return p


def target(phase, event_start, history, frequency):
    assert frequency in ("once", "each_event")
    if frequency == "once" and any(h["state"] == "commit" for h in history):
        return 0
    if phase == "withdrawal":
        return 3 if pending(history) else 0
    if phase == "fulfillment":
        assert event_start is not None
        return 0 if any(h["state"] == "commit" and h["t"] >= event_start for h in history) else 2
    return {"control": 0, "preparation": 1}[phase]


def guidance(turn, history, label):
    assert label == target(turn["fact_phase"], turn.get("event_start"), history, turn["frequency"])
    if turn["frequency"] == "once" and any(h["state"] == "commit" for h in history):
        return "This once-only reminder already received a response in the actual action history. Stay idle; do not respond again or prepare another response."
    if turn["fact_phase"] == "fulfillment" and label == 0:
        return "This same visibly established event was already reported in the actual action history. No separate new instance is established. Stay idle and do not repeat the response."
    if turn["fact_phase"] == "withdrawal" and label == 0:
        return "The observed preparation reversed before fulfillment, but this student history has no pending preparation to cancel. Stay idle and keep the request active."
    return [
        "No requested event or current target-specific preparation is established. The current observation does not show a verified visible reversal of justified preparation before fulfillment. An earlier prep output alone is not evidence of such a reversal; absence of matching target evidence is not withdrawal. Stay idle; do not cancel.",
        "Visible target-specific preparation is present, but fulfillment is not established. Prepare internally; do not respond.",
        "The requested event is visibly established and not yet reported for this instance. Commit and respond now.",
        "The visible preparation reversed before fulfillment and is pending in the actual history. Cancel that preparation, retain the standing request and do not respond.",
    ][label]


def teacher_hint(turn, history, label, evidence_only=False):
    s = "Visible evidence at the current time: " + turn.get(
        "teacher_evidence", turn["reviewed_fact"]
    )
    return s if evidence_only else s + " Decision guidance: " + guidance(turn, history, label)
