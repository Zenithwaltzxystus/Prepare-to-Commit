"""Replay Figure 5(a)'s evidence phases using the reviewed target rule."""

from training.data import STATES
from training.hard_semantics import pending, target


def replay():
    history = []
    for t, phase in [
        (8, "preparation"),
        (12, "withdrawal"),
        (24, "preparation"),
        (28, "fulfillment"),
    ]:
        before = pending(history)
        index = target(phase, t if phase == "fulfillment" else None, history, "once")
        state = STATES[index]
        history.append({"t": t, "state": state})
        yield t, phase, before, state, pending(history)


def main():
    print("Figure 5(a) | Rule replay, no model predictions")
    print(" Time   Evidence        Action   Pending   Notify")
    for t, phase, before, state, after in replay():
        print(
            f" {t:>2}s    {phase:<15} {state:<8} {int(before)} -> {int(after)}    "
            f"{'yes' if state == 'commit' else 'no'}"
        )
    empty_target = target("withdrawal", None, [], "once")
    print(f"Same withdrawal without a pending preparation -> {STATES[empty_target]}")


if __name__ == "__main__":
    main()
