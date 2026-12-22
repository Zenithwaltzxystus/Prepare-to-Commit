# Streaming inference

These components implement the inference path for a single stream. Run the CPU checks from the repository root with Python 3.10 or newer.

```bash
python -m unittest efficiency.test_inference -v
```

The tests use a toy Worker to exercise cache reuse, cancellation, and fallback. The four-row projection test runs when PyTorch is installed.

### State-guided temporal compression (SGTC)

Select whole frames **before** taking the current action. Keep the two most recent frames. While preparation is pending, also keep the last available frame at or before its onset and the preceding frame when available. Fill the remaining slots with evenly spaced samples and return chronological indices.

```python
from efficiency import Episode, select_indices

episode = Episode()
episode.observe("prep", 5)
episode.observe("idle", 6)
times = list(range(1, 13))
idx = select_indices(times, now=12, mode="sgtc", k=6, pending=episode.pending, since=episode.since)
assert [times[i] for i in idx] == [3, 4, 5, 9, 11, 12]
```

The default budget is 8 frames. Use `mode="full"` for the entire window or `mode="uniform"` to retain the two newest frames and fill without episode anchors.

### Single-pass action decoding (SPAD)

Use a restored token-head `training.model.Policy` in evaluation mode. Pack the selected images, timestamps, request, and prior history into one unpadded batch on the controller device. Run under the controller's usual autocast context.

```python
from efficiency import decode_action

action, probabilities = decode_action(policy, batch, episode.pending)
episode.observe(action, now)
```

The four trained rows score `idle`, `prep`, `commit`, and `cancel` in that order. The decoder masks `cancel` whenever no preparation is pending.

### Budgeted speculative prefill (BSP)

The CUDA Worker expects a local Qwen multimodal checkpoint with the hybrid cache and multimodal position interfaces in [worker.py](worker.py). It uses PyTorch, Transformers, Accelerate, and Pillow. Each input snapshot contains chat messages and corresponding PIL images and timestamps in the same order. Keep snapshots immutable until the Worker finishes.

```python
from efficiency import BSP
from efficiency.worker import Worker

worker = Worker(model_path, device="cuda:0")
engine = BSP(worker, budget=1024, chunk_tokens=128)
try:
    for action, snapshot in stream:
        # snapshot has messages, images, times, session, and request.
        def build(current=snapshot):
            return worker.prepare(**current)

        if action == "prep":
            engine.prep(build)
        elif action == "cancel":
            engine.cancel()
        elif action == "commit":
            result = engine.commit(build)
            print(result["text"], result["reused_tokens"])
finally:
    engine.shutdown()
```

A repeated preparation preserves the active job. A commit stops speculation at a chunk boundary and checks the session, request, model, token IDs, positions, modality IDs, and frame keys. An exact match reuses the completed cache and processes the suffix. A mismatch or missing preparation triggers full prefill. Use `submit_commit` to queue an answer asynchronously.
