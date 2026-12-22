# Streaming video inference

For an illustration of how the same evidence gets different supervision under two action histories, run `python -m inference.demo`. It applies the training target rule to the phases in Figure 5(a). It requires only Python.

## Run the controller

Use a controller adapter trained with [the training CLI](../training/README.md) and the same local Qwen3.5-4B base model. From the repository root, run on a BF16 CUDA device.

```bash
python -m inference.video --id kettle --video kettle.mp4 \
    --request "Tell me when water starts pouring." \
    --base /path/to/Qwen3.5-4B --checkpoint runs/opsd/step00200 \
    > predictions.jsonl
```

The command prints one JSON object with the request ID, commit times and action history. An empty `commit_times` list represents silence. Add `--repeat` for a standing request that can trigger more than once. By default, inference stops at the first commit. The script predicts **when** to respond. Text generation can be attached separately through the [Worker](../efficiency/README.md).

### Timing and context

- The local video must have ordered presentation timestamps starting at zero. At each integer second the decoder picks the last frame at or before the decision and reports its actual presentation time. It rejects gaps that would require a frame older than one second.
- `--start` and `--end` specify the first and last decision seconds, inclusive. The request begins at the first poll. Up to 17 observations are retained. Pass `--sgtc 8` to select up to eight frames from each window using only previous actions.
- Each prompt includes the most recent 64 actions, plus the last older commit and the last older preparation, cancellation or commit when available. A cancellation requires pending work. A direct commit never requires preparation.
- Use the [offline scorers](../evaluation/README.md) on predictions with matching annotation IDs. A local video replay does not supply the dataset-specific media preparation or dialogue schedules.

## Integrate a live stream

Create one `Controller` per request and call `step` at strictly increasing decision times. Provide aligned lists of RGB PIL images and timestamps from the arrived window. The controller records its own choices.

```python
from inference.controller import Controller

controller = Controller(base, checkpoint, request, ask=0.0)
for now, images, timestamps in stream:
    state, probabilities = controller.step(now, images, timestamps)
    if state == "commit":
        notify(request, images)
        break
```
