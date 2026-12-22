# Training the P2C Controller

This directory packages the controller, input encoder, sampling rules and optimization loop behind a portable JSONL interface. Supply your own videos, annotations and local Qwen3.5-4B backbone. Private training manifests, job launchers and validation schedules are excluded. The commands train adapters on the data you provide.

## Check the implementation

Run from the repository root. The data and sampling checks only require NumPy. With PyTorch installed the suite also checks the distillation gradients and binary loss.

```bash
python training/train.py --help
python -m unittest discover -s training/tests -v
```

For training use a BF16-capable NVIDIA GPU, PyTorch, Transformers with `Qwen3_5ForConditionalGeneration`, PEFT, Accelerate, NumPy, PyAV, Pillow and torchvision. Each GPU must fit a full replica. The controller trains rank-32 language LoRA adapters and four tied action rows.

## Prepare the data

Each line describes one request on one video. Use seconds on the video clock, increasing decision times, and sorted observation times. Media paths are relative to their JSONL file or absolute. The decoder uses up to 17 observations at or before each decision and rejects a missing or stale frame. The examples below illustrate the schema only.

**Native timing data** (`native.jsonl`). The binary target is `commit`. Mark anticipated negatives with `anticipate` for sampling. These examples still optimize the total probability of legal silent actions. The input history includes prior confirmed commits only.

```json
{"question":"Tell me when the door opens.","media":"door.mp4","ask_time":0,"observation_times":[0,1,2,3],"turns":[{"t":1,"commit":false},{"t":2,"commit":false,"anticipate":true},{"t":3,"commit":true}]}
```

**Reviewed decisions** (`reviewed.jsonl`). Set `parent_group` to a shared source identifier across related clips. Use `action` for the reference action and `fact_phase` for the visible event phase. The teacher can see `reviewed_fact` during distillation. Use `frequency` of `once` or `each_event` and give the event onset in `event_start` for fulfillment, or null otherwise. An optional sequence-level `task_instruction` describes the task without revealing the answer.

```json
{"question":"Tell me when the bag lifts clear.","media":"bag.mp4","ask_time":0,"parent_group":"bag-01","observation_times":[0,1,2],"turns":[{"t":1,"action":"prep","fact_phase":"preparation","reviewed_fact":"The hand grasps the handle.","frequency":"once","event_start":null},{"t":2,"action":"cancel","fact_phase":"withdrawal","reviewed_fact":"The hand releases the handle. The bag remains on the table.","frequency":"once","event_start":null}]}
```

The four phases are `control`, `preparation`, `fulfillment` and `withdrawal`. For example, on a withdrawal the same evidence yields `cancel` if preparation is pending and `idle` otherwise. The rollout uses the student's previous actions when recomputing this target.

## Train

Use separate output directories for every invocation. The initial command stops at the 256-update checkpoint used to start both continuations.

```bash
BASE=/path/to/Qwen3.5-4B
python training/train.py --stage sft --base "$BASE" \
    --native native.jsonl --reviewed reviewed.jsonl --output runs/sft
python training/train.py --stage opsd --base "$BASE" --init runs/sft/step00256 \
    --native native.jsonl --reviewed reviewed.jsonl --output runs/opsd
python training/train.py --stage csft --base "$BASE" --init runs/sft/step00256 \
    --native native.jsonl --reviewed reviewed.jsonl --output runs/csft
```

For multi-GPU training replace `python` with `torchrun --standalone --nproc-per-node=2`. The world size must divide 64 for SFT and 128 for continuation. Set `--steps` and `--save-every` to change the schedule. Checkpoints contain `model.json`, `lora.pt`, `action.pt` and `processor/`. Restore them with the same base weights.

| Stage | Per-update sampling and objective |
| --- | --- |
| SFT | 64 decisions. Across the schedule, 10% are reviewed. Native examples use a 55/20/25 mix of ordinary silence, anticipated silence and commit. Each bucket must be populated. |
| OPSD | Sample student histories afresh. Select 128 distinct turns, at most eight per source, targeting 64 errors, 32 correct commits and 32 other correct actions. Fill shortfalls from the remaining pool. |
| Continued SFT | Select 76 idle, 26 prep, 12 commit and 14 cancel reference turns without replacement per update, at most eight per source. |

Both continuations default to 200 updates and require at least 16 independent reviewed groups with sufficient turns. Each combines 0.2 times the mean reviewed loss with 1.8 times the mean native replay loss. Replay samples 70 ordinary silent, 26 anticipated silent and 32 commit examples without replacement within each update. The examples above are too small for these quotas.

For OPSD the default is reverse KL with decision-aware selection and a training-only hint containing evidence and action guidance. Change one setting per comparison.

| Option | Change |
| --- | --- |
| `--loss forward_kl` or `--loss jsd` | Change the divergence while keeping the teacher detached. |
| `--selection uniform` | Ignore correctness when selecting from the same rollout pool. |
| `--hint action_only` | Supply only the recomputed action to the teacher. |
| `--loss hard_ce` | Train directly on the recomputed labels, skipping the teacher. |
