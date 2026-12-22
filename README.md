<h1 align="center">Prepare to Commit (P2C)</h1>
<h3 align="center">Four-State On-Policy Self-Distillation<br>for Proactive Video Response Timing</h3>

<p align="center">
  <a href="inference/README.md"><img src="https://img.shields.io/badge/Controller-Qwen3.5--4B-334155" alt="Qwen3.5-4B controller"></a>
  <a href="training/README.md"><img src="https://img.shields.io/badge/Training-OPSD-0F766E" alt="On-policy self-distillation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2E8555" alt="MIT License"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> · <a href="#example">Example</a> ·
  <a href="#results">Results</a> · <a href="#quick-start">Quick Start</a> ·
  <a href="#reproduction">Reproduction</a> ·
  <a href="#citation">Citation</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

## Overview

**Prepare to Commit (P2C)** trains a 4B video controller to decide when to speak. A lifted kettle might be about to pour, or it might go straight back on the table. Both moments call for silence. A binary label gives the controller the same learning signal for preparing a response and withdrawing it.

[![P2C training and inference. A student rolls out its own actions, a hinted teacher scores the reached states, and only a commit triggers an answer.](assets/framework.png)](assets/framework.pdf)

**How P2C learns.** The controller first learns from binary timing labels and reviewed four-action examples. During on-policy self-distillation (OPSD), it revisits decisions using its own history. A teacher with the same parameters sees an extra training hint with visual evidence and the action appropriate for that history. The student learns from the teacher's distribution over legal actions. [View Figure 2 (PDF)](assets/framework.pdf)

### Highlights

- **Four actions, one public response.** `idle` waits, `prep` starts or maintains private work, and `cancel` discards it while keeping the request active. Only `commit` triggers a response, with or without prior preparation.
- **History changes the target.** When the kettle is put down, the target is `cancel` if preparation is pending and `idle` otherwise. Decision-aware selection revisits mistakes alongside successful decisions.
- **Efficient streaming.** The controller can retain frames around preparation onset and score four action logits in one pass. The answer model can reuse a prepared prefix after an exact match.

## Example

**“Notify me when someone pours water from the kettle into the cup.”** At 12 seconds the kettle goes back down. P2C cancels preparation and keeps watching. At 28 seconds water starts flowing and P2C commits.

[![Two timing examples. P2C waits through a false start before pouring, then distinguishes saving a file from completing its upload.](assets/example.png)](assets/example.pdf)

**Two requested events.** In the second example, P2C reports the save at **35 s** and the completed upload at **52 s**. [View Figure 5 (PDF)](assets/example.pdf)

## Results

Selected timing scores from Table 1 (%). Both continuations start from the same four-state controller and train for 200 updates. ES measures event sensitivity, PA measures proactive alerting, and IPI-PT scores the first response under continuous polling.

| Controller | LiveProBench ES ↑ | Omni-MMI PA ↑ | IPI Bench PT ↑ |
| :--- | ---: | ---: | ---: |
| P2C-SFT-Zero-4B | 69.86 | 43.00 | 41.05 |
| + Vanilla SFT | 71.19 | 49.00 | 43.52 |
| **+ P2C-OPSD** | **74.11** | **57.00** | **44.34** |

Compared with continued SFT, P2C-OPSD gains **2.92**, **8.00** and **0.82** points, respectively. On Omni-MMI PA, **114 of 200** requests receive an on-time alert, up from **98**, even though the controller issues one fewer alert overall.

## Quick Start

Run the target rule from Figure 5(a) with Python 3.10 or later. This example uses annotated phases and needs no model or video.

```bash
git clone https://github.com/Zenithwaltzxystus/Prepare-to-Commit.git
cd Prepare-to-Commit
python -m inference.demo
```

```text
 Time   Evidence        Action   Pending   Notify
  8s    preparation     prep     0 -> 1    no
 12s    withdrawal      cancel   1 -> 0    no
 24s    preparation     prep     0 -> 1    no
 28s    fulfillment     commit   1 -> 0    yes
```

With no preparation pending, the same withdrawal at 12 seconds gives `idle`. To predict actions from pixels, see [Video inference](inference/README.md).

| Task | Entry points |
| :--- | :--- |
| Train a controller | [Data and commands](training/README.md) · [Training loop](training/train.py) · [Objectives](training/objectives.py) |
| Run on video | [Video CLI](inference/video.py) · [Controller](inference/controller.py) |
| Optimize inference | [Frame selection](efficiency/selection.py) · [Action decoding](efficiency/timing.py) · [Speculative prefill](efficiency/prefill.py) |
| Evaluate saved predictions | [Input formats](evaluation/README.md) · [Scorers](evaluation/score.py) |

## Repository Layout

```text
assets/       Paper figures and PNG previews
training/     Supervision, rollout, selection, SFT and OPSD
inference/    Target-rule demo and video controller
efficiency/   Frame selection, action decoding and Worker caching
evaluation/   Offline timing and response scorers
```

## Reproduction

This release contains code and two paper figures. Supply the base model, videos and annotations separately. Training produces local adapters. Model weights, private training splits and experiment logs are excluded.

### 1. Set up the environment

Use a BF16-capable NVIDIA GPU for training and model inference. Choose compatible PyTorch and torchvision builds for your CUDA installation. Transformers must expose `Qwen3_5ForConditionalGeneration`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
```

### 2. Train the controller

Prepare [native and reviewed JSONL files](training/README.md#prepare-the-data) with the required sampling pools. Replace the base path with your local Qwen3.5-4B directory.

```bash
BASE=/path/to/Qwen3.5-4B
python training/train.py --stage sft --base "$BASE" \
    --native native.jsonl --reviewed reviewed.jsonl --output runs/sft
python training/train.py --stage opsd --base "$BASE" --init runs/sft/step00256 \
    --native native.jsonl --reviewed reviewed.jsonl --output runs/opsd
```

For the matched continued-SFT baseline, use `--stage csft` with the same initial adapter and a new output directory. See [training options](training/README.md#train) for the divergence, sampling, hint and hard-label comparisons.

### 3. Run inference and score predictions

```bash
python -m inference.video --id kettle --video kettle.mp4 \
    --request "Tell me when water starts pouring." \
    --base "$BASE" --checkpoint runs/opsd/step00200 > predictions.jsonl
```

The command records actions and commit times for one request. For benchmark evaluation, follow the [per-task input and polling conventions](evaluation/README.md). The [efficiency guide](efficiency/README.md) covers optional frame compression and answer generation.

## Citation

```bibtex
@misc{zhao2026prepare,
  title  = {Prepare to Commit: Four-State On-Policy Self-Distillation for Proactive Video Response Timing},
  author = {Wenxuan Zhao and Xiaokun Feng and Rongkang Wang and Duyu Tang and Kaiqi Huang},
  year   = {2026},
  url    = {https://github.com/Zenithwaltzxystus/Prepare-to-Commit}
}
```

## Acknowledgements and License

P2C uses [Qwen](https://github.com/QwenLM), [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft) and [PyTorch](https://github.com/pytorch/pytorch).

The code is released under the [MIT License](LICENSE). Models and datasets retain their respective licenses.
