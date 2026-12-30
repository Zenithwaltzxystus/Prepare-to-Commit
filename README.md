<h1 align="center">Prepare to Commit (P2C)</h1>
<h3 align="center">Learning When to Respond in Streaming Video<br>by Supervising Silent Actions</h3>

<p align="center">
  Wenxuan&nbsp;Zhao<sup>1,2,5</sup>&nbsp;&nbsp;Xiaokun&nbsp;Feng<sup>1,2</sup>&nbsp;
  Rongkang&nbsp;Wang<sup>1,2,5</sup>&nbsp;&nbsp;Zhongyu&nbsp;Shi<sup>3</sup>&nbsp;
  Chusen&nbsp;Li<sup>4</sup>&nbsp;&nbsp;Kaiqi&nbsp;Huang<sup>1,2†</sup><br>
  <sup>1</sup>Institute&nbsp;of&nbsp;Automation, Chinese&nbsp;Academy&nbsp;of&nbsp;Sciences &nbsp;&nbsp; <sup>2</sup>University&nbsp;of&nbsp;Chinese&nbsp;Academy&nbsp;of&nbsp;Sciences<br>
  <sup>3</sup>Peking&nbsp;University &nbsp;&nbsp; <sup>4</sup>Fudan&nbsp;University &nbsp;&nbsp; <sup>5</sup>Zhongguancun&nbsp;Academy<br>
  &thinsp;<sub>† Corresponding author</sub>&thinsp;
</p>

<p align="center">
  <img src="assets/institutions.png" width="690" alt="Institute of Automation, Chinese Academy of Sciences · University of Chinese Academy of Sciences · Peking University · Fudan University · Zhongguancun Academy × Zhongguancun Institute of Artificial Intelligence">
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.36752"><img src="https://img.shields.io/badge/arXiv-2612.36752-b31b1b?logo=arxiv&amp;logoColor=white" alt="arXiv: 2612.36752"></a>
  <a href="https://huggingface.co/Leslieeez/P2C-OPSD-4B/tree/main"><img src="assets/huggingface-badge.svg" alt="Hugging Face: P2C-OPSD-4B"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2E8555" alt="MIT License"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> · <a href="#example">Example</a> ·
  <a href="#results">Results</a> · <a href="#quick-start">Quick Start</a> ·
  <a href="#reproduction">Reproduction</a> ·
  <a href="#citation">Citation</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

## Overview

**Prepare to Commit (P2C)** is a framework for learning when to respond in streaming video. Its 4B controller learns what to do while silent and when to trigger a response.

Suppose you ask for an alert when water starts pouring. Someone lifts the kettle and puts it back down without pouring. If the controller started preparing an alert, it should cancel that preparation (`cancel`). If it waited, it should keep waiting (`idle`). **For the same video, the correct action depends on the controller's history.**

<details>
<summary>Read the paper abstract</summary>

If an event never occurs, a model that prepares and then cancels receives the same binary timing labels as one that simply waits. Even a fine-grained label can become invalid when the model departs from the reference trajectory. We introduce Prepare to Commit (P2C), a framework for supervising silent actions in streaming video. Its four-state controller can wait, prepare a response, or cancel that preparation. Only `commit` triggers an answer. During on-policy self-distillation (OPSD), we recompute targets from visual annotations and the student's own action history. Given the target and evidence, the model acts as its own teacher. The unhinted student matches the teacher's distribution over legal actions. Across LiveProBench, Omni-MMI, and IPI Bench, P2C-OPSD outperforms continued supervised fine-tuning of the same controller on all eight timing metrics. Distillation also outperforms fitting the recomputed targets directly on six of these metrics. State-guided frame selection and single-pass action decoding reduce median controller latency by 31.7% relative to full-window inference. Code is available at <https://github.com/Zenithwaltzxystus/Prepare-to-Commit>.

</details>

[![P2C training and inference. When the kettle goes back down, the target is cancel if preparation is pending and idle otherwise.](assets/framework.png)](assets/framework.pdf)

[View Figure 2 (PDF)](assets/framework.pdf)

### How P2C learns and acts

- **Supervising silent actions.** A silence label constrains the total probability of waiting (`idle`), preparing (`prep`) and, when preparation is pending, canceling (`cancel`). At reviewed moments, visual evidence and action history identify a single target. Only `commit` triggers a response, with or without prior preparation.
- **On-policy self-distillation (OPSD).** P2C recomputes targets on the student's own trajectories. Decision-aware selection (DAS) prioritizes mistakes such as missed cancellations. The teacher and student share parameters. Only the teacher receives a hint with the annotated evidence and target action. The student learns to match the teacher's distribution over legal actions.
- **Efficient inference.** The controller keeps frames around the start of preparation and scores all four actions in one pass. The answer model can prefill a bounded prefix, reuse it on an exact match at commitment, or discard it on cancellation.

## Example

**“Notify me when someone pours water from the kettle into the cup.”** At 12 seconds the kettle goes back down. P2C cancels preparation and keeps watching. At 28 seconds water starts flowing and P2C commits.

[![Two timing examples. P2C waits through a false start before pouring, then distinguishes saving a file from completing its upload.](assets/example.png)](assets/example.pdf)

**Two requested events.** In the second example, P2C reports the save at **35 s** and the completed upload at **52 s**. [View Figure 5 (PDF)](assets/example.pdf)

## Results

With the **four-state action space held fixed**, P2C-OPSD scores higher than continued supervised fine-tuning on all eight timing metrics across three benchmarks. Both runs start from the same checkpoint and train for 200 updates. Table 1 reports event sensitivity (ES), proactive alerting (PA) and the timing of the first response under continuous polling (IPI-PT), among other metrics. Scores are percentages.

| Controller | LiveProBench ES ↑ | Omni-MMI PA ↑ | IPI Bench PT ↑ |
| :--- | ---: | ---: | ---: |
| P2C-SFT-Zero-4B | 69.86 | 43.00 | 41.05 |
| + Vanilla SFT | 71.19 | 49.00 | 43.52 |
| **+ P2C-OPSD** | **74.11** | **57.00** | **44.34** |

Compared with continued SFT, P2C-OPSD gains **2.92**, **8.00** and **0.82** points, respectively. On Omni-MMI PA, it responds on time to **114 of 200** requests, up from **98**, while issuing one fewer alert overall.

- **Distillation vs. hard labels (Table 3).** Both variants recompute targets on their own histories and use the same selection rule. Distilling the teacher's action distribution outperforms fitting the targets directly on **six of eight** timing metrics.
- **Controller latency (Table 4).** State-guided frame selection and single-pass action decoding reduce median latency from **131.92 ms to 90.09 ms** (31.7%) relative to full-window inference, excluding preprocessing.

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
  title         = {Prepare to Commit: Learning When to Respond in Streaming Video by Supervising Silent Actions},
  author        = {Wenxuan Zhao and Xiaokun Feng and Rongkang Wang and Zhongyu Shi and Chusen Li and Kaiqi Huang},
  year          = {2026},
  eprint        = {2612.36752},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.36752}
}
```

## Acknowledgements and License

P2C uses [Qwen](https://github.com/QwenLM), [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft) and [PyTorch](https://github.com/pytorch/pytorch).

The code is released under the [MIT License](LICENSE). Models and datasets retain their respective licenses.
