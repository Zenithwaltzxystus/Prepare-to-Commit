<h1 align="center">Prepare to Commit (P2C)</h1>
<h3 align="center">Learning When to Respond in Streaming Video<br>by Supervising Silent Actions</h3>

<p align="center">
  <a href="https://github.com/Zenithwaltzxystus">Wenxuan&nbsp;Zhao</a><sup>1,2,3</sup>&nbsp;
  <a href="https://xiaokunfeng.github.io/">Xiaokun&nbsp;Feng</a><sup>1,2</sup>&nbsp;
  <a href="https://arxiv.org/search/cs?searchtype=author&amp;query=Wang%2C+Rongkang">Rongkang&nbsp;Wang</a><sup>1,2,3</sup>&nbsp;
  <a href="https://people.ucas.ac.cn/~huangkaiqi?language=en">Kaiqi&nbsp;Huang</a><sup>1,2†</sup><br>
  <sup>1</sup>中国科学院自动化研究所<br>
  <sup>2</sup>中国科学院大学 &nbsp;&nbsp; <sup>3</sup>北京中关村学院<br>
  &thinsp;<sub>† 通讯作者</sub>&thinsp;
</p>

<p align="center">
  <img src="assets/institutions.png" width="770" alt="中国科学院自动化研究所、中国科学院大学、北京中关村学院 × 中关村人工智能研究院">
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.36752"><img src="https://img.shields.io/badge/arXiv-2612.36752-b31b1b?logo=arxiv&amp;logoColor=white" alt="arXiv: 2612.36752"></a>
  <a href="https://huggingface.co/Leslieeez/P2C-OPSD-4B/tree/main"><img src="assets/huggingface-badge.svg" alt="Hugging Face: P2C-OPSD-4B"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2E8555" alt="MIT License"></a>
</p>

<p align="center">
  <a href="#方法概览">方法概览</a> · <a href="#案例">案例</a> ·
  <a href="#实验结果">实验结果</a> · <a href="#快速开始">快速开始</a> ·
  <a href="#复现实验">复现实验</a> ·
  <a href="#引用">引用</a> · <a href="README.md">English</a>
</p>

## 方法概览

**Prepare to Commit（P2C）** 是用于流式视频响应时机学习的框架。它训练一个 4B 控制器，让模型学会在沉默时做什么、何时触发回答。

假设你希望在倒水开始时收到提醒。有人提起水壶，没有倒水就把它放下了。如果控制器已经开始准备提醒，此时应当撤销准备（`cancel`）。如果此前一直在等待，此时就应继续等待（`idle`）。**画面完全相同，正确动作取决于控制器此前做过什么。**

<details>
<summary>查看论文摘要（中文）</summary>

如果事件最终没有发生，先准备再取消的模型与始终等待的模型会得到完全相同的二元时机标签。即使标签细化到了具体动作，当模型偏离参考轨迹时，原本的标签也可能失效。我们提出 Prepare to Commit（P2C），一种在流式视频中监督沉默动作的框架。其四态控制器可以等待、准备回答或取消准备，只有 `commit` 会触发回答。在同策略自蒸馏（OPSD）中，我们结合视觉标注和学生自身的动作历史重新计算监督目标。同一个模型在获得目标和证据后充当教师，学生在没有这些提示的情况下学习教师在合法动作上的概率分布。在 LiveProBench、Omni-MMI 和 IPI Bench 的全部八项时机指标上，P2C-OPSD 均优于对同一控制器继续进行监督微调。在其中六项指标上，蒸馏也优于直接拟合重新计算的目标。与使用完整时间窗口进行推理相比，状态引导的选帧与单次前向动作解码使控制器的中位延迟降低了 31.7%。[代码仓库](https://github.com/Zenithwaltzxystus/Prepare-to-Commit)。

</details>

[![P2C 的训练与在线推理。水壶放下时，若已有准备则应撤销，否则应继续等待。](assets/framework.png)](assets/framework.pdf)

[查看论文图 2（PDF）](assets/framework.pdf)

### P2C 如何学习和推理

- **监督沉默动作。** 二元沉默标签只约束所有合法沉默动作的概率之和，包括等待（`idle`）、准备（`prep`）和有准备时才可执行的撤销（`cancel`）。在经过审查的决策点，视觉标注和动作历史共同确定一个目标动作。只有 `commit` 会触发回答，也可以跳过准备直接响应。
- **同策略自蒸馏（OPSD）。** P2C 沿学生自己的动作轨迹重新计算监督目标。决策感知采样（DAS）优先选取应当撤销却继续等待等错误决策。教师与学生共享参数，只有教师能看到额外的证据和目标动作提示。学生学习教师在合法动作上的概率分布。
- **高效推理。** 控制器保留准备开始前后的关键帧，一次前向计算四个动作的分数。回答模型可提前处理长度受限的输入前缀，触发回答时仅在前缀完全匹配的情况下复用，撤销准备时丢弃缓存。

## 案例

**“有人从水壶向杯子里倒水时，请提醒我。”** 第 12 秒，水壶被放回桌上，P2C 撤销准备并继续观察。第 28 秒，水流出现，P2C 才发出提醒。

[![倒水、保存和上传两个案例。P2C 在提壶又放下后继续观察，并能分开判断保存和上传的完成时刻。](assets/example.png)](assets/example.pdf)

**一次请求，两次提醒。** 在第二个案例中，P2C 在第 **35 秒**提示图片已保存，在第 **52 秒**提示上传完成。[查看论文图 5（PDF）](assets/example.pdf)

## 实验结果

在**四态动作空间相同**的条件下，P2C-OPSD 在三个基准的全部八项时机指标上均优于继续监督微调。两组实验从同一检查点出发，均续训 200 步。下表摘自论文表 1，单位为 %。ES 衡量事件敏感性，PA 衡量主动提醒是否及时，IPI-PT 评估连续轮询下首次响应的时机。

| 控制模型 | LiveProBench ES ↑ | Omni-MMI PA ↑ | IPI Bench PT ↑ |
| :--- | ---: | ---: | ---: |
| P2C-SFT-Zero-4B | 69.86 | 43.00 | 41.05 |
| + Vanilla SFT | 71.19 | 49.00 | 43.52 |
| **+ P2C-OPSD** | **74.11** | **57.00** | **44.34** |

与继续监督微调相比，P2C-OPSD 在三项指标上分别提升 **2.92、8.00 和 0.82** 个百分点。Omni-MMI PA 的 200 个请求中，P2C-OPSD 发出的提醒总数少了 1 次，准时提醒从 **98 次**增加到 **114 次**。

- **蒸馏与硬标签对照（表 3）。** 两组都根据各自的动作历史重算目标，并采用相同的决策筛选规则。与直接拟合目标动作相比，蒸馏教师的动作分布在八项时机指标中有**六项**得分更高。
- **控制器延迟（表 4）。** 与完整时间窗口推理相比，状态引导的选帧和单次前向动作解码将控制器中位延迟从 **131.92 ms 降至 90.09 ms**，降幅为 31.7%，不含预处理时间。

## 快速开始

使用 Python 3.10 或更高版本即可回放图 5(a) 的监督规则。示例使用给定的事件阶段，无需模型权重或视频。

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

如果此前没有准备，第 12 秒同样的撤回动作对应的目标就变成了 `idle`。从视频预测动作的步骤见[视频推理指南](inference/README.md)。

| 任务 | 代码入口 |
| :--- | :--- |
| 训练控制模型 | [数据与命令](training/README.md) · [训练流程](training/train.py) · [损失函数](training/objectives.py) |
| 运行视频推理 | [视频推理入口](inference/video.py) · [控制模型](inference/controller.py) |
| 优化推理效率 | [时序选帧](efficiency/selection.py) · [动作解码](efficiency/timing.py) · [推测预填充](efficiency/prefill.py) |
| 评测预测结果 | [输入格式](evaluation/README.md) · [评分脚本](evaluation/score.py) |

## 仓库结构

```text
assets/       论文插图与 PNG 预览
training/     监督目标、学生轨迹、采样、SFT 和 OPSD
inference/    监督规则示例和视频控制模型
efficiency/   时序选帧、动作解码和回答模型缓存
evaluation/   时机与响应结果的离线评分
```

## 复现实验

仓库提供代码及两张论文插图。基础模型、视频和标注需要自行准备，训练生成的适配器保存在本地。仓库不包含模型权重、私有训练数据划分或实验日志。

### 1. 配置环境

训练和模型推理需要支持 BF16 的 NVIDIA GPU。选择与 CUDA 环境匹配的 PyTorch 和 torchvision，确保 Transformers 支持 `Qwen3_5ForConditionalGeneration`。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
```

### 2. 训练控制模型

按[数据格式和采样要求](training/README.md#prepare-the-data)准备原生二态标注和审查后的四态标注，将下方路径替换为本地 Qwen3.5-4B 目录。

```bash
BASE=/path/to/Qwen3.5-4B
python training/train.py --stage sft --base "$BASE" \
    --native native.jsonl --reviewed reviewed.jsonl --output runs/sft
python training/train.py --stage opsd --base "$BASE" --init runs/sft/step00256 \
    --native native.jsonl --reviewed reviewed.jsonl --output runs/opsd
```

复现继续监督微调的对照组时，使用相同的初始适配器，将第二条训练命令改为 `--stage csft`，并另设输出目录。散度、采样、教师提示和硬标签对照的设置见[训练说明](training/README.md#train)。

### 3. 视频推理与评分

```bash
python -m inference.video --id kettle --video kettle.mp4 \
    --request "Tell me when water starts pouring." \
    --base "$BASE" --checkpoint runs/opsd/step00200 > predictions.jsonl
```

该命令记录一条请求的动作历史和响应时刻。评测时请遵循[各任务的输入格式和轮询协议](evaluation/README.md)。选帧和回答生成的用法见[推理优化说明](efficiency/README.md)。

## 引用

```bibtex
@misc{zhao2026prepare,
  title         = {Prepare to Commit: Learning When to Respond in Streaming Video by Supervising Silent Actions},
  author        = {Wenxuan Zhao and Xiaokun Feng and Rongkang Wang and Kaiqi Huang},
  year          = {2026},
  eprint        = {2612.36752},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.36752}
}
```

## 致谢与许可

P2C 使用了 [Qwen](https://github.com/QwenLM)、[Transformers](https://github.com/huggingface/transformers)、[PEFT](https://github.com/huggingface/peft) 和 [PyTorch](https://github.com/pytorch/pytorch)。

本仓库代码采用 [MIT 许可证](LICENSE)。模型和数据集遵循各自的许可协议。
