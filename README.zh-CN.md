<h1 align="center">Prepare to Commit (P2C)</h1>
<h3 align="center">Four-State On-Policy Self-Distillation<br>for Proactive Video Response Timing</h3>

<p align="center">
  <a href="inference/README.md"><img src="https://img.shields.io/badge/Controller-Qwen3.5--4B-334155" alt="Qwen3.5-4B controller"></a>
  <a href="training/README.md"><img src="https://img.shields.io/badge/Training-OPSD-0F766E" alt="On-policy self-distillation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2E8555" alt="MIT License"></a>
</p>

<p align="center">
  <a href="#方法概览">方法概览</a> · <a href="#案例">案例</a> ·
  <a href="#实验结果">实验结果</a> · <a href="#快速开始">快速开始</a> ·
  <a href="#复现实验">复现实验</a> ·
  <a href="#引用">引用</a> · <a href="README.md">English</a>
</p>

## 方法概览

**Prepare to Commit（P2C）** 训练一个 4B 控制模型，让它在持续观察视频时判断何时开口。用户希望在倒水时收到提醒。有人提起水壶，随后又将它放下。两个时刻都应该保持沉默，但前者可以开始准备，后者需要撤销准备。二态标签把这两个时刻都标为“沉默”，模型即使忽略这个变化，也能得到正确的标签。

[![P2C 的训练与在线推理。学生沿自己的动作历史做决策，教师提供带提示的动作分布，只有 commit 会触发回答。](assets/framework.png)](assets/framework.pdf)

**P2C 如何学习。** 控制模型先从二态时机标签和经过审查的四态样本中学习。在同策略自蒸馏（OPSD）阶段，模型沿自己的历史做决策，再根据可见证据和已经采取的动作重新确定监督目标。教师与学生共享参数，教师在训练时额外看到证据和动作提示，学生学习教师在合法动作上的概率分布。[查看论文图 2（PDF）](assets/framework.pdf)

### 方法亮点

- **沉默时也能作出不同决策。** `idle` 等待并保留已有准备，`prep` 开始或维持准备，`cancel` 撤销准备并保留用户请求。只有 `commit` 触发回答，也可以跳过准备直接响应。
- **同一画面，目标取决于历史。** 水壶放下时，有准备待撤销就选 `cancel`，此前一直在等待就选 `idle`。决策感知采样（DAS）兼顾犯错的时刻和正确决策。
- **利用准备状态提高推理效率。** 控制模型可以保留准备开始前后的关键帧，一次前向计算四个动作分数。回答模型可以提前处理稳定的输入前缀，在精确匹配时复用计算结果。

## 案例

**“有人从水壶向杯子里倒水时，请提醒我。”** 第 12 秒，水壶被放回桌上，P2C 撤销准备并继续观察。第 28 秒，水流出现，P2C 才发出提醒。

[![倒水、保存和上传两个案例。P2C 在提壶又放下后继续观察，并能分开判断保存和上传的完成时刻。](assets/example.png)](assets/example.pdf)

**一次请求，两次提醒。** 在第二个案例中，P2C 在第 **35 秒**提示图片已保存，在第 **52 秒**提示上传完成。[查看论文图 5（PDF）](assets/example.pdf)

## 实验结果

下表摘自论文表 1，单位为 %。两组续训从同一四态模型出发，均训练 200 步。ES 衡量事件敏感性，PA 衡量主动提醒是否及时，IPI-PT 评估连续轮询下首次响应的时机。

| 控制模型 | LiveProBench ES ↑ | Omni-MMI PA ↑ | IPI Bench PT ↑ |
| :--- | ---: | ---: | ---: |
| P2C-SFT-Zero-4B | 69.86 | 43.00 | 41.05 |
| + Vanilla SFT | 71.19 | 49.00 | 43.52 |
| **+ P2C-OPSD** | **74.11** | **57.00** | **44.34** |

与继续监督微调相比，P2C-OPSD 在三项指标上分别提升 **2.92、8.00 和 0.82** 个百分点。Omni-MMI PA 的 200 个请求中，P2C-OPSD 发出的提醒总数少了 1 次，准时提醒从 **98 次**增加到 **114 次**。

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
  title  = {Prepare to Commit: Four-State On-Policy Self-Distillation for Proactive Video Response Timing},
  author = {Wenxuan Zhao and Xiaokun Feng and Rongkang Wang and Duyu Tang and Kaiqi Huang},
  year   = {2026},
  url    = {https://github.com/Zenithwaltzxystus/Prepare-to-Commit}
}
```

## 致谢与许可

P2C 使用了 [Qwen](https://github.com/QwenLM)、[Transformers](https://github.com/huggingface/transformers)、[PEFT](https://github.com/huggingface/peft) 和 [PyTorch](https://github.com/pytorch/pytorch)。

本仓库代码采用 [MIT 许可证](LICENSE)。模型和数据集遵循各自的许可协议。
