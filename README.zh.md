<!-- markdownlint-disable MD033 -->
<h1 id="hyper-rl" align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hyper-rl-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/hyper-rl-logo.svg">
    <img src="docs/assets/hyper-rl-logo.svg" alt="HyperRL" width="309">
  </picture>
</h1>
<p align="center"><strong>极简易用 · 易于扩展 · 昇腾亲和</strong></p>
<p align="center"><a href="README.md">English</a> | <strong>简体中文</strong></p>
<p align="center"><a href="#why-hyper-rl">Why Hyper-RL</a> · <a href="#architecture">架构</a> · <a href="#installation-and-environment">安装</a> · <a href="#quick-start">快速开始</a> · <a href="#examples">示例</a> · <a href="#documentation">文档</a></p>
<!-- markdownlint-enable MD033 -->

---

## 介绍

Hyper-RL 是面向大语言模型与工具调用 Agent 的强化学习框架。HyperParallel 提供并行训练，vLLM 提供推理采样，Hyper-RL 连接任务、轨迹、学习与策略发布。

---

<!-- markdownlint-disable-next-line MD033 -->
<a id="why-hyper-rl"></a>

## 🌟 Why Hyper-RL

可选 [OPD/MOPD](examples/distillation/README.zh.md) 复用同步训练链路，支持单教师、按样本路由的多教师、
纯蒸馏或与任务 RL 联合优化；当前目标为 sampled k1 PG，要求 tokenizer 严格兼容。

### 🪶 极简易用

减少部署依赖，保持训练流程易于理解和运行。

- **精简技术栈**：HyperParallel 负责训练与并行，vLLM 负责采样；同步训练直接编排，无需 Ray。
- **显式训练流程**：SyncTrainer 组织采样、学习、权重发布、评估与恢复，便于追踪执行和定位问题。
- **明确的运行起点**：提供[固定运行镜像](docker/README.zh.md)、模型配置与启动脚本，通过 Qwen3-4B [单步检查](#快速开始)验证训练链路。
- **人类可读，Agent 可追踪**：人类通过[功能导航](docs/rl-navigation.zh.md)定位配置、实现与测试；开发 Agent 从 [AGENTS.md](AGENTS.md) 进入 [Hyper-RL 规则](.agent/rules/hyper-rl.md)，按任务读取同一套权威文档。

### 🧩 易于扩展

明确扩展边界，复用已有训练链路。

- **算法与编排解耦**：Advantage 与 policy loss 可注册扩展，兼容现有训练角色的算法无需复制 Trainer；采样与学习的执行机制由核心编排定制。
- **Python 定义任务、工具与奖励**：替换评分逻辑或增加工具交互，无需修改分布式训练与权重发布实现。见[奖励定制示例](#替换奖励函数)。
- **两种 Agentic 交互方式**：Environment 由框架驱动逐轮交互，AgentProgram 承载用户程序；内置 Codex / DeepSeek Harness 按真实逐调用轨迹进行 episode GRPO，自定义程序仍需适配。见 [Agentic RL](docs/agentic_rl.zh.md)。
- **模型与后端按边界适配**：新模型复用 HyperParallel 能力，补齐训推适配与权重映射；其他推理后端可在下游 fork 中扩展并独立验证。见[扩展接口](docs/architecture.zh.md#扩展点)与[基础设施选型](docs/design.zh.md#基础设施选型)。

### ⚙️ 昇腾亲和

结合昇腾的计算、内存与通信能力组织训练和采样。

- **FSDP 并行训练**：复用 HyperParallel 的状态分片能力及预取、通算重叠等优化机制，以已验证的 FSDP、TP、EP 组合支持 dense 与 Qwen3-30B-A3B 已验证配方。见 [FSDP 优化](https://github.com/mindspore-ai/hyper-parallel/blob/cb2dabb516bcbbb8a46a6abf62f29cd1f0b3f08d/docs/guide/fsdp.zh.md#fsdp-性能优化)。
- **共卡与分离部署**：Qwen3 dense 支持训推共卡或独立设备部署，分别通过 NPU IPC、HCCL 发布权重；共卡按阶段释放与恢复采样侧资源。MoE 当前限于共卡，见[支持范围](#支持范围)。
- **流式权重同步**：native-vLLM 使用 full_gather，经 IPC/HCCL 逐桶发送并在确认后释放缓冲。

独立的 [HyperMulticore](https://github.com/mindspore-ai/hyper-multicore) 提供单边通信与多核 MoE 通算重叠能力，可作为底层优化基础；其 Hyper-RL 接入与端到端收益待验证。

### 已发布策略与概率记录

保留生成依据，校验概率差异，明确策略发布边界。

- **原始样本贯通训练**：保留生成 token、logprobs、动作掩码与策略身份，避免重新分词改变样本；工具反馈与环境观察仅作为上下文，不参与 policy loss。见[轨迹合同](hyper_rl/data/contracts.py)。
- **已发布策略才可采样**：同步流程消费同一已发布版本的轨迹；新权重完成传输、worker 身份校验与缓存重置后才恢复采样，参数发布与概率一致性分别验证。

---

<!-- markdownlint-disable-next-line MD033 -->
<a id="architecture"></a><a id="架构"></a>

## 🏗️ 架构

![Hyper-RL architecture](docs/assets/hyper-rl-architecture.svg)

任务扩展、训练编排与推理/并行训练基础设施共用显式的采样到策略发布闭环。组件职责与接口见[架构指南](docs/architecture.zh.md)。

---

<!-- markdownlint-disable-next-line MD033 -->
<a id="installation-and-environment"></a><a id="安装与环境"></a>

## 📦 安装

克隆独立仓库，并准备兼容的 Linux ARM64 / Ascend 运行环境。固定版本的 HyperParallel wheel 已包含在 `.artifacts/`，适用于 CPython 3.12，无需自行构建 HyperParallel。

```bash
git clone --branch master https://github.com/mindspore-ai/hyper-rl.git
cd hyper-rl
```

依赖、模型/数据挂载和驱动要求见[安装说明](docs/installation.md)与[运行镜像指南](docker/README.zh.md)。

---

<!-- markdownlint-disable-next-line MD033 -->
<a id="quick-start"></a><a id="快速开始"></a>

## 🚀 快速开始

在准备好的运行容器内，从仓库根目录启动八卡 Qwen3-4B 配方。请将模型和数据集路径替换为实际挂载位置。

```bash
bash docker/install_runtime.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
torchrun --standalone --nproc_per_node=8 \
  scripts/train_rl.py examples/gsm8k/configs/qwen3_4b_gsm8k_gspo.yaml \
  --model.weights_path=/path/to/Qwen3-4B \
  --model.tokenizer_path=/path/to/Qwen3-4B \
  --data.train_path=/path/to/gsm8k/train.parquet \
  --data.test_path=/path/to/gsm8k/test.parquet \
  --train.max_steps=2
```

单步冒烟检查可设置 `--train.max_steps=1`。数据准备与 Docker 启动脚本见 [GSM8K 指南](examples/gsm8k/README.zh.md)。

---

<!-- markdownlint-disable-next-line MD033 -->
<a id="examples"></a>

## 示例

| 示例 | 入口 |
| :--- | :--- |
| GSM8K | [数学训练](examples/gsm8k/README.zh.md) · [DeepSeek V4.1 单测与 8/16 设备训推验证](examples/gsm8k/README.zh.md#deepseek-v4-1-parallel) |
| Search-R1 | [工具调用 Agent](docs/search_r1.zh.md) |
| Python 代码 | [代码生成与评分](examples/code/README.zh.md) |
| SWE-Smith | [仓库型 Agent](examples/swe_smith/README.zh.md) |
| OPD/MOPD | [教师指导训练](examples/distillation/README.zh.md) |
| 训推一致性 | [三类模型使用指南](hyper_rl/unified_execution/README.md) · [技术实现](hyper_rl/unified_execution/docs/architecture.md) · [Qwen3 示例](examples/consistency/README.md) |

---

<!-- markdownlint-disable-next-line MD033 -->
<a id="supported-capabilities"></a><a id="支持范围"></a>

## 📋 支持范围

支持情况取决于模型、任务及部署拓扑。

| 类别 | 能力 |
| :--- | :--- |
| 训练 | GRPO、GSPO、PPO，以及单机异步 GRPO |
| 任务 | 数学、工具调用 Agent、Python 代码和 SWE-Smith |
| 模型 | Qwen3 Dense/MoE，以及 Qwen3.5 系列文本配方 |
| 运行时 | vLLM 采样、流式权重同步和 checkpoint 恢复 |
| 可选功能 | Reward Model 评分及 OPD/MOPD |

MoE 当前仅支持共卡 GRPO；多模态和多机训练仍属于规划方向。
具体配置及验证边界见[示例](examples/)和[部署指南](docs/vllm_rollout.md)。

---

<!-- markdownlint-disable-next-line MD033 -->
<a id="extensions-and-customization"></a><a id="扩展与定制"></a><a id="replace-the-reward-function"></a><a id="替换奖励函数"></a>

## 扩展

使用 Python 定义任务、工具与奖励。[GSM8K agent](examples/gsm8k/agent.py) 可作为自定义奖励的起点；数据、算法及运行时接口见[扩展入口](docs/architecture.zh.md#扩展点)。

---

<!-- markdownlint-disable-next-line MD033 -->
<a id="documentation"></a><a id="文档"></a>

## 📖 文档

| 指南 | 内容 |
| :--- | :--- |
| [安装说明](docs/installation.md) | 运行环境与固定 HyperParallel wheel |
| [架构](docs/architecture.zh.md) | 训练生命周期与扩展接口 |
| [Agentic RL](docs/agentic_rl.zh.md) | 多轮交互与程序型 Agent |
| [vLLM Rollout](docs/vllm_rollout.zh.md) | 部署、权重同步与支持组合 |
| [DeepSeek-V4.1-Flash 16 节点复跑指南](docs/ds41_16n_0diff.zh.md) | A3 共卡、HP → vLLM 发布、GSM8K 两步 GRPO 与逐 token 0diff 验收 |
| [Miles 原生 vLLM-Ascend 两步 GRPO](docs/ds41_native.zh.md) | 验证独立算子包后运行 `DS41_PAGED_OPP=1 bash scripts/ds41_rollout.sh`。16 台 A3 共卡，最多生成 256 个新 token，打印样例并审计两次权重发布。新包已通过两颗 Die 的合成权重检查，真实权重效果待验 |
| [功能导航](docs/rl-navigation.zh.md) | 配置、实现和测试入口 |

---

## 参与贡献

开发检查与贡献流程见 [CONTRIBUTING.zh.md](CONTRIBUTING.zh.md)。

---

## 许可证

Hyper-RL 使用 [Apache License 2.0](LICENSE) 许可证。
