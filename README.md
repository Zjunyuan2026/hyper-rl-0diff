<!-- markdownlint-disable MD033 -->
<h1 id="hyper-rl" align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hyper-rl-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/hyper-rl-logo.svg">
    <img src="docs/assets/hyper-rl-logo.svg" alt="HyperRL" width="309">
  </picture>
</h1>
<p align="center"><strong>Simple to use · Easy to extend · Ascend-friendly</strong></p>
<p align="center"><strong>English</strong> | <a href="README.zh.md">简体中文</a></p>
<p align="center"><a href="#why-hyper-rl">Why Hyper-RL</a> · <a href="#architecture">Architecture</a> · <a href="#installation-and-environment">Installation</a> · <a href="#quick-start">Quick Start</a> · <a href="#examples">Examples</a> · <a href="#documentation">Documentation</a></p>
<!-- markdownlint-enable MD033 -->

---

## Introduction

Hyper-RL is a reinforcement learning framework for large language models and tool-using agents. HyperParallel provides parallel training, vLLM provides sampling, and Hyper-RL connects tasks, trajectories, learning, and policy publication.

---

<!-- markdownlint-disable-next-line MD033 -->
<a id="why-hyper-rl"></a>

## 🌟 Why Hyper-RL

Optional [OPD/MOPD](examples/distillation/README.md) reuses the synchronous training pipeline with a single teacher, per-sample routing across multiple teachers,
pure distillation, or joint optimization with task RL. The current objective is sampled k1 PG and requires strict tokenizer compatibility.

### 🪶 Simple to Use

Reduce deployment dependencies while keeping training easy to understand and run.

- **Minimal stack:** HyperParallel handles training and parallelism; vLLM handles sampling. Synchronous training uses direct orchestration without Ray.
- **Explicit training flow:** SyncTrainer organizes sampling, learning, weight publication, evaluation, and recovery, making execution easier to trace and debug.
- **Clear starting point:** A [pinned runtime image](docker/README.md), model configurations, and launch scripts support a Qwen3-4B [single-step check](#quick-start) of the training pipeline.
- **Human-readable, agent-traceable:** Developers use [feature navigation](docs/rl-navigation.md) to locate configurations, implementations, and tests. Coding agents enter through [AGENTS.md](AGENTS.md) and the [Hyper-RL rules](.agent/rules/hyper-rl.md), reading the same authoritative documents as needed.

### 🧩 Easy to Extend

Clear extension boundaries with a reusable training pipeline.

- **Algorithms decoupled from orchestration:** Advantage estimators and policy losses support registered extensions. Algorithms compatible with existing training roles reuse the Trainer; core orchestration customizes sampling and learning execution mechanisms.
- **Tasks, tools, and rewards in Python:** Replace scoring logic or add tool interactions without modifying distributed training or weight publication. See the [reward example](#replace-the-reward-function).
- **Two agentic interaction styles:** Environment supports framework-driven turns; AgentProgram hosts user programs. Built-in Codex / DeepSeek harnesses perform episode GRPO on actual per-call trajectories; custom programs still require adaptation. See [Agentic RL](docs/agentic_rl.md).
- **Model and backend adaptation at defined boundaries:** New models reuse HyperParallel capabilities with training/inference adapters and weight mapping. Other inference backends can be extended and independently validated in downstream forks. See [extension interfaces](docs/architecture.md#extension-points) and [infrastructure choices](docs/design.md#infrastructure-choices).

### ⚙️ Ascend-Friendly

Organize training and sampling around Ascend computation, memory, and communication capabilities.

- **FSDP training:** Reuse HyperParallel state sharding, prefetching, and compute-communication overlap with validated FSDP, TP, and EP combinations for dense and Qwen3-30B-A3B recipes. See [FSDP optimization](https://github.com/mindspore-ai/hyper-parallel/blob/cb2dabb516bcbbb8a46a6abf62f29cd1f0b3f08d/docs/guide/fsdp.md#fsdp-performance-optimization).
- **Colocated and disjoint deployment:** Qwen3 dense supports shared or separate training/inference devices, publishing weights through NPU IPC or HCCL respectively. Colocated deployment releases and restores sampling resources by phase. MoE currently requires colocation; see [supported capabilities](#supported-capabilities).
- **Streaming weight synchronization:** native-vLLM uses full_gather, sending one bucket at a time over IPC/HCCL and releasing buffers after acknowledgment.

The independent [HyperMulticore](https://github.com/mindspore-ai/hyper-multicore) package provides one-sided communication and multicore MoE compute-communication overlap as an optimization foundation. Hyper-RL integration and end-to-end benefits remain to be validated.

### Published Policies and Probability Records

Preserve generation evidence, check probability differences, and define policy publication boundaries.

- **Original samples throughout training:** Preserve generated tokens, logprobs, action masks, and policy identity, avoiding changes from re-tokenization. Tool feedback and environment observations provide context and do not contribute to policy loss. See the [trajectory contract](hyper_rl/data/contracts.py).
- **Only published policies can sample:** The synchronous flow consumes trajectories from one published version. Sampling resumes only after weight transfer, worker identity checks, and cache reset complete. Parameter publication and probability consistency are validated separately.

---

<!-- markdownlint-disable-next-line MD033 -->
<a id="architecture"></a><a id="架构"></a>

## 🏗️ Architecture

![Hyper-RL architecture](docs/assets/hyper-rl-architecture.svg)

Task extensions, training orchestration, and the inference/parallel-training infrastructure share an explicit sampling-to-publication loop. See the [architecture guide](docs/architecture.md) for component contracts.

---

<!-- markdownlint-disable-next-line MD033 -->
<a id="installation-and-environment"></a><a id="安装与环境"></a>

## 📦 Installation

Clone the standalone repository and use a compatible Linux ARM64 / Ascend runtime. The pinned HyperParallel wheel is included in `.artifacts/` for CPython 3.12; users do not need to build HyperParallel separately.

```bash
git clone --branch master https://github.com/mindspore-ai/hyper-rl.git
cd hyper-rl
```

See [installation](docs/installation.md) and the [runtime image guide](docker/README.md) for dependencies, model/data mounts, and driver requirements.

---

<!-- markdownlint-disable-next-line MD033 -->
<a id="quick-start"></a><a id="快速开始"></a>

## 🚀 Quick Start

Inside the prepared runtime container, run the eight-device Qwen3-4B recipe from the repository root. Replace the model and dataset paths with your mounted locations.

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

Use `--train.max_steps=1` for a one-step smoke run. See the [GSM8K guide](examples/gsm8k/README.md) for prepared data and Docker launchers.

---

<!-- markdownlint-disable-next-line MD033 -->
<a id="examples"></a>

## Examples

| Example | Entry |
| :--- | :--- |
| GSM8K | [Math training](examples/gsm8k/README.md) |
| Search-R1 | [Tool-using agents](docs/search_r1.md) |
| Python code | [Code generation and grading](examples/code/README.md) |
| SWE-Smith | [Repository agents](examples/swe_smith/README.md) |
| OPD/MOPD | [Teacher-guided training](examples/distillation/README.md) |
| Consistency | [Model recipes](hyper_rl/unified_execution/README.md) · [Numerical consistency and graph execution](hyper_rl/unified_execution/docs/architecture.md) · [Qwen3 examples](examples/consistency/README.md) |

---

<!-- markdownlint-disable-next-line MD033 -->
<a id="supported-capabilities"></a><a id="支持范围"></a>

## 📋 Supported Capabilities

Support depends on the model, task, and deployment topology.

| Area | Capabilities |
| :--- | :--- |
| Training | GRPO, GSPO, PPO, and single-node asynchronous GRPO |
| Tasks | Math, tool-using agents, Python code, and SWE-Smith |
| Models | Qwen3 dense/MoE and Qwen3.5-family text recipes |
| Runtime | vLLM sampling, streaming weight synchronization, and checkpoint recovery |
| Optional | Reward Model scoring and OPD/MOPD |

MoE currently supports colocated GRPO. Multimodal and multi-node training remain planned.
See the [examples](examples/) and [deployment guide](docs/vllm_rollout.md) for configurations and validation boundaries.

---

<!-- markdownlint-disable-next-line MD033 -->
<a id="extensions-and-customization"></a><a id="扩展与定制"></a><a id="replace-the-reward-function"></a>

## Extensions

Define tasks, tools, and rewards in Python. The [GSM8K agent](examples/gsm8k/agent.py) is a starting point for reward customization; see [extension points](docs/architecture.md#extension-points) for data, algorithm, and runtime interfaces.

---

<!-- markdownlint-disable-next-line MD033 -->
<a id="documentation"></a><a id="文档"></a>

## 📖 Documentation

| Guide | Contents |
| :--- | :--- |
| [Installation](docs/installation.md) | Runtime and pinned HyperParallel wheel |
| [Architecture](docs/architecture.md) | Training lifecycle and extension interfaces |
| [Agentic RL](docs/agentic_rl.md) | Multi-turn interactions and program agents |
| [vLLM Rollout](docs/vllm_rollout.md) | Deployment, weight synchronization, and supported combinations |
| [DeepSeek-V4.1-Flash on 16 A3 nodes (Chinese)](docs/ds41_16n_0diff.zh.md) | Pinned two-step GSM8K run, colocated HP and vLLM, weight publication and bitwise log probability checks |
| [Miles with the native vLLM-Ascend decoder (Chinese)](docs/ds41_native.zh.md) | After verifying the private operator package, run `DS41_PAGED_OPP=1 bash scripts/ds41_rollout.sh` for two colocated updates on 16 A3 nodes with up to 256 new tokens, printed samples and publication audits. The package passed synthetic checks on two dies. Real checkpoint quality remains unverified |
| [Feature Navigation](docs/rl-navigation.md) | Configuration, implementation, and test entry points |

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development checks and contribution guidelines.

---

## License

Hyper-RL is released under the [Apache License 2.0](LICENSE).
