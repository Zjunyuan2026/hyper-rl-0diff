# Unified Execution

Hyper-RL 让训练和推理复用 HyperParallel（HP）的模型、权重语义和关键数值计算。
模型目录负责选择组件。HP 管理训练和并行布局，vLLM 管理调度、缓存和采样。

[DeepSeek-V4.1 训推一致性设计](docs/deepseek_v41.md)介绍两端如何共用 HP 模型、
对齐整段与分页 Attention 的计算，并在保持 MoE 数值一致的同时回放局部静态图。

## 从模型出发

| 模型 | 训练和建模 | 推理入口 | 验证范围 |
| --- | --- | --- | --- |
| [Qwen3 / Qwen3-MoE](models/qwen3/registration.py) | [HP 构造和分片](../workers/adapters/qwen3.py)、[GQA 转换](models/qwen3/attention.py) | [编译注册](models/qwen3/entrypoints.py)、[worker](models/qwen3/rollout.py) | [分布式配方与拓扑](../../examples/consistency/README.md) |
| [DeepSeek-V4.1](models/deepseek_v41/registration.py) | [共享工厂](models/deepseek_v41/builder.py)、[动作打分](models/deepseek_v41/training.py) | [直接注册](models/deepseek_v41/rollout.py)、[增量 Attention](models/deepseek_v41/attention.py)、[MoE](models/deepseek_v41/moe.py) | [BF16、分页缓存和单机 EP 配方](models/deepseek_v41/README.md) |

Qwen3 的训练入口是 [Trainer 构建](../trainer/build.py)。[vLLM 插件](../rollout/vllm_plugin.py)
只注册支持分布式 Trainer 协议的模型。DS4.1 直接调用 `register_replay(ModelRegistry)`，
支持同一调度流的多卡专家分片，尚未接入 Trainer 的分桶发布。

## 从组件出发

| 位置 | 放什么 | 示例 |
| --- | --- | --- |
| 根目录 | 两端共享的协议、计划和进程级数值策略 | [配置与指纹](contract.py)、[替换计划](execution_plan.py)、[Level 3](batch_invariant.py) |
| [models/](models/) | 模型身份、层路径、配方限制、绑定流程和结构校验 | [注册表](models/registry.py)、[结构检查](models/structure.py) |
| [modules/](modules/) | 装在 HP 模块上的替换或绑定，保留 YAML 的工厂路径 | [GQA](modules/grouped_query_attention.py)、[PIK](modules/row_parallel_linear.py)、[CSA2](modules/compressed_sparse_attention.py)、[mHC](modules/shifted_mhc.py) |
| [ops/](ops/) | 计算、数据布局及硬件接口，接收明确的张量和通信组 | [FlashAttention V4](ops/attention/flash_attention_v4.py)、[Paged SparseMLA](ops/attention/paged_sparse_mla.py)、[专家路由](ops/moe/routing.py) |
| [training/](training/) | 训练侧跨模型适配 | [GQA 与 CP](training/grouped_query_attention.py)、[空专家梯度](training/grouped_experts.py) |
| [vllm/](vllm/) | vLLM 生命周期、通信域、调度元数据、分页和权重加载 | [并行上下文](vllm/parallel_context.py)、[分页 GQA](vllm/attention/paged_attention.py)、[权重发布](vllm/weight_loader.py) |
| [patches/](patches/README.md) | 按上游源码树、硬件和算子维护的补丁 | [组合与版本](patches/__init__.py)、[只读检查](patches/__main__.py) |

## MoE 的复用边界

门控结果和共享专家由模型保留。两个模型都经 [ExpertLayout 和 run_experts](ops/moe/routing.py)
确定专家归属、整理路由张量，保持 TopK 顺序并返回来源行。每个后端负责自己的权重布局和加权合并。
独立调度的来源可能为零行，同步调度则用等长分块和设备掩码。这两种通信约定不能相互代替。

| 选择 | 模型绑定 | 数据流 |
| --- | --- | --- |
| [AllGather](vllm/moe/all_gather.py) | Qwen3-MoE 的 [HP 模块替换](vllm/moe/grouped_experts.py) | 根据 TP/SP/DP/PCP 去掉重复来源，交换激活和 ID，恢复未加权槽位，再用 HP 的 unpermute 合并 |
| [MC2](ops/moe/mc2.py) | [DS4.1 EP](models/deepseek_v41/moe.py) | Dispatch V2 → HP GMM 和激活 → Combine V2 |
| [CANN MegaMoE](ops/moe/cann_megamoe.py) | [DS4.1 EP](models/deepseek_v41/moe.py) | 对称缓冲和融合计算，使用已验证的 BF16 内核，发布后原址刷新 |

Qwen3 的图算子显式传入本层权重，DS4.1 绑定本地专家模块并捕获 [MoE 局部图](models/deepseek_v41/moe_graph.py)。
要为 Qwen3 切换后端，需先验证独立 DP 进度、SP/PCP 来源归属、空 rank、激活精度和跨版本发布。
保留现有 AllGather 选路，未承诺三个后端可在所有拓扑下互换。

## 接入第三个模型

1. 添加 `models/<family>/__init__.py` 和 `registration.py`。后者导出由 `ModelFamily` 组成的
   `FAMILIES` 元组。参照 [Qwen3](models/qwen3/registration.py) 或 [DS4.1](models/deepseek_v41/registration.py)。
   模型类型与 vLLM 架构名必须唯一，注册阶段只导入轻量描述，运行时类用完整路径指定。
2. 将模型专有的层定位、配置转换、权重约定和 worker 放在模型目录。先复用 HP 工厂。
   使用 GQA 的模型可声明 `gqa_factory`。只有实际需要时才声明专家路径和逻辑权重后缀。
3. 同一数学计算放在 `ops/`，HP 绑定放在 `modules/`。依赖调度、缓存或 vLLM 通信域的部分放在
   `vllm/`。新增硬件补丁时登记上游版本和适用组合。避免拷贝整套模型前向或后端选路。
4. 直接引擎适配先设置 `in_process_only=True`。开放分布式 Trainer 前还需接入模型校验、权重同步、
   采样和训练流程。以[接入大纲](../../docs/unified_execution_design.md)和
   [Qwen3 实现指南](../../docs/unified_execution_guide.md)核对每个边界。
5. 增加注册、替换、状态重载及不支持组合的测试。再用真实设备验证同一动作的分数、跨批次、
   图回放和不同并行布局。CPU 单测只覆盖软件契约。

## 开发与验证

在 Hyper-RL 仓库根目录运行以下命令。

```bash
python -m hyper_rl.unified_execution.patches
python -m pytest -q tests/ut/unified_execution tests/ut/rollout/test_unified_runtime.py
```

Qwen3 和 DS4.1 共用 [HP 5d16466e 的本地构建](../../.artifacts/manifest.json)。
按[离线安装说明](../../docs/installation.md)准备环境，训练和推理使用相同的 HP 版本。
Qwen3 Dense 的 RMSNorm 直接使用 HP 的 `RMSNorm`，GQA 通过
[模型转换工厂](models/qwen3/attention.py)保留已加载的 QKV 权重。
CP 通过 HP 的 `build_cp_grouped_query_attention` 显式指定 KV、Ulysses 和 Ring 规模。
项目中的 YAML 直接声明当前工厂，更新外部配方时应同步替换失效的目标路径。
