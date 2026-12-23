# DeepSeek-V4.1 BF16

[训推一致性设计](../../docs/deepseek_v41.md) · [架构导航](../../README.md) · [模型注册](registration.py) · [补丁组合](../../patches/README.md)

[模型注册表](../registry.py)区分直接引擎接入与分布式 Trainer 协议。
DS4.1 依赖 HP 的 `deepseek_v41.configuration_deepseek_v41.build_config` 和 `model_factory`。
使用[仓库固定版本](../../../../docs/installation.md)，在 Hyper-RL 根目录运行以下命令。

```bash
python -m pytest -q tests/ut/unified_execution/test_deepseek_v41.py
VLLM_ENABLE_V1_MULTIPROCESSING=0 python -m tests.st._deepseek_v41
```

第二条命令需要单张空闲 NPU、匹配的 TorchNPU 和 vLLM-Ascend。它使用临时合成权重、token ID 和合成奖励，覆盖真实采样、Actor 重算、带梯度前向、一次 GRPO 更新和完整权重重载。仅比较已采样动作的原始 FP32 logprob。启动和测试代码在[单卡用例](../../../../tests/st/_deepseek_v41.py)。

1. [共享工厂](builder.py)用 HP 文本配方的 `model.config` 和对应 Engram 元数据分别实例化 Actor 和 rollout。默认关闭三个 Mega 开关，所有单卡模式都关闭辅助损失和路由均衡更新，使用设备侧 Engram。Level 3 和 HP 算子选择都是进程级设置，使用独立进程运行本基线。
2. 原生路径的 [CSA2](../../modules/compressed_sparse_attention.py)固定每层原始 KV、压缩 KV 和 Indexer 的列容量，使用实际文档长度计算可见范围。[mHC](../../modules/shifted_mhc.py)补齐独立 token 行到完整 tile，计算后裁掉新增行。两个适配只绑定到各自的 HP 实例，保留原参数名、前向公式和反向路径。HP 更新时应复核 `_run_sparse_attention`、`_select_indices`、`advance` 的签名、张量布局和掩码。
3. [训练侧](training.py)使用完整的单文档，按前一行 logits 打分。[推理侧](rollout.py)通过独立的配置类注册架构，保留 vLLM 的调度和采样。完整前缀对照模式每次只允许一个请求，保存 token ID 并重新计算完整前缀。新请求从位置零开始，发布完整 HP state 后清空历史。该模式禁用前缀缓存和推测解码。
4. 双方必须共享相同的容量、配方及 Engram 元数据。临时 safetensors 使用 HP 的内部状态名，仅用于本地验证。容量固定的稠密 Attention 和逐步重算适用于短上下文。下方的增量推理使用分页 KV，尚未接入分布式权重分桶。

## 共享 BF16 融合组件

默认 `fusion_backend="native"` 保留 CPU 和 NPU 对照路径。在 Ascend 上可通过配方顶层字段
`fusion_backend="ascend_bf16"` 同时启用 HP MegaGate、MegaMHC 和 torch_npu 的 RMSNorm、
专家重排、分组矩阵乘与还原。路由专家与共享专家同时使用 HP 的 `swiglu="native"`，
在 NPU 上做 FP32 截断和 `F.silu(gate) * up`，在第二次投影前转回 BF16。
该路径与实测的 Hyper-Multicore BF16 MegaMoE Push 舍入一致。两端都从同一份配方构建，
原 HP 权重名称保持不变。由旧版 torch_npu SwiGLU 迁移时需同步重建 Actor 和 rollout worker，
重新捕获局部图并重新采样，避免混用旧策略的 logprob 和 KV 缓存。

```python
recipe["fusion_backend"] = "ascend_bf16"
actor = build_deepseek_v41(**recipe, device="npu")
rollout_config = replay_config(recipe)
```

- 安装与 HP、CANN 匹配的 `hyper_multicore` 并加载其运行环境。要求 `sqrtsoftplus` 路由。
  构造时检查每层 Gate 和两处 shifted mHC 的实现类型。融合 mHC 直接使用 HP 的 `advance`，
  不套用原生路径的补齐逻辑，末端单独的 `mhc_post` 仍由 HP 原生实现处理。
- 保持 `attention_backend="native"` 时可做带梯度打分。当前 MegaMHC 训练要求隐藏维度为 128 的倍数且
  不超过 5760，参与计算的 token 数至少为 `max(40, num_vector_cores)`。无梯度解码可用单 token。
  训练时部分 mHC 参数梯度可能有微小漂移。运行[单卡梯度检查](../../../../tests/st/_deepseek_v41_fused.py)可验证
  权重兼容、实际后端、评估和训练打分及梯度，命令为 `python -m tests.st._deepseek_v41_fused`。
- 该选项独立于 Attention 和 Indexer。启用下文分页前向时改用 `incremental_config(recipe)`，
  仍只支持无梯度打分。增量重载会核对 Actor 与 worker 的融合、Indexer 配置。
  同进程内不要混用两种融合配置，前向会检查 HP 全局后端是否发生变化。
- 单卡工厂使用 HP 本地专家模块，保持 `use_mega_moe=False`。EP Push 需要多卡通信组和分片权重。

## 910B 训练侧 SparseFlashMLA 的 Level 3 兼容补丁

HP 直接选择 `ops.deepseek_sparse_attention=cann` 时，连续 KV 走 BSND 或打包的 TND。
针对 HP V4.1 配套的 [ops-transformer 0b080751](https://gitcode.com/cann/ops-transformer/tree/0b08075141913daeaf1e856faf7480ed393c8949)，
在该仓库的干净源码副本中按下面的组合选择一个训练补丁，两份训练补丁不能叠加。

| 分页推理配方顶层 | 训练侧 ops-transformer 补丁 | 纯 SWA 计算方式 |
| --- | --- | --- |
| `swa_backend="explicit"`（默认） | [CSA 与单行 SWA](../../patches/ops-transformer/arch22/sparse_flash_mla/smla-level3.patch) | 训练单行，推理显式索引 |
| `swa_backend="aligned"`（910B4 实验） | [仅修 CSA](../../patches/ops-transformer/arch22/sparse_flash_mla/csa-only.patch) | 训练保留原生多行，推理按绝对位置分块 |

Arch22 的 CSA 内核直接写最终输出，不能合并跨核拆分的同一查询行。补丁让原始窗口和压缩分支
在同一核完成，保留 Level 3 及其余分核规则。适用条件包括头维度 512、左窗口 127、右窗口 0、
压缩比 1 或 2、有效 TopK 宽度 1 到 512。对于相同头维度和窗口的纯 SWA，第一份补丁还修改
Metadata 和主算子的 Tiling，让每个计算块处理一个查询位置的全部头。训练仍使用连续 KV 和隐式窗口。
分页 KV、Level 0 和 A5 路径保持原逻辑。已在 910B4 验证，单行 SWA 可能降低训练吞吐。

在 Hyper-RL 根目录设置 `OPS_TRANSFORMER_ROOT` 指向上述干净副本，加载配套 CANN 环境后执行。

```bash
set -e
patch_file="$PWD/hyper_rl/unified_execution/patches/ops-transformer/arch22/sparse_flash_mla/smla-level3.patch"
if [ "${SWA_BACKEND:-explicit}" = aligned ]; then
    patch_file="$PWD/hyper_rl/unified_execution/patches/ops-transformer/arch22/sparse_flash_mla/csa-only.patch"
fi
cd "$OPS_TRANSFORMER_ROOT"
git -c core.whitespace=cr-at-eol apply --check "$patch_file"
git -c core.whitespace=cr-at-eol apply "$patch_file"
bash build.sh --pkg --soc=ascend910b --ops=sparse_flash_mla,sparse_flash_mla_metadata,sparse_flash_mla_grad,sparse_flash_mla_grad_metadata -j16
bash build.sh --torch_extension
```

上面只构建 MLA 所需的设备算子。若训练还使用 CANN Indexer、KL 等组件，请使用 HP 训练配方的完整
算子清单。将设备包安装到独立目录，使用同源的标准 `cann_ops_transformer` wheel，在训练进程
初始化前加载该目录下的 `vendors/custom_transformer/bin/set_env.bash`。训练与 vLLM 使用独立进程，
避免两个同名 vendor 互相覆盖。AICPU 和 Tiling 库需要配套更新，单独更换 wheel 无效。
此补丁用于 HP 训练入口，不改变下方 Hyper-RL 单卡分页前向的反向支持范围。

## 可选的 A2/A3 BF16 融合前向

默认 `attention_backend="native"` 保留 HP 的原生前向和反向。要验证融合前向，在 Actor 和
vLLM 共用的配方顶层显式指定 `attention_backend="ascend_paged_bf16"`，通过
`build_deepseek_v41(**recipe, device="npu")` 和 `replay_config(recipe)` 传给两侧。
该模式只支持单卡、单文档、无梯度的前向。输入需满足 `head_dim=512`、一个 KV 头、
`sliding_window=128` 和 `index_topk=512`。使用 `torch.no_grad()` 或推理模式调用。
需要反向时继续使用默认配方。两侧都不会自动降级或修改确定性等级。

1. 在 NPU 初始化前准备与设备匹配的 vLLM-Ascend 自定义算子包和动态库路径。
   对于 Arch22 上会把同一行拆给多个核心且缺少合并路径的版本，在匹配的 vLLM-Ascend 源码副本上
   检查并应用[分核修复](../../patches/vllm-ascend/arch22/sparse_flash_mla/csa-metadata.patch)，重建其 AICPU 算子包。
   启动时以两个独立的 KV 分量检查 Level 3 单步解码。如果分支丢失，模型构建会失败。
2. [共享前向](../../ops/attention/paged_sparse_mla.py)只接管 HP 的 `_run_sparse_attention`。
   原始投影、RoPE、Compressor、Indexer、跨层共享和输出投影仍由 HP 执行。
   纯 SWA 默认传显式因果索引。C1/C2 使用原始页和压缩页，按 HP 逻辑顺序保留 TopK。
   整页连续 KV 可共享存储，尾页不足时补齐。每种比例只保留最近一组形状的调度元数据。
3. `replay_config(recipe)` 逐步重算前缀，用当次的 KV 构造顺序页表，供独立对照。
   `incremental_config(recipe)` 使用下述引擎分页路径。两种模式复用同一 Actor 和权重名称。

## 910B4 可选的多 Query SWA

在上面的训练构建示例中设置 `SWA_BACKEND=aligned` 选择仅修 CSA 的训练补丁。
该变量只供构建示例使用。推理侧需显式配置 `attention_backend="ascend_paged_bf16"` 和
`swa_backend="aligned"`，当前接入范围为 A2 上 16 或 64 个本地 Q 头。启动时会用固定输入对比
整段与长度为 1、17 的后缀，发现差异就报错。权重重载时检查双方的 SWA 模式。

在 vLLM-Ascend `c09d3e20b` 的独立副本应用下文的搬运顺序补丁和上面的 CSA 分核补丁，
再应用[分页 SWA 对齐补丁](../../patches/vllm-ascend/arch22/sparse_flash_mla/aligned-swa.patch)，重建 SparseFlashMLA
AI Core 内核与配套 JSON，配合修复分核的 AICPU 库加载。此构建会影响同进程中匹配的
Arch22 隐式 SWA 调用，应在独立推理环境使用。训练端继续使用 HP 连续 KV 和配套反向。

推理以每条请求的 KV 长度减去当前 Query 长度得到绝对起点。保留原有的分核任务编号，
按训练块边界移动块内行范围。若多出一个尾块，由该请求最后一个任务的执行核处理。
首块按训练块左边界读取 KV，逐行掩码保持最多 128 个可见位置。无需补 Query 或传显式索引。
额外的掩码列可能落在已回收页，页表须将其映射到有效零页。当前仅验证单卡 eager、
完整训练文档起点和 vLLM 分页布局，不能外推到任意训练切片、CP 或其他缓存管理器。

## 增量推理

复用 [vLLM 模型注册入口](rollout.py) 的 `register_replay(ModelRegistry)`。
将 `incremental_config(recipe)` 的返回值写入本地模型目录的 config.json，并保存对应 HP 权重。
在与上段相同的 Level 3 环境中，使用单进程 vLLM V1、`block_size=128`、
`max_model_len=recipe["capacity"]`、`tensor_parallel_size=1`、`enforce_eager=True` 和
`async_scheduling=False`。可开启 `enable_prefix_caching` 和 `enable_chunked_prefill`。
原生 V4.1 缓存分组要求 SWA 层数能被 KV 源层数整除，当前适配要求至少一个 C2 源层。
例如可用 4 层或 28 层配方。25 层、4 个源层的旧配方请继续使用完整前缀对照模式。

- [缓存适配](attention.py)复用 vLLM-Ascend 的 V4.1 缓存层、分配、
  元数据构建器和 scatter。每次按调度位置把新投影写到对应页，C1/C2 直接消费原始和压缩页。
  Index K 使用 BF16，保留原生分配器的独立 scale 区域。可见键数不超过 TopK 时直接生成升序索引，
  仍发布新键供后续解码使用。超出 TopK 时，默认路径只对需要筛选的后缀行调用 HP 原生 Indexer。
  共享 KV 源和重选层仍按 HP 的层编号读取。
- 对于按物理地址升序搬运成对 KV 的 Arch22 算子，另需在 vLLM-Ascend 源码根目录检查并应用
  [搬运顺序补丁](../../patches/vllm-ascend/arch22/sparse_flash_mla/ordered-kv.patch)，重建并加载匹配的 SparseFlashMLA AI Core
  内核和配套 JSON。该补丁与上面的 AICPU 分核补丁一起验证，基于 vLLM-Ascend `c09d3e20b`。
  SWA 和 CSA 均保留逻辑顺序。正向地址可成对搬运，倒序时按索引逐行搬运。推理直接使用引擎页表。
  增量模型初始化时用同一份 KV 的顺序和反序页检查 SWA，发现位差时拒绝启动。
  此检查覆盖已知 SWA 反例，不能代替新设备、新版本和压缩层的数值回归。
- [请求边界](incremental.py)按压缩完成位置提交槽位。C2 在请求私有环形页保留
  未配对投影和旋转系数。Engram 历史按长 KV 的物理块号管理，只补前序哈希所需的 token。
  每个调度步按 `query_start_loc` 将 Prefill 分块和 Decode 的有效行送入同一次 HP 前向。
  每层一次 SparseFlashMLA，使用各请求的页表、绝对位置和有效长度。同一调度步内按压缩比例复用
  Attention 元数据。Attention 和外层调度保持 eager，暂未支持完整 ACL Graph 或推测解码。
- 两次采样之间先等待请求结束，再用 `reload_incremental_weights(engine, actor)` 更新权重。
  它会先让引擎清除旧前缀，失败就拒绝发布。新权重加载后清空本地 token 历史。
  本接口面向进程内完整状态加载。外部启动时每个 rank 同步发布同一版本，不支持并发更新。

## EP=1 的可选 MoE 局部 ACL 图

使用单卡 BF16 增量推理、`fusion_backend="ascend_bf16"` 和上述分页 Attention。生成
vLLM config.json 时，将捕获规格传给 `incremental_config`，保持引擎 `enforce_eager=True`。
例如调度预算 `max_num_batched_tokens=129` 时可使用下列配置。

```python
recipe.update(attention_backend="ascend_paged_bf16", fusion_backend="ascend_bf16", swa_backend="aligned")
config = incremental_config(recipe, moe_graph_sizes=(1, 2, 4, 8, 32, 129), moe_graph_pad=True)
```

- 两个图参数只用于推理，未指定时不开启。规格按当前调度步的有效 token 总行数选择，
  需为互不重复的正整数且不能超过调度预算。上例使用配套的 aligned 内核，默认显式 SWA 也保留。
- [局部图](moe_graph.py)在首次加载完整权重后为每层、每个规格预热并捕获一次。
  复用 vLLM-Ascend 的 `ACLGraphWrapper` 和独立的 PIECEWISE 上下文，包含 HP MegaGate、
  分组专家、共享专家和合并。图内使用原有设备端分组计数，路由随实际激活变化。
  外层调度、Attention 和 mHC 仍走 eager，未启用引擎自动拆图或 FULL_DECODE_ONLY。
- 默认只回放精确匹配的规格。`moe_graph_pad=True` 时仅在 MoE 内部左对齐真实行，尾部清零到
  最近的较大规格，复制真实输出后再复用缓冲。补齐行不进入 Attention、KV Cache 或采样。
  超出最大规格、未命中且禁止补齐、额外路由元数据等情况执行原 HP eager 前向。
  捕获失败会报错。通过 `engine.apply_model(lambda worker: worker.moe_graph_stats())` 查看
  各层的 `captures`、`replays`、`padded`、`padding_rows` 和 `eager`，缺省项为零。
  统计包含引擎预热，测量实际调度时请取前后差值。
- 使用上面的权重重载入口原地更新。捕获的参数或缓冲地址变化会拒绝继续回放，此时需重建 worker。
  图数量随层数与规格数的乘积增长。按实际请求形状和可用显存选择规格。
  可在已加载配套推理算子的环境中运行[单卡回归](../../../../tests/st/_deepseek_v41_moe_graph.py)
  `python -m tests.st._deepseek_v41_moe_graph`，使用上例的 aligned 模式。

## 910B 单机多卡 MoE 推理

`incremental_config` 的 `moe_backend` 默认为 `"local"`，保留单卡模式。多卡时显式选
`"mc2"` 或 `"cann_megamoe"`。本选项只影响推理。继续使用前文的分页 Attention 和
`ascend_bf16`，Top-6，SwiGLU 上限 10，HP native FP32 激活，FC2 后按 FP32 权重合并。
配方、权重和 Engram 元数据在所有 rank 上保持一致。

```python
config = incremental_config(recipe, moe_backend="mc2", moe_graph_sizes=(1, 2, 4, 8, 32, 129), moe_graph_pad=True)
```

- vLLM 使用 `enable_expert_parallel=True`、`tensor_parallel_size=2/4/8`、DP、PP 和 CP 均为 1。
  使用 `external_launcher`、`VLLM_ENABLE_V1_MULTIPROCESSING=0` 和 `enforce_eager=True`。
  各进程的请求、采样种子、调度和权重更新顺序必须相同，关闭 EPLB 和推测解码。
  TP 在这里提供同步调度和通信组，稠密层及 KV 各卡复制，未切分注意力头。
- [分片入口](moe.py)用 HP 的 meta 构造和缓冲恢复接口，按全局专家编号
  连续均分权重。发布完整 HP 快照时，每个 rank 只加载归属自己的路由专家。
  调度行按行号对 EP 取余分给各卡，沿用 HP 的门控、共享专家和末尾加法。
  设备侧掩码排除补齐行，空闲 rank 同样参加通信。各卡仅 AllGather 已合并的隐藏向量并恢复行序。
  图规格仍按整个调度步的行数计，没有可用图时使用同一 EP 后端 eager 执行。
  采用外部启动器时，所有进程都应调用 `register_replay(ModelRegistry)`。
  按 `LOCAL_RANK` 选择设备，确保各进程传入相同的请求、路由配置和权重快照。
- [MC2](../../ops/moe/mc2.py) 复用 vLLM-Ascend 的 MC2 通信组、torch-npu
  FullMesh Dispatch/Combine V2 和 HP 的 `compute_experts`。每次通信每卡至多 256 行，
  按各卡统一的 `HCCL_BUFFSIZE` 进一步限制分块大小，当前实测配置为 384 MiB。
- [CANN MegaMoE](../../ops/moe/cann_megamoe.py) 使用同一通信组上的对称缓冲。每卡至多 128 个专家。完整宽度直接使用输入主序存储。
  裁剪宽度 1280/576 在两个投影分别补零至 1536/768，发布后原地刷新派生缓冲。
  必须使用 ops-transformer `0b080751`、[A2 BF16 补丁](../../patches/ops-transformer/arch22/mega_moe/disable-shufflek-bf16.patch)
  和匹配的 Python 扩展。使用已验收的单算子包，启动时核对两份 BF16 ND 内核及 Host 库 SHA256，
  首次调用核对实际加载路径。`ASCEND_CUSTOM_OPP_PATH` 中把 vLLM-Ascend 的 vendor 放在
  MegaMoE 单算子 vendor 前面，避免 SWA 使用不匹配的 tiling。重新构建时先做跨批、跨 EP
  逐位验证，再更新白名单。
- 完成最后一次采样后，在销毁分布式组之前，各 rank 调用
  `engine.apply_model(lambda worker: worker.close_moe())` 释放对称缓冲。训练进程可独立运行。
  同一进程的测试应先初始化 vLLM 再创建对照 Actor，避免重复初始化分页 Attention 的设备状态。
  这里仍使用完整 HP 快照，未接入分布式 Trainer 的分桶发布。

在配好上述算子环境和空闲设备后运行[图回归](../../../../tests/st/_deepseek_v41_moe_graph.py)。
更换后端时使用独立进程。

```bash
export VLLM_ENABLE_V1_MULTIPROCESSING=0 HCCL_BUFFSIZE=384
DS41_TEST_MOE_BACKEND=mc2 torchrun --standalone --nproc_per_node=4 -m tests.st._deepseek_v41_moe_graph
```

## 可选的 910B BF16 Lightning Indexer

默认 `indexer_backend="native"` 保持 HP 的原生选择逻辑。要使用分页版，在构建 Actor 和生成
vLLM 配置之前，设置同一份配方的两个顶层字段。

```python
recipe["attention_backend"] = "ascend_paged_bf16"
recipe["indexer_backend"] = "cann"
actor = build_deepseek_v41(**recipe, device="npu")
rollout_config = incremental_config(recipe)
```

- 支持已测的 8 或 32 个 128 维索引头，TopK 固定为 512。HP 的 `dsa_indexer` 是进程级设置，
  请在独立进程中切换实验。前向会检查后端是否被改写，权重发布时也会检查两端配置。
- 在上述两个 SparseFlashMLA 补丁之外，需安装 HP 对应的 `cann_ops_transformer`，并在 CANN 9.2.1
  的 `opp/built-in/op_impl/ai_core/tbe` 源码副本下应用[Arch22 TopK 补丁](../../patches/cann-opp/arch22/lightning_indexer_v2/indexer-topk.patch)，
  重新构建并加载 LightningIndexerV2 的 BF16 内核与配套 JSON。启动检查用连续和分页布局验证 C1/C2，
  发现同分结果不符合规则时拒绝启动。无需启用 vLLM 的全局 BI 开关。
- Actor 使用 HP 的 CANN 连续布局。[增量路径](../../ops/attention/paged_indexer.py)复用 HP 的同一 CANN 算子入口，
  直接传入 vLLM 的 Index K 页和页表，按比例复用各请求的有效长度和 C2 余量。
  比较规则为得分降序，精确同分时较大的请求内逻辑键索引优先。C2 使用压缩后的逻辑编号。
  选定集合后按 HP 的约定将有效索引升序排列并在右侧补 `-1`，供共享 Attention 归约。
  此规则不改变得分，不承诺 CANN 与 HP 原生打分跨后端逐位一致。
