# DeepSeek-V4.1 BF16

[训推一致性设计](../../docs/deepseek_v41.md) · [A2 开发计划](../../docs/deepseek_v41_roadmap.md) · [架构导航](../../README.md) · [模型注册](registration.py) · [补丁组合](../../patches/README.md)

## A2 训练角色与分页推理的接入

在现有 Hyper-RL 配置中设置 `model.training_backend: deepseek_v41_ascend_bf16`，让 Actor 和 Reference
通过 [Trainer 配置解析](../../../config/resolve.py)选择 [HP 训练工厂](training.py)。
未设置时沿用上游的模型构建方式。该字段只控制训练角色。通用 Trainer 的原生 vLLM 服务和权重转换流程
仍与这里的分页 HP worker 不同，不能仅凭开启此字段宣称整个任务已经训推一致。

双卡训练与双卡推理的完整配置见[正式 SyncTrainer 接入](#在正式-synctrainer-中按桶发布)。
下面的片段只介绍训练端。保留已有配置中的模型路径、数据、优化器等其他字段。

```yaml
model:
  training_backend: deepseek_v41_ascend_bf16
  attn_implementation: eager
train:
  world_size: 1
  plan_overrides: []
  micro_batch_size: 1
  token_log_probs_mode: dense
  old_log_prob_source: actor
  mixed_precision:
    enabled: true
  activation_checkpoint: "off"
  accelerator:
    ep_size: 1
    vp_size: 1
    tp_size: 1
    cp_size: 1
    pp_size: 1
  fsdp_config:
    dp_shard_size: 1
    edp_shard_size: 1
    vdp_shard_size: 1
    comm_fusion: false
    mix_precision:
      param_dtype: bfloat16
      reduce_dtype: float32
```

模型目录需包含 HP 可直接加载的文本配置和对应权重，Engram 元数据路径须在训练进程中有效。
基础 HP 模型按 device 构建骨架，统一执行示例在物化前换为共享 CPU 查表。关闭量化、视觉、DSpark 和候选池。单 KV 头、头维度 512、窗口 128、Indexer TopK 512，
Gate 使用 `sqrtsoftplus`。训练端由 HP 工厂选择 MegaGate 和 MegaMHC，直接使用实际训练网格的 EP 规模。
EP=1 使用本地 GMM，EP>1 使用 Hyper-Multicore MegaMoE Push。
关闭 Indexer 辅助损失、路由辅助损失与动态偏置更新。
混合精度通过 HP 的 `custom_params` 让两处 shifted mHC 的系数和门控偏置保留 FP32。
仅把前向参数统一设成 BF16 可能改变选中的专家，即使加载的权重逐项相同。

两端分别初始化 TorchNPU Level 3，保持 `VLLM_BATCH_INVARIANT` 关闭。
训练进程使用 `train-aligned` 的 ops-transformer 和对应 Python 扩展，HP 的连续 KV 算子保存 LSE 并执行配套反向。
推理进程加载 `paged-aligned` 的 vLLM-Ascend 算子。两套 vendor 同名，需在独立进程准备各自的动态库和 OPP 环境，
不能指望在同一进程中切换搜索路径就能换掉已经加载的库。

### 在正式 SyncTrainer 中按桶发布

同步配方均使用 TP1，训练侧每步处理两个独立提示组。双卡和四卡配方的训练和推理均为 DP2、EP2。
八卡配方把每个训练样本分给四个 CP rank，推理继续使用独立队列。训练用 HSDP 分片、HP 连续 KV 和 MegaMoE Push，
推理用 vLLM 服务、分页 KV 和完整 Decode 图。分配设备和发布参数的方式取决于部署配置。

| 配方 | 训练与推理的物理设备 | 发布方式 |
| --- | --- | --- |
| [双卡共卡](../../../../examples/gsm8k/configs/deepseek_v41_unified_2npu.yaml) | 同一对 NPU 交替执行。vLLM 继承训练设备，不设置 `rollout.vllm.visible_devices` | 训练端按桶还原完整参数，同卡的推理 worker 通过 IPC 读取 |
| [四卡分卡](../../../../examples/gsm8k/configs/deepseek_v41_unified_4npu.yaml) | 训练使用 0、1 卡，vLLM 单独使用 2、3 卡 | 训练端按桶还原完整参数，通过 HCCL 传到推理组 |
| [八卡共卡](../../../../examples/gsm8k/configs/deepseek_v41_unified_8npu.yaml) | 训练 DP2、CP4、EP8、VP8，推理 DP8、EP8 | 训练端按桶还原可变参数，通过同卡 IPC 发布，跳过冻结的 Engram 表 |

共卡时两端仍分别在独立进程中加载各自的 SparseFlashMLA。配置前请准备以下内容。

1. `model.weights_path` 是 HP 文本 checkpoint，`model.tokenizer_path` 指向对应 tokenizer。
   同一份初始权重在 `rollout.vllm.model_path` 以 HP 增量模型目录加载，配置使用
   [incremental_config](rollout.py) 生成。可以用只读链接共享 safetensors 及其索引，保留 HP 原名。
   两端使用同一份 Engram 资产与模型结构，`capacity` 等于 `max_model_len`。无需转换成原生 vLLM 权重。
2. `consistency.attention_backend=sparse_flash_mla` 与 `model.indexer_backend=cann` 选择这套 BF16 方案。
   `consistency.moe_backend` 与增量目录的 `moe_backend` 必须相同。多卡示例默认 `mc2`，切换 `cann_megamoe` 要同时修改这两处并安装配套算子。
   `model.training_backend=deepseek_v41_ascend_bf16` 让 HP 在工厂中选择融合组件，`train.plan_overrides=[]`。
   `rollout.vllm.batch_invariant=false` 关闭另一套 vLLM 全局替换，两端保持 TorchNPU Level 3。
   服务启动时逐个核对 worker 的数值策略。
3. 训练进程先加载连续 KV 的 vendor 环境。若两种 SparseFlashMLA 的 vendor 同名，
   将 `HYPER_RL_V41_TRAIN_VENDOR`、`HYPER_RL_V41_ROLLOUT_VENDOR` 分别指向两端的 vendor 根目录，
   即含 `op_api/lib` 的目录。启动服务时仅在新进程中替换相应的 OPP 和动态库搜索路径。
   若设置了 `TORCH_EXTENSIONS_DIR`，服务使用追加 `-rollout` 的独立编译目录。
4. 配方读取 GSM8K 的 `prompt` 和 `reward_model` 字段。文本式数据集可按实际列名调整。
   以下命令在仓库根目录执行，需提前安装 Hyper-RL 的 vLLM 插件，并为 HP MegaMoE 配置 SHMEM 接口。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1 HCCL_BUFFSIZE=384
torchrun --standalone --nproc-per-node=2 scripts/train_rl.py \
  examples/gsm8k/configs/deepseek_v41_unified_2npu.yaml
```

八卡共卡时使用以下命令，推理目录选择 `moe_backend="mc2"`。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HCCL_BUFFSIZE=384
torchrun --standalone --nproc-per-node=8 scripts/train_rl.py \
  examples/gsm8k/configs/deepseek_v41_unified_8npu.yaml
```

三类模型都可使用[统一验收命令](../../README.md#4-先验收再启动常规训练)。`--audit-actions` 在实际损失分片上比较三个分数，全局只交换计数。
若需独立收集 CP 上的逐微批证据，可将上面的 `scripts/train_rl.py` 换为 `-m tests.st._deepseek_v41_sync`。
[审计入口](../../../../tests/st/_deepseek_v41_sync.py)在调用正式 GRPO 损失前按动作掩码比较
采样、旧策略重算和带梯度前向的 FP32 位模式。CP 开启时仅为审计收集各 rank 脱离计算图的标量分数，
裁掉对齐尾部，每个 CP 组记录一次。训练损失继续使用本地带梯度切片。审计要求单轮策略更新和单个响应小批次，
额外同步不用于计时。

**共享 CPU 表。** 两卡、四卡和八卡示例使用 `model.engram_storage: shared_host`，要求同机环境共享 `/dev/shm`，
有足够的共享内存空间和 CANN 主机内存注册额度。每层需预留物理行数 × 行宽 × 2 字节，另计进程通信的开销。
目前只接入未量化的 BF16 表。沿用 HP checkpoint 的 `engram_storage_backend=device` 配置构建 meta 骨架。
[外部表](shared_engram.py)在模型物化前接管冻结权重，训练使用 HP 的 VP 分发和 CPU 行索引，
推理使用 vLLM-Ascend 原生 BF16 查表 kernel。无需给 vLLM 原生架构传入 `--engram-config`。
设置 `model.engram_storage: device` 可运行原来的设备表对照。系统不会在共享表失败后自动切换。

**Engram 发布范围。** [RL 配方](engram.py)在 HP 规划并行布局前冻结每层的 `engram.embed.weight`。
初次加载使用完整 checkpoint。两个目录可以链接同一份 safetensors。独立副本会在启动时按行分块对比表内容。
之后在组桶前排除冻结表，`engram.wkv.weight`、`engram.q_weight`、`engram.k_weight` 和普通词嵌入继续训练并逐轮发布。
worker 拒绝在线覆盖冻结表，也拒绝缺少任何可变参数的版本。

**共卡切换。** 首轮采样前，`train.offload_during_rollout=true` 把训练分片和优化器状态移到 CPU。
每轮采样结束，vLLM 释放权重和 KV 池的设备内存。双卡配方的 `sleep_level=1` 保留权重池的 CPU 备份。
八卡配方使用 `sleep_level=2`，权重池由本轮的可变参数发布恢复。vLLM-Ascend 仍会备份模型的注册缓冲区。
共享表模式下，worker 在预热时注册主机页，分块指针数组留在权重池外。
续训检查点持久化表和哈希布局的摘要，恢复需要同一份基座数据。HF 导出包含完整表。
Trainer 确认服务已休眠，再恢复训练状态，重算旧策略分数并更新 Actor。
这里的阶段切换与训练计算期间的 `fsdp_config.enable_offload` 相互独立，后者保持关闭。

Level 2 要求休眠后、再次生成前完成全部可变权重的发布。当前 Hyper-RL 不允许配合中途保存检查点，
也不允许同时启用奖励模型和评估。使用这些流程时保留 Level 1。这里的休眠级别与 TorchNPU
数值确定性 Level 3 相互独立。当前验收范围是 MC2 和 `FULL_DECODE_ONLY`。

**发布顺序。** 共卡时先只唤醒权重，KV 仍休眠。Trainer 暂停请求并清除旧前缀，按完整参数分桶 `full_gather`。
每个 worker 根据 EP 归属截取本地专家，把各桶原地复制到图已绑定的参数上。FP32 主权重按推理目标类型写入，
FP32 系数仍保留原精度。每桶只保留已收名称，收齐后刷新派生布局和历史缓冲。缺少、重复或尺寸不符的参数会阻止提交。
共卡时等待接收确认后释放传输缓冲、卸载训练状态，再唤醒 KV 池并重置前缀缓存。
Trainer 核对各 worker 的已提交版本后恢复采样。原地发布没有旧版本的第二份副本，失败时不能继续使用部分更新的模型。

### 单卡双进程验证

[设备用例](../../../../tests/st/_deepseek_v41_training.py)使用合成权重、token ID 和组内合成奖励。
在同一张空闲 910B4、相同的可见卡映射下，从仓库根目录分别执行以下命令。两端的
`DS41_WORK` 必须指向本轮专用的、双方都可读写的空目录。用例会在其中写入模型和采样结果。

```bash
# 训练进程，已加载 HP 训练算子环境
python -m tests.st._deepseek_v41_training actor "$DS41_WORK"
```

```bash
# 推理进程，已加载 vLLM-Ascend 分页算子环境
VLLM_ENABLE_V1_MULTIPROCESSING=0 python -m tests.st._deepseek_v41_training rollout "$DS41_WORK"
```

两个命令需要并发运行。推理端生成真实动作和原始 logprob。训练端用 `build_runtime_config`、
`build_role_model`、`TargetPreparer`、`Actor.update` 和正式优化器完成一次 GRPO 更新。
按初始 worker 的 dtype 导出完整状态，在请求间清空旧前缀、原地重载并再次采样。
每轮都按有效动作掩码比较 R、O、T 的 FP32 位模式。用例中的文件交换仅连接这两个隔离进程，
正式分桶发布和任务调度由上面的 SyncTrainer 用例覆盖。

### TP1 多卡训练验证

推理端可以沿用上面的独立单卡命令，也可以启用双卡 DP×EP。训练端可改用以下命令，每个拓扑单独启动并使用新的空目录。
训练进程需要 HCCL 通信环境，MegaMoE 还需要配置 Hyper-Multicore 的 SHMEM 通信接口。

```bash
# 两个数据并行 rank，每个 rank 处理同一提示词的两条回答
torchrun --standalone --nproc-per-node=2 -m tests.st._deepseek_v41_training actor "$DS41_WORK"
# 切分专家，在现有设备上激活 HP MegaMoE Push
torchrun --standalone --nproc-per-node=2 -m tests.st._deepseek_v41_training actor "$DS41_WORK" --ep 2
# 两个 CP rank 协同计算每条样本
torchrun --standalone --nproc-per-node=2 -m tests.st._deepseek_v41_training actor "$DS41_WORK" --cp 2
```

训练进程数等于 DP × CP。用例固定两个提示词组，支持 DP1 或 DP2。训练阶段沿用 HP 和
Hyper-RL 的 CP 局部损失，只为对照收集已分离计算图的动作分数。权重使用
Hyper-RL 的 `full_gather` 分桶收集，由训练 rank 0 写出供独立推理进程读取的快照。
样本按 DP 分组，CP 不重复计数。

双卡推理时，把推理端命令换成下面的命令。推理组和训练组各用两张独立设备，
分别初始化自己的通信组。推理端每个 rank 处理一个提示词组，生成结束后才收集实际动作交给 Actor。
两卡训练用上面的 `--ep 2` 配置即可复现 MC2 和 HP MegaMoE Push 的跨后端验证。

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 HCCL_BUFFSIZE=384 torchrun --standalone --nproc-per-node=2 \
  -m tests.st._deepseek_v41_training rollout "$DS41_WORK" --rollout-moe mc2
```

`train.accelerator.vp_size` 控制 Engram 表的行分片，默认为 1。EP 和 VP 各自都须整除训练进程数。
HP 在建模时检查 Engram 物理表行数能否均分，保留原始词表投影和输出头。
VP 只决定训练的查表分工。推理 EP 只切分路由专家。共享模式下每个 worker 映射整表，
从同一份 CPU 数据读取本地请求。VP1 时每个训练 rank 的视图也覆盖整表，查表数据不受稠密 FSDP 分片影响。
例如在 8 卡训练中，`cp_size=4, ep_size=8, vp_size=8` 将两个提示词组各交给四个 CP rank，
八张卡共享同一组专家和 Engram 表。每个 CP 切点按 SWA 的 Query 块宽度和 C2 压缩对共同对齐。
预留右侧补齐空间，例如 16 个 Query 头、CP4 时全局序列长度按 64 的倍数向上取整。

```bash
torchrun --standalone --nproc-per-node=8 -m tests.st._deepseek_v41_training actor "$DS41_WORK" \
  --cp 4 --ep 8 --vp 8 --dp-shard-size 8
```

上例中 `--dp-shard-size` 只改变 `train.fsdp_config.dp_shard_size`。
取 2 时，稠密参数分为 2 片并保留 4 份副本。取 8 时，8 张卡合存 1 份。两种配置的逻辑 DP 都是 2。
通用配置和旧配方迁移见[计算并行与参数分片](../../../../docs/architecture.zh.md#计算并行与参数分片)。

## 单卡完整前缀对照

[模型注册表](../registry.py)通过 `uses_hp_checkpoint` 标明使用 HP 权重格式的 worker。
DS4.1 依赖 HP 的 `deepseek_v41.configuration_deepseek_v41.build_config` 和 `model_factory`。
使用[仓库固定版本](../../../../docs/installation.md)，在 Hyper-RL 根目录运行以下命令。

```bash
python -m pytest -q tests/ut/unified_execution/test_deepseek_v41.py
VLLM_ENABLE_V1_MULTIPROCESSING=0 python -m tests.st._deepseek_v41
```

第二条命令需要单张空闲 NPU、匹配的 TorchNPU 和 vLLM-Ascend。它使用临时合成权重、token ID 和合成奖励，覆盖真实采样、Actor 重算、带梯度前向、一次 GRPO 更新和可变权重重载。仅比较已采样动作的原始 FP32 logprob。启动和测试代码在[单卡用例](../../../../tests/st/_deepseek_v41.py)。

1. [共享工厂](builder.py)用 HP 文本配方的 `model.config` 和对应 Engram 元数据分别实例化 Actor 和 rollout。默认关闭三个 Mega 开关，所有单卡模式都关闭辅助损失和路由均衡更新，使用设备侧 Engram。Level 3 和 HP 算子选择都是进程级设置，使用独立进程运行本基线。
2. 原生路径的 [CSA2](../../modules/compressed_sparse_attention.py)固定每层原始 KV、压缩 KV 和 Indexer 的列容量，使用实际文档长度计算可见范围。[mHC](../../modules/shifted_mhc.py)补齐独立 token 行到完整 tile，计算后裁掉新增行。两个适配只绑定到各自的 HP 实例，保留原参数名、前向公式和反向路径。HP 更新时应复核 `_run_sparse_attention`、`_select_indices`、`advance` 的签名、张量布局和掩码。
3. [训练侧](training.py)使用完整的单文档，按前一行 logits 打分。[推理侧](rollout.py)通过独立的配置类注册架构，保留 vLLM 的调度和采样。完整前缀对照模式每次只允许一个请求，保存 token ID 并重新计算完整前缀。新请求从位置零开始，收齐全部可变参数后清空历史。该模式禁用前缀缓存和推测解码。
4. 双方必须共享相同的容量、配方及 Engram 元数据。临时 safetensors 使用 HP 的内部状态名，仅用于本地验证。容量固定的稠密 Attention 和逐步重算适用于短上下文。增量推理使用分页 KV，服务接入方式见上文。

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
额外的掩码列可能落在已回收页，页表须将其映射到有效零页。当前推理验证覆盖 TP1 的 vLLM 分页布局，
不能外推到任意训练切片或其他缓存管理器。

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
  Index K 使用 BF16，保留原生分配器的独立 scale 区域。eager 下可见键数不超过 TopK 时直接生成升序索引，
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
  Attention 元数据。混合调度和 Prefill 保持 eager，单卡和 DP=EP 的纯 Decode 可启用下文的整图模式。推测解码未接入。
- 两次采样之间先等待请求结束，再用 `reload_incremental_weights(engine, actor)` 更新权重。
  它会先让引擎清除旧前缀，失败就拒绝发布。新权重加载后清空本地 token 历史。
  本接口面向进程内完整状态加载。外部启动时每个 rank 同步发布同一版本，不支持并发更新。

## 完整 Decode 图

在 Ascend 910B4 上，使用 vLLM 0.30 的 `FULL_DECODE_ONLY` 捕获 HP 解码主干，覆盖
Embedding、Engram、mHC、分页 Attention 和整个 MoE。vLLM 继续负责调度、构造元数据、选择输出位置和采样。
只要调度步包含不能进入 Decode 图的 Prefill，模型前向就走 eager。

安装 [Hyper-Multicore 调度补丁](../../patches/README.md#910b-短行-megamhc)后，
推理实例在捕获前为 1～128 行的图规格创建独立 MegaMHC 计划，沿用 HP 的 32 行投影分块。
只在 vLLM 选择完整 Decode 图时启用。行数取本卡补齐后的图规格，包含占位行。
例如 3 条请求命中 4 行图，会选用 4 行计划。相同 4 行的 eager Prefill 仍使用默认计划。
超出范围、其他分块、训练、打分及 MoE 局部图也保留默认计划。无需新增 YAML 开关。
详见[调度原理](../../docs/deepseek_v41.md#为什么要为-decode-单独安排-megamhc-任务)。

使用完整图时，训练配方显式选择下列后端。默认的 `native` 仍可配合 eager 及 MoE 局部图。

```yaml
model:
  training_backend: deepseek_v41_ascend_bf16
  indexer_backend: cann
```

两端都要安装下文的 BF16 Lightning Indexer、同分选键补丁和各自的 SparseFlashMLA。
连续训练由 HP 调用 CANN，分页推理通过同一个算子入口直接读取 Index K 页。
训练与推理使用各自的算子环境，加载时分别验证同分规则，发布时要求两端 Indexer 配置一致。
以下以两个独立 DP 队列共享一组专家为例。多卡需要下文的通信环境。使用完整图时不设置 `moe_graph_sizes`。

```python
recipe.update(attention_backend="ascend_paged_bf16", fusion_backend="ascend_bf16",
              indexer_backend="cann", swa_backend="aligned")
config = incremental_config(recipe, moe_backend="mc2")
engine_options = dict(
    tensor_parallel_size=1, data_parallel_size=2, enable_expert_parallel=True, enforce_eager=False,
    distributed_executor_backend="external_launcher", max_num_batched_tokens=257,
    block_size=128, enable_prefix_caching=True, enable_chunked_prefill=True,
    async_scheduling=False, max_model_len=recipe["capacity"], max_num_seqs=4,
    compilation_config=dict(mode=0, cudagraph_mode="FULL_DECODE_ONLY",
                            cudagraph_capture_sizes=[1, 2, 4], cudagraph_num_of_warmups=1),
)
```

`mode=0` 关闭编译器拆图，vLLM 仍然用 ACL Graph 捕获完整 Decode 前向。先预热以分配历史缓冲，
换权重时必须清空旧前缀并原地清除 Engram 历史。保持 TP1，使用独立 DP 队列时 DP=EP，
可选 `mc2` 或 `cann_megamoe`。单卡使用 `moe_backend="local"`、`data_parallel_size=1`、
`enable_expert_parallel=False`，省略外部启动器。

vLLM-Ascend 同步执行模式并选择公共图规格。每个 worker 在图内根据 SWA 槽位和序列长度刷新专家有效行掩码，
无需从设备读回请求数。空队列的图仍接收远端专家任务，占位行不会写入真实的请求历史。
[分布式回归](../../../../tests/st/_deepseek_v41_moe_graph.py)检查真实回放、空队列恢复、长请求、
前缀复用及发布后的重算。在仓库根目录以外部启动器执行下列命令。

```bash
export VLLM_ENABLE_V1_MULTIPROCESSING=0 HCCL_BUFFSIZE=384
DS41_TEST_DP=1 DS41_TEST_FULL_DECODE=1 DS41_TEST_MOE_BACKEND=mc2 \
  torchrun --standalone --nproc_per_node=2 -m tests.st._deepseek_v41_moe_graph
```

[单卡用例](../../../../tests/st/_deepseek_v41_decode.py)逐项检查实际采样动作的分数，并要求捕获以后确实发生回放。
分别验证 C1、C2 独立来源和 C2 跨层复用。

```bash
export VLLM_ENABLE_V1_MULTIPROCESSING=0
python -m tests.st._deepseek_v41_decode
python -m tests.st._deepseek_v41_decode --reuse
```

要检查训练更新，保留上面的 Actor 启动命令，推理进程使用下列命令。两边使用同一个空目录和独立的算子环境。
`--reuse` 选择 C2 来源层与消费层，去掉该选项则使用 C1 和 C2 两个来源层。

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 python -m tests.st._deepseek_v41_training rollout "$DS41_WORK" --full-decode --reuse
```

双卡推理时，每个队列各自接收一组提示词。训练进程采用上文的双卡 EP 配方。
在推理端运行以下命令，使用 CANN MegaMoE 时改为 `--rollout-moe cann_megamoe` 并配好对应算子环境。

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 HCCL_BUFFSIZE=384 torchrun --standalone --nproc_per_node=2 \
  -m tests.st._deepseek_v41_training rollout "$DS41_WORK" --rollout-moe mc2 --full-decode
```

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

每个 DP rank 由 vLLM 独立调度，拥有本地 KV 页、Engram 历史和前缀缓存。启用 EP 后，
[HP 工厂](moe.py)在 meta 设备上按全局专家号连续均分路由专家。其余权重保持复制。
各进程使用相同的模型配方、权重版本、图规格及通信配置，输入请求可以不同。
保持分页 Attention、`ascend_bf16`、Top-6、SwiGLU 上限 10 和 FC2 后 FP32 加权。

| 推理布局 | vLLM 配置 | HP checkpoint 中的 `moe_backend` |
| --- | --- | --- |
| 独立副本 | TP1，DP≥1，关闭 EP | `local`，每卡保留所有专家 |
| 独立队列共享专家 | TP1，DP 取 2、4、8，开启 EP | `mc2` 或 `cann_megamoe`，EP 等于 DP |
| 共享队列对照 | DP1，TP 取 2、4、8，开启 EP | 两种 EP 后端均可。各卡传入相同请求，按行交错分发，合并后 AllGather 恢复行序 |

多卡布局均保持 PP、PCP、DCP 为 1，关闭 EPLB 和推测解码。上表只有独立队列共享专家支持多卡完整 Decode 图。
共享队列使用 TP 组同步，
没有切分 Attention 头。独立队列直接复用 vLLM 的 DP、EP 和 Ascend MC2 组，三组的 rank 顺序必须一致。
采用 vLLM-Ascend 已同步的最大行数选择 MoE 图规格，当前路径不支持跳过该同步的 KV 消费端配置。
独立队列无需对输出额外执行 AllGather。掩码排除补齐行，空队列仍参与每层专家通信。

用 `incremental_config` 生成模型目录的 `config.json`，配套权重使用 HP 的完整 state dict。
以下是两卡 MoE 局部图的例子，在各进程按 `LOCAL_RANK` 选择设备、调用 `register_replay(ModelRegistry)` 后设置如下参数。

```python
config = incremental_config(recipe, moe_backend="mc2", moe_graph_sizes=(1, 2, 4, 8, 32, 128), moe_graph_pad=True)
engine_options = dict(
    tensor_parallel_size=1, data_parallel_size=2, enable_expert_parallel=True,
    distributed_executor_backend="external_launcher", enforce_eager=True, async_scheduling=False,
    enable_prefix_caching=True, enable_chunked_prefill=True, block_size=128, max_num_batched_tokens=257,
)
```

外部启动器下每个进程都要进入同一轮 `generate`，vLLM 负责让提前结束的队列参加空调度。
所有进程在请求排空后按相同顺序加载同一份新快照，清空各自的前缀及历史状态。
vLLM 0.30 的进程插件可通过 `HYPER_RL_UNIFIED_EXECUTION=1` 注册同一架构。
这一步只识别带 `hp_recipe` 的 checkpoint，不改变 Trainer 的权重发布协议。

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
  外部启动器的独立验证使用完整 HP 快照，正式服务通过 Trainer 按桶更新。

在配好上述算子环境和空闲设备后运行[图回归](../../../../tests/st/_deepseek_v41_moe_graph.py)。
更换后端时使用独立进程。

```bash
export VLLM_ENABLE_V1_MULTIPROCESSING=0 HCCL_BUFFSIZE=384
export DS41_TEST_DP=1
DS41_TEST_MOE_BACKEND=local torchrun --standalone --nproc_per_node=2 -m tests.st._deepseek_v41_moe_graph
DS41_TEST_MOE_BACKEND=mc2 torchrun --standalone --nproc_per_node=4 -m tests.st._deepseek_v41_moe_graph
DS41_TEST_MOE_BACKEND=cann_megamoe torchrun --standalone --nproc_per_node=8 -m tests.st._deepseek_v41_moe_graph
```

在安装 Hyper-RL vLLM 插件的环境里，可另外运行[独立 EngineCore 用例](../../../../tests/st/_deepseek_v41_async.py)。
它在两张空闲设备上自动启动两个推理队列，对调长短请求，再复用本地前缀。
该用例将同一请求重新提交到另一张卡，检查插件注册、生成 token 和原始分数。各队列独立维护 KV 页。
下例使用完整 Decode 图。去掉 `--full-decode` 可单独验证局部图。

```bash
HYPER_RL_UNIFIED_EXECUTION=1 VLLM_ENABLE_V1_MULTIPROCESSING=1 VLLM_WORKER_MULTIPROC_METHOD=spawn \
  HCCL_BUFFSIZE=384 VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=30 python -m tests.st._deepseek_v41_async --full-decode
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
- 在上述两个 SparseFlashMLA 补丁之外，需安装 HP 对应的 `cann_ops_transformer`。
  910B 分页推理使用[包含 TopK 和 K 页距补丁的独立包](../../patches/README.md#910b-分页-lightning-indexer)。
  训练与推理均可加载这份单算子包，同时保留各自的 SparseFlashMLA。只更新内置 TopK 内核仍会复制全池。
  启动时用连续和跨页布局检查 C1/C2，在页间放置高分干扰键，检查错误寻址和同分结果。
  这项检查验证数值，消除复制还需核对设备轨迹。无需启用 vLLM 的全局 BI 开关。
- Actor 使用 HP 的 CANN 连续布局。[增量路径](../../ops/attention/paged_indexer.py)复用 HP 的同一 CANN 算子入口，
  直接传入 vLLM 的 Index K 页和页表，按比例复用各请求的有效长度和 C2 余量。
  比较规则为得分降序，精确同分时较大的请求内逻辑键索引优先。C2 使用压缩后的逻辑编号。
  选定集合后按 HP 的约定将有效索引升序排列并在右侧补 `-1`，供共享 Attention 归约。
  此规则不改变得分，不承诺 CANN 与 HP 原生打分跨后端逐位一致。
