# 训推一体架构如何保持强一致性

[使用指南](../README.md) · [Qwen3 实现细节](../../../docs/unified_execution_guide.md) · [DS4.1 实现细节](deepseek_v41.md) · [A2 验证范围](deepseek_v41_roadmap.md)

假设同一个请求的第 131 号 token 在采样时由单步 Decode 处理。训练时，它可能落在 CP 切分后的一段完整序列中。再次推理时，前 128 个 token 又可能直接命中缓存。我们希望同一个模型版本在这三种情况下，对实际采样动作给出逐位相同的原始 FP32 logprob。

这个目标决定了实现优先级。先守住数值结果，再减少通信、复制和图外开销。共享 HP 的前向是减少差异来源的手段。遇到必须支持反向、分页寻址或静态图的地方，两端可以使用不同组件，但需要给出可检验的对应关系。

## 1. 两个模型实例，一份执行计划

HP 负责训练模型、参数布局和可微计算。vLLM 决定本步运行哪些请求、token 怎样拼接、写入哪个 KV 槽位、是否命中已捕获的图。Hyper-RL 在 vLLM 里注册一个使用 HP 模型的 worker，并在两次执行之间发布权重。两端有独立的参数存储和进程生命周期。

```mermaid
flowchart TB
    C["配置、模型注册、拓扑"] --> P["校验执行计划和指纹"]
    P --> A["HP Actor 和 Reference"]
    P --> V["vLLM 注册的 HP worker"]
    V --> S["分页 Attention、专家通信、图回放"]
    S --> R["采样动作、原始分数 R、策略版本 v"]
    R --> O["Actor 无梯度重算 O"]
    A --> O
    O --> T["同版本的可微前向 T 与 GRPO 损失"]
    T --> U["反向和一次更新"]
    U --> W["发布可变权重并失效旧缓存"]
    W --> V
```

| 入口 | 需要保持的约束 |
| --- | --- |
| [模型注册](../models/registry.py) | 每个家族只声明一次模型身份、HP 构造入口、执行类、Attention 和允许的专家后端。训练和 vLLM 插件读取同一描述。注册阶段不导入设备运行时。 |
| [执行契约](../contract.py) | 明确模型家族、数值策略、Attention、MoE、两端计算轴和专家度数。训练进程解析计划，worker 从 `hf_overrides` 重建派生配置并核对指纹。 |
| [训练绑定](../training/bindings.py) | 先检查已物化的结构，再安装训练需要的算子和数值检查。HP 保留参数对象、自动微分和并行管理。 |
| [Qwen3 worker](../models/qwen3/rollout.py) | 重用 HP 建模与替换规则。对照 Actor 的模块、逻辑形状、别名和实际执行路径，再接入 vLLM 的分页及图执行接口。 |
| [DS4.1 worker](../models/deepseek_v41/rollout.py) | 由 HP 原名 checkpoint 和增量目录描述模型。先校验层结构、共享关系、算子与专家配置，再创建缓存和通信资源。 |

这里有三类互补检查。计划指纹能发现配置在传输中发生变化。结构校验能发现某个替换规则没有命中。两者都无法证明一个 NPU 算子的分块顺序，最终必须在真实请求和参数更新中校验结果。

### 最新 HP 接口需要处理的两个边界

**分片前恢复共享参数。** Qwen3 在 FSDP 包装前重新绑定应当共享的词嵌入和输出头。
[模型适配器](../../workers/adapters/qwen3.py)把 `source_shard_info`、`ignored_params` 和
`placement_factory` 交给同一个 HP FSDP2 管理器。遗漏最后一个参数会使最新的模型构建流程在进入首个训练步之前就失败。

**把首次加载移出编译图。** HP 的算子选择器按配置和设备缓存执行函数。首次命中 RMSNorm 等算子时，
加载 NPU 扩展会触发 Python 的动态导入。Dynamo 追踪完整前向时不能执行这一导入。
[Qwen3 worker](../models/qwen3/rollout.py)在目标设备上先解析 RMSNorm 和 RoPE，EP1 还解析本地专家需要的算子。
HP 会把已用算子写入统计字典。Dynamo 无法证明它和只读的后端选择映射互不影响，第二次访问时可能中断追踪。
因此只在编译推理的 worker 中复制当前选择，保留 HP 原有解析缓存。这个适配依赖固定版本 HP 的 `ops._state`，
升级 HP 时应重跑多层完整图测试。分布式路由专家在注册的图算子边界内执行。

## 2. 相同参数为什么仍会算出不同的结果

FP32 求和也有舍入误差。若计算单元由请求长度、并发度或 TP 度数决定，数学上等价的式子可能变成不同的加法树。共享 [TorchNPU Level 3](../batch_invariant.py) 给支持它的算子提供统一确定性策略。自定义算子还要自行对齐分块、有效值位置与中间舍入。

### Qwen3 的两个关键位置

**行并行投影。** 一侧 TP1、另一侧 TP2 时，前者可以一次计算完整内积，后者需要合并两份部分和。两端共同选择全局叶数 `G`，`auto` 对二次幂 TP 取两端的较大值。每个 rank 计算同一全局规约树中的完整子树，合并后再加偏置。HP 的输出布局明确标注规约已完成，避免在模块边界重复求和。Dense 覆盖 Attention 的 `o_proj` 和 MLP 的 `down_proj`，MoE 只覆盖前者。专家内部依旧保存完整矩阵。[PIK 计划](../execution_plan.py) · [行投影](../modules/row_parallel_linear.py)

**GQA 的注意力归约。** 训练需要连续序列和梯度，推理需要按照 vLLM 页表读取前缀。两侧共用 [FlashAttention NPU V4](../ops/attention/flash_attention_v4.py)，配套 [canonical rowsum 补丁](../../../docker/patches/flash-attn-npu-v4-canonical-rowsum.patch) 固定行求和。训练 CP 按全局位置组织 K/V，推理 PCP 通过调度元数据恢复实际请求的坐标。在可融合的 Q/K 归一化与 RoPE 上，保留训练参考的中间 BF16 舍入点。只把若干数学操作合成一个高精度表达式也可能引入位差。[训练 GQA](../training/grouped_query_attention.py) · [分页 GQA](../vllm/attention/paged_attention.py) · [Q/K 实现](../ops/attention/qk_norm_rope.py)

### DS4.1 的难点在窗口、选键和物理搬运

训练端使用带反向的连续 KV SparseFlashMLA，直接消费当前前向产生的激活。推理端使用 vLLM-Ascend 的分页 SparseFlashMLA，直接访问历史页。两者的接口和内核不同。训练无需重建推理页池，推理也无需把整段 KV 拷回连续缓冲。

1. **先决定能看见哪些键。** HP 的 Compressor、Indexer 和跨层共享关系规定了压缩组。Reuse 读指定来源层的结果，Reindex 保留来源 KV 并针对当前 Query 重新选键。训练保存本次前向的来源激活。推理按请求维护历史 KV 和尚未成组的尾部，使用绝对位置恢复边界。TopK 在截止处分数相等时优先保留较大的逻辑编号，选完再按逻辑编号升序交给 Attention。对已经选错的集合排序无法补救。
2. **再决定有效键放在哪些列。** 以 16 个 Query 头、128 窗口为例，位置 131 可见位置 4 至 131。训练处理从 128 开始的 Query 块，从键 1 开始读取并屏蔽前三列。单步 Decode 若直接从 4 读，有效键相同，列号却整体平移。分页内核从绝对位置恢复训练块起点，屏蔽 1 至 3，只计算真实到达的 Query。多 Query 训练的并行度可以保留。
3. **最后保证同一行收到完整贡献。** 对受影响的 Arch22 内核，若把窗口和压缩键分给不同核直接写最终结果，可能丢失一路。两端分别修正分核元数据，让同一 Query 的两路在同一核完成。物理页倒序时仍按逻辑顺序搬运。这里约束的是一行的贡献归属，一个核仍能处理多行。

训练切分同样要遵守这些边界。当前裁剪配置曾将 1062 个 token 等分在位置 531，同时切开 SWA 块和压缩组。将右侧补齐到 1088，切点变为 544。新增行通过掩码排除，已有 token 的绝对位置保持不变。[连续与分页的具体对照](deepseek_v41.md#3-attention-如何对齐连续-kv-和分页-kv-两套算子)

**性能关键在实际访问量。** Index K 只是复合页中的一个视图。若算子要求页间紧密连续，一次 Decode 也可能把整个池复制一遍。BF16 Lightning Indexer 补丁接收真实页距，按页表访问需要的切片。短行 MegaMHC 的优化调整 Decode 的调度参数，保留 HP 运算和训练侧调度。两者都可以在同一模型、相同缓存和并发配置下独立对照。[实测条件和数据](deepseek_v41_roadmap.md)

## 3. 专家选择是动态的，图的形状可以固定

路由先产生每个 token 的专家编号 `ids[T,K]` 和权重 `w[T,K]`。第 `j` 个槽位对应 router 返回的第 `j` 个专家。对两个 MoE 家族，都要在 FC2 之后使用路由权重，保留来源 token 的槽位顺序。先按专家所在卡做一次局部加权求和，改变 EP 度数时加法分组就会变化。

```text
expert = ids[j]
v[j] = FC2_expert(SwiGLU(FC1_expert(x)))
routed(x) = 按原槽位顺序合并 w[j] × v[j]
```

[ExpertLayout 和 run_experts](../ops/moe/routing.py) 约束全局专家编号、完整矩阵的归属、路由形状与分块。它保留两种调度方式。独立来源允许本地零行，但必须参加同组通信。带上限的设备通信使用同步物理长度和有效行掩码。二者都不能因为本卡空闲而跳过其他卡需要的 collective。

### Qwen3-30B-A3B 如何减少结果回传

HP 普通 EP 在训练时可以读取各卡的 token 计数，构造变长 All-to-All。将这段代码捕获进图会碰到设备到主机的同步，捕获时的通信长度也不适用于下一次路由。推理保留 HP router 和分片，只在 `mlp.experts` 处替换执行路径。

- 输入端按 TP、SP 和实际 EP rank 顺序识别独立来源。TP 副本只交换不同来源的行，SP 各 lane 拥有不同的行。vLLM 给出调度长度，空行用无效专家编号填充。激活和整数编号共用一个通信包，权重留在来源。
- 专家端复用 Ascend 路由打包和 HP 的 `compute_experts`。输出恢复为未加权的 `[来源数 × 桶长, K, H]`。一个槽位只有一个贡献者，其他 rank 写零。把 BF16 位模式视为 INT16 做 SUM，可以原样传递唯一的贡献，连负零也能保留。
- 来源端按 HP 的 unpermute 规则合并。静态图的输入显式携带本层的权重视图，发布后仍读取原地址。[图边界](../vllm/moe/grouped_experts.py) · [收发过程](../vllm/moe/all_gather.py)

**为什么把专家计算交回 HP。** Qwen3 的 BF16 专家先得到 `BF16(SiLU(gate))`，再与 Up 相乘。
直接使用一次融合的 `npu_swiglu(gate, up)` 会省掉中间舍入。即便路由和通信完全正确，FC2 读到的向量也会改变。
例如 gate 为 `0.6171875`，Up 为 `1.828125`，一次融合得到 `0.734375`，HP 得到 `0.73046875`。
[BF16 回归测试](../../../tests/ut/unified_execution/test_unified_ep.py)用这组值检查第二层的已发布投影。
两种回传策略都复用 HP 的 GMM、SwiGLU 和第二次 GMM。vLLM-Ascend 的路由打包仍在图内完成，分组长度无需送回主机。

以推理 DP2、TP2、EP4、SP 关闭为例。rank 0、1 都处理请求组 A，rank 2、3 都处理 B。四张卡各自只持有四分之一专家。`all_gather` 的副本路径对 A、B 全部槽位执行 EP AllReduce，每卡最后只取自己需要的一组。可选的 `all_gather_rs` 利用 rank 顺序 `[A0,A1,B0,B1]` 做两步通信。

```text
EP ReduceScatter    rank 0 ← A 前半    rank 1 ← A 后半    rank 2 ← B 前半    rank 3 ← B 后半
TP AllGather         [0,1] 拼回 A                        [2,3] 拼回 B
来源加权             两个 A 副本各自按原 TopK 加权       两个 B 副本各自按原 TopK 加权
```

切分的是连续结果缓冲，两半可以落在同一 token 内部。TP 拼回后才执行任何浮点合并。只有一个来源、SP 开启、EP 小于或等于 TP、EP 无法分成完整 TP 组、实际 rank 顺序不匹配时，都拒绝这个显式选择。独立行的常规路径已经使用 ReduceScatter。[归属校验与通信](../vllm/moe/collectives.py)

设每个来源的结果大小为 `B`，来源数 `S`，TP 度数 `P`，EP 度数 `E=S×P`。用环形集合通信估计每个 rank 的发送字节，原回传为 `2(E−1)/E × SB`，分段回传为 `(E−1)/E × SB + (P−1)/P × B`。DP8、TP2、EP16 时从 `15B` 降至 `8B`。这个估计只涉及回传。输入 AllGather、专家矩阵乘和槽位缓冲仍在，新路径多一次 collective 启动。小批量能否提速，需要按实际网络和图档位实测。

[四卡和八卡槽位回放](../../../tests/st/_moe_slot_return.py)使用 Top-8、隐藏宽度 2048，覆盖空来源、负零、集中路由和所有权变化。
在单机 910B4、EP8、TP2 的独立回传图中，1 行时分段回传约慢 7%，8 行和 32 行时分别约快 14% 和 12%。
这解释了为什么保留配置开关。实际整网还受计算、输入交换、并发和调度影响。

### DS4.1 为什么选择另一组通信算子

训练 EP1 用 HP GMM，EP>1 按配方启用 Hyper-Multicore MegaMoE Push。普通 Push 依赖动态接收缓冲，当前版本拒绝 ACL 图捕获。可捕获入口的加权位置与这里的 FC2 后加权要求不同。推理因此保留 MegaGate、共享专家及残差，单独改变路由专家的执行方式。

| 推理实现 | 动态变化放在哪里 | 如何保持数值 |
| --- | --- | --- |
| [MC2](../ops/moe/mc2.py) | Dispatch V2 和 Combine V2 在设备侧按本步路由收发。HP 使用设备分组计数执行 GMM | 保留 HP 的截断 SwiGLU、完整专家投影及输出加权 |
| [CANN MegaMoE](../ops/moe/cann_megamoe.py) | 预建对称通信缓冲，设备侧融合收发和专家计算 | 对齐激活精度，关闭会改变 K 维累加次序的 BF16 ShuffleK，发布后刷新派生权重 |

[调度状态](../vllm/moe/schedule.py)让各 DP 队列使用相同的物理档位和通信次数，实际有效行由设备掩码决定。完整 Decode 图与局部 MoE 图只选择一个捕获边界。vLLM 仍负责调度、图档位选择和采样。完整 Decode 图指模型解码主干，不能据此推断任意形状 Prefill 或整个 RL 循环都已入图。

Qwen3 的 Top-8、激活、TP 副本和 PCP 来源与 DS4.1 的 Top-6、截断激活、独立 DP 队列不同。把两者共用的部分限制在专家归属与路由接口，可以单独验证新的通信策略，不会悄悄改变另一个模型的公式。

## 4. 发布完成后，下一次回放必须读到新版本

训练和推理的分片可以不同。发送端按逻辑参数组桶，接收端根据本地所有权定位切片。Qwen3 的[加载器](../vllm/weight_loader.py)还要处理融合投影和 HF 名称。DS4.1 保留 HP 原名。共卡以 IPC、分卡以 HCCL 传输。旧前缀必须失效，接收集合完整、派生状态刷新并确认所有桶后才能声明新版本可用。[发布流程](../../weight_sync/publication.py)

共卡可在采样完成后释放权重池。Level 1 保留 CPU 备份，Level 2 依靠下一次发布恢复可变权重。图引用的是地址，换一个数值相同的新张量也可能让旧图继续访问旧数据。因此参数按原地址更新，常量缓冲和捕获所用指针需要有独立的生命周期。

**Engram 是一个例外。** 冻结的 `engram.embed.weight` 只在初始化时核对。每台主机为每张表创建一份共享 BF16 存储，训练通过 VP 路由到行 owner，推理 worker 映射同一文件并通过 Ascend UVA 查表。映射的是同一组物理页，每个进程自行注册地址。共享表和查表指针不依赖会被丢弃的权重池。WKV、Q、K 等可训练参数仍逐轮发布。分布式断点记录基座表摘要，HF 导出恢复完整表。[共享表](../models/deepseek_v41/shared_engram.py) · [训练查询](../models/deepseek_v41/host_lookup.py)

**服务退出也有顺序。** 在 vLLM 0.30 的统一模型路径，Hyper-RL 先通知服务主进程退出，
给 API、EngineCore 和 worker 留出关闭窗口。可选的[空闲 API 补丁](../patches/vllm/runtime/idle-shutdown.patch)
负责在销毁队列前取消空闲消费者。它不拦截运行中的引擎错误。

## 5. 怎样用实验区分错误和性能改进

1. 固定版本和前缀，依次比较单请求、拼批、分块、前缀命中、Decode、图回放。先查选中的键和专家编号，再查未加权槽位与加权结果。仅看最终平均误差很难区分路由错误和舍入变化。
2. 用[统一动作审计](../training/audit.py)比较 R、O、T。按训练损失实际使用的掩码在本地 CP 分片检查。全局只规约计数，TP 副本均检查，报告的动作数去重。拒绝空批、非有限值、旧版本、漏数和任意位差。更新后重新采样，跨版本不要求分数相同。
3. 分别验证梯度有效性、实际权重变化和下一轮发布可见性。前向逐位一致无法证明反向跨并行度逐位相同。合成奖励可用于触发非零更新，不能用它推断任务收益。
4. 性能对照保持模型、权重、调度预算、并发、长度、缓存状态和图模式一致。区分首次输出、持续 Decode、阶段切换和发布耗时。关闭诊断同步，单独记录显存峰值及回放命中。

## 6. 新组件放在哪里

```text
unified_execution/
  contract.py   execution_plan.py   batch_invariant.py   配置传输、替换规则、进程数值策略
  models/       registry.py 与各家族的 registration.py、工厂、专用适配
  modules/      装配到 HP 模型的模块和替换入口
  ops/          Attention、MoE 的张量运算及硬件算子接口
  training/     训练角色绑定、GQA、专家空行修复、可选动作审计
  vllm/         worker 入口、并行域、分页缓存、图边界、通信和加载
  patches/      按上游版本和构建目标区分的源代码补丁
```

接入新模型先在 `models/<family>/registration.py` 声明 `FAMILIES`，给出可复用的模块和各自的执行限制。独有的层语义和 checkpoint 校验留在模型目录或配置模块。共享算子只接收显式张量和布局，调度状态归 vLLM 侧。新家族还需接入 Hyper-RL 的模型身份、权重映射和验证用例。逐项验收见[新模型接入大纲](../../../docs/unified_execution_design.md)。
