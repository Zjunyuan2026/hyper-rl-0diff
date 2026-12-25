# DeepSeek-V4.1 在 Ascend 上的训推一致性设计

[统一使用指南](../README.md) · [跨模型设计](architecture.md) · [A2 配方](../models/deepseek_v41/README.md)

## 1. HyperParallel 如何训练 DeepSeek-V4.1

先看 HyperParallel（HP）随模型发布的[文本训练配方](https://github.com/mindspore-ai/hyper-parallel/blob/5d16466eec961198cdde9de3bf1aff6b8613dcb3/hyper_parallel/models/deepseek_v41/recipe/train_deepseek_v41_online.yaml)。
这份配方采用 BF16 前向、FP32 梯度归约，开启上下文并行（CP）和专家并行（EP）。
公开配方用 40 层、16 个路由专家、CP=4、EP=8 验证训练流程。CP 将长序列分给多张卡处理，EP 将路由专家分给多张卡执行。
训练与推理的序列分块方式、专家分布都可能不同。训推一致要解决的核心问题，是如何在这些变化下保持同一 token 的计算结果不变。

### 一层 Decoder 的计算

```mermaid
flowchart TB
    H["输入隐状态"] --> E["部分层注入 Engram 历史信息"]
    E --> A["MegaMHC 组织 Attention 输入与残差"]
    A --> B["CSA2 Attention<br/>滑动窗口与压缩稀疏注意力"]
    B --> C["MegaMHC 组织 MoE 输入与残差"]
    C --> G["MegaGate<br/>选出 6 个专家及其权重"]
    C --> S["共享专家"]
    G --> R["路由专家<br/>投影 → SwiGLU → 投影"]
    R --> W["按路由权重合并"]
    W --> Y["与共享专家输出相加"]
    S --> Y
```

图中省略了跨层残差和 KV 共享连线。[HP 的解码层](https://github.com/mindspore-ai/hyper-parallel/blob/5d16466eec961198cdde9de3bf1aff6b8613dcb3/hyper_parallel/models/deepseek_v41/modeling_deepseek_v41.py#L378-L504)有三个与推理密切相关的特点。

- **mHC 和 Engram。** MegaMHC 负责 Attention、MoE 前后的多路残差混合。部分层还会根据相邻 token 计算 Engram 哈希并查表。增量推理除了保存 KV，还需要保留这些层依赖的 token 历史。
- **Attention。** 前两层使用 128 token 的滑动窗口（SWA）。后续层在保留窗口的同时加入压缩稀疏注意力（CSA）。Compressor 生成长程 KV，Indexer 为每个 Query 选出最多 512 个长程键。多个层可以共享同一层生成的 KV，也可以基于共享 KV 重新选键。配方为 Indexer 和核心 Attention 选择了 CANN 后端。
- **MoE。** MegaGate 决定把 token 送给哪些专家。每个路由专家依次执行第一次投影（FC1）、带截断的 SwiGLU 和第二次投影（FC2）。DS4.1 在 **FC2 之后**应用 Top-6 路由权重，合并六路结果，再加上独立的共享专家输出。

### 为什么同一份配方在不同 EP 规模下走不同的 MoE

配方开启了 `use_mega_moe`，指定 `expert_dispatch_mode="push"`。HP 构建 [GroupedExperts](https://github.com/mindspore-ai/hyper-parallel/blob/5d16466eec961198cdde9de3bf1aff6b8613dcb3/hyper_parallel/components/modules/moe/grouped_experts/grouped_experts_family.py#L158-L202) 时还会检查实际的专家并行规模。

| 训练条件 | HP 选择的实现 | 一行 token 如何执行 |
| --- | --- | --- |
| EP=1 | 本地 `GroupedExpertsModule` | 所有专家都在本卡。按专家重排 token，用两次分组矩阵乘（GMM）和中间激活完成计算，再恢复原顺序并加权 |
| EP>1，沿用公开配方 | `EPMegaGroupedExperts`，调用 [Hyper-Multicore MegaMoE Push](https://github.com/mindspore-ai/hyper-parallel/blob/5d16466eec961198cdde9de3bf1aff6b8613dcb3/hyper_parallel/components/modules/moe/grouped_experts/ep/ep_mega_grouped_experts.py#L54-L88) | 专家分布在不同卡上。融合执行器负责跨卡分发、专家计算和结果回收 |
| EP>1，关闭 MegaMoE | 普通 `EPGroupedExperts` | 通过 All-to-All 将 token 送到专家所在卡，在本地执行 GMM，再把结果发回来源卡 |

**MegaGate 和 MegaMoE 是两个独立选择。** EP=1 时仍可用 MegaGate 做路由，路由专家则走本地 GMM。
这意味着即使推理完全沿用 HP，单卡推理和多卡训练也可能执行两套不同的专家计算。它们的数值首先要在 HP 内部对齐。

## 2. 如何把训练架构接入 vLLM

训推一致要求在**同一版权重、同一输入前缀**下，vLLM 对实际采样 token 返回的 FP32 logprob 与 Actor 重算的值逐位相等。
Actor 一次处理整条序列，vLLM 却可以把同一条序列拆成多个 Prefill 块，在 Decode 时和其他请求混批。两端必须允许不同的执行方式。

Hyper-RL 向 vLLM 注册 [`HyperParallelDeepseekV41ForCausalLM`](../models/deepseek_v41/rollout.py)。
这个适配器通过 [HP 模型工厂](../models/deepseek_v41/builder.py)构建独立的推理实例，沿用训练侧的解码层、参数名和权重语义。
vLLM 负责任务调度、缓存分配和采样。一次调度中的有效 token 一起进入 HP 前向，vLLM 选出要采样的隐状态，再交给 HP 的输出头。

| 计算边界 | 两端共用什么 | 为什么还需要推理适配 |
| --- | --- | --- |
| 模型主干 | HP 解码层、mHC、投影、RoPE、门控、共享专家和输出头 | 从调度器给出的新增 token 恢复请求内位置和 Engram 历史 |
| Attention | 压缩与选键规则、因果可见范围和归约顺序 | 训练算子要支持反向，推理算子要直接读取分页缓存 |
| 路由专家 | 专家编号、Top-6 权重、激活精度和输出加权规则 | 训练端跨卡通信依赖动态路由，推理端还要求能够回放静态图 |

两端采用相同的 TorchNPU Level 3 策略。它能约束支持该策略的算子，却无法替两套实现决定如何分块、如何处理同分键、在哪一步舍入。
下面两节说明这些差异如何解决。

## 3. Attention 如何对齐连续 KV 和分页 KV 两套算子

### 为什么不能直接共用一个 SparseFlashMLA

**训练侧和推理侧调用的是两个不同的 SparseFlashMLA 实现。** 名称相似，但它们读取 KV 的方式、保存的中间结果和反向能力都不同。

| 计算环节 | HP 训练端 | vLLM-Ascend 推理端 |
| --- | --- | --- |
| 算子入口 | [`cann_ops_transformer.sparse_flash_mla`](https://github.com/mindspore-ai/hyper-parallel/blob/5d16466eec961198cdde9de3bf1aff6b8613dcb3/hyper_parallel/components/ops/impl/dsa/_sparse_flash_mla.py#L147-L184) | [`torch.ops._C_ascend.npu_sparse_flash_mla`](../ops/attention/paged_sparse_mla.py) |
| KV 读取 | HP 训练接口传入连续 KV，单文档可用 `BSND`，打包文档可用 `TND` | Query 采用 `TND`，KV 采用 `PA_BBND`，按各请求的页表读取原始页和压缩页 |
| 反向 | 前向保存输出和 softmax 的对数归一化项（LSE），反向调用 `sparse_flash_mla_grad` | 当前分页接口提供推理前向，没有可用于训练的配套 backward |
| 生命周期 | KV 来自本次训练前向，无需维护跨步的分页缓存 | 每步只写入新 KV，历史页跨步保留，可供前缀缓存复用 |

如果在 Decode 中直接调用 HP 的连续 KV 接口，每一步都要先从物理页取回历史 KV，再整理成连续张量。
反过来，若把分页前向直接换进训练，模型就无法通过该接口回传梯度。
因此训练保留连续 KV 和配套反向，推理保留分页读写。两端在进入核心算子前统一逻辑输入，并分别修复影响前向结果的内核行为。

### 先保证每个 Query 读到相同的键

推理端沿用 HP 的投影、RoPE、Compressor 池化、Indexer 选键和输出投影。
[增量适配器](../models/deepseek_v41/attention.py)从 vLLM 取得请求边界、绝对位置、页表和写入槽位，补上整段训练中天然存在的历史信息。

- **压缩组可能跨步。** C2 将相邻两个 token 压成一个键。若 Prefill 恰好在第一个 token 后结束，推理端暂存它的投影和旋转系数。第二个 token 到达后才调用 HP 完成池化，并把完整的键写入长程 KV 和索引缓存。其他层按 HP 定义的来源层读取共享状态。
- **TopK 截止处可能同分。** 两次执行若淘汰了不同的键，事后排序也无法恢复相同的集合。使用 CANN Indexer 时，[选键补丁](../patches/cann-opp/arch22/lightning_indexer_v2/indexer-topk.patch)在精确同分时优先保留较大的请求内逻辑编号，再按编号升序将选中结果交给 Attention。

### 再保证同一批键以相同的方式参与计算

**SWA 的难点是完整序列和单步 Decode 的计算块起点不同。** 以 16 个 Query 头为例，训练内核每块处理 16 个 Query。
从零开始编号，位置 131 在训练中属于从 128 开始的块，单步 Decode 却只收到位置 131。

| 执行方式 | 从哪里开始读 KV | 位置 131 实际能看见的 KV |
| --- | --- | --- |
| 整段训练 | 块首 Query 128 的窗口起点 1 | 4 到 131 |
| 直接按 Decode 输入重新分块 | 当前 Query 131 的窗口起点 4 | 4 到 131 |
| 按训练块边界对齐的 Decode | 仍从 1 读取，屏蔽位置 1 到 3 | 4 到 131 |

三行的可见集合完全相同，但第二行的有效值在计算块中的列位置发生了变化，浮点归约可以因此出现位差。
[分页 SWA 补丁](../patches/vllm-ascend/arch22/sparse_flash_mla/aligned-swa.patch)从绝对位置恢复训练块的边界。
推理只计算真正到达的 Query，训练仍能一块处理多个 Query。

**CP 切点也会改变计算块的起点。** 例如 1062 个 token 平分给两张训练卡，第二张卡从 531 开始，
既切进了一个 16 行的 SWA 计算块，也切开了一对待压缩的输入。同一段长提示词在单卡通过，
这样切分后却出现动作分数差异。对于当前 A2 融合配方，我们沿用 Actor 的右侧补齐，把总长补到 1088，
使第二张卡从 544 开始。有效 token 的位置保持不变，路由和损失掩码排除补齐行。
HP 继续负责切分标签所对应的输入、交换跨卡窗口与压缩 KV，训练仍在各卡计算局部损失。

**CSA 的难点是同一行有两路贡献。** 部分 Arch22 内核在 Level 3 下会把原始窗口和压缩键分给不同核，
但执行核直接写最终结果，缺少跨核合并，可能丢失其中一路。为此，[训练侧](../patches/ops-transformer/arch22/sparse_flash_mla/csa-only.patch)和
[推理侧](../patches/vllm-ascend/arch22/sparse_flash_mla/csa-metadata.patch)分别约束分核计划，让同一 Query 的两路贡献在同一核完成。
这个约束仍允许一个核处理多个 Query。

**分页还会改变 KV 的物理顺序。** 相邻逻辑页可能落在地址倒序的物理页上。按物理地址重排搬运顺序，会让结果依赖 vLLM 如何分配页面。
[有序搬运补丁](../patches/vllm-ascend/arch22/sparse_flash_mla/ordered-kv.patch)保留正序页的成对搬运，倒序时按逻辑键顺序读取。
这样，前缀命中和请求调序可以改变页表，同时保持每个 Query 的归约顺序。

## 4. MoE 先对齐专家计算，再解决推理静态入图

### 训练用的 MegaMoE 为什么不能直接放进推理图

单卡上，HP 的本地 GMM 可以直接使用设备上的专家分组计数。多卡上，Gate 每次选中的专家不同，
各卡之间要收发的 token 数也随之变化。**即使连续两步 Decode 都只处理一个 token，两次命中的专家也可能分布在完全不同的卡上。**

两条训练路径分别遇到不同的限制。

- **普通 EP GMM。** HP 的 [EPContext](https://github.com/mindspore-ai/hyper-parallel/blob/5d16466eec961198cdde9de3bf1aff6b8613dcb3/hyper_parallel/distributed/expert_parallel/ep_context.py#L213-L221) 先交换各卡计数，再将它们转换为 All-to-All 的收发长度列表。直接捕获这条 eager 路径会遇到主机读取设备计数的问题。若把捕获时的长度固定下来，下一次路由变化就可能发错数据。
- **Hyper-Multicore MegaMoE Push。** [当前执行器](https://github.com/mindspore-ai/hyper-multicore/blob/1eb7f8fc572d3c5a13149eb373d7702fbd9d85ca/hyper_multicore/modules/mega_moe/module.py#L881-L917)需要处理动态 token 数和接收缓冲扩容，普通入口明确拒绝 ACL Graph 捕获。另一个可捕获的 `forward_fx` 入口要求在 FC2 **之前**乘路由权重，而 HP 的 DS4.1 主干要求在 FC2 **之后**加权。把权重移到矩阵乘之前会改变有限精度下的舍入位置。

因此，训练端按 EP 规模保留原有的专家实现。推理端继续使用 HP 的 MegaGate、共享专家和最终加法，只为多卡的**路由专家分支**接入可回放的执行后端。

### 不同的专家实现如何得到相同输出

对于一个 token，HP 主干的计算可以简写为下式。这里的 `i` 对应 Top-6 中的一个位置，`wᵢ` 是 Gate 给这个位置分配的权重。

```text
专家输出ᵢ = FC2ᵢ(SwiGLU(FC1ᵢ(x)))
MoE 输出  = 共享专家(x) + Σᵢ wᵢ × 专家输出ᵢ
```

即使选中了相同的六个专家，下面三处差异仍可能改变最终结果。

1. **激活如何舍入。** 即使 FC1 输出相同，不同的 SwiGLU 实现也可能在 BF16 舍入边界上相差一个值。
   例如 FC1 的两个分量为 `5.9375` 和 `1` 时，实测 torch-npu 融合激活给出 `5.9375`，HP 原生激活和 Hyper-Multicore Push 都给出 `5.90625`。
   因此普通专家在 NPU 上复用 HP 的 `native` SwiGLU，在 FP32 中完成截断、SiLU 和乘法，到 FC2 输入处再转回 BF16。
2. **矩阵乘如何累加。** CANN MegaMoE 的 ShuffleK 会改变 K 维分块的累加顺序。即使激活已经对齐，FC1 或 FC2 仍可能出现位差。
   对 A2 的 BF16 路径，[内核补丁](../patches/ops-transformer/arch22/mega_moe/disable-shufflek-bf16.patch)关闭 ShuffleK，保留融合通信和专家计算。
3. **专家结果如何合并。** 若先在专家所在卡上把本卡的贡献相加，再把各卡的部分和相加，调整 EP 规模就会改变分组。
   HP 普通 EP 和所用的 BF16 Push 路径都将结果恢复到 token 来源卡的原始 Top-6 槽位，按路由权重合并。
   推理后端也要对齐这个输出加权结果，最后再加共享专家输出。

### 两种推理后端如何处理动态通信

```mermaid
flowchart TB
    X["来源卡上的 token"] --> S["HP 共享专家"]
    X --> G["HP MegaGate<br/>专家编号与 Top-6 权重"]
    G --> D["MC2 Dispatch V2"]
    D --> E["HP 本地 GMM → SwiGLU → GMM"]
    E --> C["MC2 Combine V2"]
    G --> M["CANN MegaMoE<br/>对称缓冲、跨卡通信与专家计算"]
    C --> R["来源卡收到已加权的路由专家输出"]
    M --> R
    R --> Y["HP 相加"]
    S --> Y
```

图中两条路由分支由推理配置**二选一**。EP=1 时直接调用本地 HP 专家，无需跨卡通信。

| EP>1 的推理后端 | 动态部分在哪里处理 | 保留的计算 |
| --- | --- | --- |
| [MC2 + HP](../ops/moe/mc2.py) | Dispatch V2 按本步路由发送 token，返回设备端分组计数。Combine V2 根据分发信息回收并加权 | 中间调用 HP 的 `compute_experts`，直接复用训练端的两次 GMM 和激活 |
| [CANN MegaMoE](../ops/moe/cann_megamoe.py) | 预先建立对称通信缓冲，融合算子在设备侧根据实际路由完成分发、计算与回收 | 对齐 HP 的激活、矩阵乘累加和输出加权。它与训练端的 Hyper-Multicore MegaMoE 是两套实现 |

### DP 各跑各的请求，为什么还要同步？

[单机推理](../models/deepseek_v41/moe.py)使用 TP=1、DP=EP。以两张卡、16 个路由专家为例。
两卡都有完整的 Attention、路由器和共享专家，各自维护请求进度和 KV 页。
卡 0 保存专家 0 至 7，卡 1 保存专家 8 至 15。假设卡 0 正在做一条请求的 Decode，
卡 1 正在做另一条请求的 Prefill。卡 0 的 token 如果选中了专家 12，就要送到卡 1 计算。
Combine 把贡献送回卡 0，和这个 token 的其余专家贡献合并，再加上卡 0 的共享专家结果。
**下一层只需要本队列的隐藏向量。** 两张卡之间无需再 AllGather 整批输出，也不会交换 KV 页。

两边可以有不同数量的请求和 token，但同一层必须按相同顺序调用专家通信。
假如卡 0 已经完成全部请求，卡 1 仍可能选中专家 3。vLLM 此时会给卡 0 一个空调度步。
[增量解码器](../models/deepseek_v41/attention.py)在 eager 空调度时可以跳过 Attention，
只参加每层 MoE，继续计算其他卡发来的专家任务。整图回放时也要保证专家通信顺序，处理方式见下文。

### 静态图固定哪些量，哪些量仍能变化

[MoE 局部图](../models/deepseek_v41/moe_graph.py)复用 vLLM-Ascend 的 `ACLGraphWrapper`。
加载权重后，每层按若干种输入 token 行数预先捕获。**固定的是输入规格、缓冲地址和算子调用顺序。每次命中的专家、每个专家的工作量和路由权重仍由 NPU 动态计算。**

例如两卡分别有 1 行和 3 行，vLLM-Ascend 先同步各队列的 token 数。
两卡用最大值 3 选择同一张 4 行图，分别只启用前 1 行和前 3 行。有效行掩码在回放前原地更新，
补齐行不参加专家路由、KV 缓存或采样。超出图规格时，所有卡一起回退到同一后端的 eager 路径，
只在专家分发前补齐张量，按一致的边界分块通信。这样 vLLM 可以继续动态组批，Attention 和 mHC 保持 eager，
只有 MoE 进入局部静态图。发布新权重时先清除旧版本的前缀缓存，再原地刷新参数和派生缓冲，并检查图捕获的地址仍然有效。

### 多个 DP 队列如何一起回放完整 Decode 图

把图边界放到整个 HP 解码主干后，vLLM 为每种预设批量准备一张图，命中时
从 Embedding 一直执行到最后的 RMSNorm。模型返回隐藏向量后，vLLM 继续挑选位置、计算 logits 和采样。
[完整图配置](../models/deepseek_v41/README.md#完整-decode-图)使用 vLLM 的
`FULL_DECODE_ONLY`，此时不再捕获每层独立的 MoE 图。

**各卡选择同一个图规格，图中参与路由的行可以不同。** vLLM-Ascend 在调度时已经同步了执行模式和行数。
例如两张卡各有 3 条和 1 条请求，纯 Decode 时两边都回放 4 行图。各卡在图内从设备上的序列长度和
SWA 槽位得到有效行，分别只发出 3 行和 1 行专家请求。若某张卡要做分块 Prefill，
这一步两卡都使用 eager。HP 沿用这一决策，不再增加一次跨卡同步。

空队列是最容易出错的情况。vLLM 为它生成的占位请求也可能有长度 1，但没有可写的 SWA 槽位。
整图仍会执行 Attention 和各层 MoE。这张卡不更新真实的 Engram 和压缩状态，不发送占位行，
仍然接收和计算其他卡的专家任务。下一步只需更新设备元数据，同一张图就能恢复处理真实请求。

这里不能拿压缩 KV 的槽位判断请求是否有效。每条请求只增加一个 token，C2 却可能只有部分请求正好完成一对。
[DecodeBatch](../models/deepseek_v41/incremental.py)从 vLLM 提供的设备端长度和页表取数，
每行把上一条待配对投影和当前投影交给 HP Compressor。未成对时更新请求自己的状态，
vLLM 的无效槽位阻止写入尚不存在的压缩键。补齐行不会更新有效请求的历史。
分页 Lightning Indexer 直接读取有效键，避免为固定形状而将全批次的键展开到最大上下文长度。

### 为什么要为 Decode 单独安排 MegaMHC 任务

HP 把残差更新、投影、系数计算和下一段的输入归一化放进一次 MegaMHC 调用。
融合减少了算子启动次数，核间仍需等待数据。训练时可以用很多 token 填满核，
而 32 行 Decode 只有一个投影块。原调度把逐行独立的 Post 和 Mapping 也各交给一个向量核，
其中每行的 Sinkhorn 还要迭代 20 次。依赖就绪后，下游核还可能在等待下一次轮询。

[调度补丁](../patches/README.md#910b-短行-megamhc)保留同一组设备计算。
以 32 行为例，Post 分给 8 个任务，每个处理 4 行，全部完成后才开始 NormCast。
投影仍一次处理 32 行。Mapping 分给 16 个任务，每个处理 2 行，只等待所属的投影块。
最后同时等齐 16 个 Mapping 和 1 个 RMSNorm。依赖任务每 1 微秒检查一次事件。
这里没有拆开单行归约或改变 Sinkhorn 迭代顺序。

同样是 32 行，分块 Prefill 也可能命中这个尺寸。只按行数选择计划会让两种负载互相影响。
因此[推理实例](../models/deepseek_v41/attention.py)在捕获前单独准备各图规格的计划，
只在 vLLM 完整 Decode 图的前向作用域选择它们。回放直接复用图中记录的设备地址，
普通计划缓存的淘汰不会释放这些地址。训练和 eager 路径继续使用 HP 默认调度。

### 为什么最后的 mHC 也要控制加法顺序

两端 Attention 和 MoE 的输出相同，仍有可能在最后的四路残差合并时失去逐位一致性。
在 910B4 上，Level 3 下相同的四个 FP32 乘积，单行求和与整段求和可能相差一个 FP32 表示单位。
若其中一个和恰好是两个 BF16 数之间的中点，舍入后的隐藏向量就会不同。
即使目标 token 的 logit 相同，其他词的 logit 变化也会影响 log_softmax 的分母。

[统一执行适配](../modules/shifted_mhc.py)仅在本模型实例的最后一次合并中，按残差流序号依次做 FP32 加法，
最后转换一次 BF16。保留 HP 的模型主体、层内 MegaMHC、参数及梯度路径。
这个改动同时作用于训练、eager 推理和图回放。

## 5. 怎样判断两端已经对齐

最终比较的是**同一版权重、同一批实际采样动作**。保留 vLLM 生成时记录的 logprob，
由独立 HP 模型读入完整序列，使用前一位置的 logits 为每个动作打分，再按 FP32 位模式逐项比较。
仅比较图回放和推理 eager 的输出，无法发现两者相对于训练端共同存在的偏差。

在 910B4 的 BF16 裁剪模型上，已分别验证以下两条链路。

- **Attention。** 独立 HP 训练进程使用连续 KV 和配套反向，vLLM 使用分页 KV。分块 Prefill、混合 Decode 和前缀复用下，70 个采样动作的带梯度前向、评估前向均与推理逐位一致，并检查了反向梯度。这里要求前向逐位一致，反向检查梯度有效性。
- **MoE。** 固定同一份权重和请求，在 EP=2、8 上分别运行 MC2 + HP 和补丁版 CANN MegaMoE。四组的 90 个动作及分数一致，独立 HP 本地 GMM 模型重算也逐位相同。训练侧 EP GMM 与 Hyper-Multicore Push 的对齐另在 MoE 层验证。

[独立 DP 队列测试](../../../tests/st/_deepseek_v41_moe_graph.py)进一步把不同长度的请求同时分给各卡。
在 DP8、EP8 上，MoE 局部图用例每种后端核对 264 个动作。完整 Decode 图用例使用更长的 C2 请求，
包含空队列、恢复服务、前缀命中、权重重载和跨 256 行的通信分块。

| 完整 Decode 图 | MC2 对 HP 重算 | 补丁版 CANN MegaMoE 对 HP 重算 | 每种后端各卡合计回放 |
| --- | ---: | ---: | ---: |
| DP2、EP2 | 88/88 | 88/88 | 40 次 |
| DP4、EP4 | 176/176 | 176/176 | 80 次 |
| DP8、EP8 | 352/352 | 352/352 | 160 次 |

动作数包括 Prefill 首个动作和混合步。回放只统计实际命中的完整图，每个 rank 均覆盖空队列与有效请求。
两种后端每张卡的输入、采样动作和 FP32 分数位模式相同，扩大并行规模后重合队列的结果也相同。
这里的独立对照用的是单卡 HP 分页整段打分。

以下各行统计采样分数（R）、旧策略重算（O）和带梯度前向（T）三者逐位相同的动作数。
在 Hyper-RL 中，[训练角色入口](../models/deepseek_v41/training.py)保留 HP 连续 KV 的反向。
[多卡用例](../../../tests/st/_deepseek_v41_training.py)分别验证了以下组合。

| 推理 | 训练 | 一次合成 GRPO 更新前后 |
| --- | --- | --- |
| 单卡完整 Decode 图，CANN BF16 Indexer | 单卡连续 KV，CANN BF16 Indexer | C2 跨层复用与 C1、C2 独立来源各 40/40 |
| 单卡分页 worker | DP2、CP4、EP8、VP8 | 40/40 个动作的 R、O、T 逐位相同 |
| 双卡 MC2 局部图，HP 原生 Indexer | 双卡 HP MegaMoE Push | 40/40 |
| 双卡 MC2 完整 Decode 图，C1、C2 独立来源 | 双卡 HP MegaMoE Push，CANN BF16 Indexer | 40/40 |
| 双卡 CANN MegaMoE 完整 Decode 图，C2 跨层复用 | 双卡 HP MegaMoE Push，CANN BF16 Indexer | 40/40 |

最后三行的双卡配置均使用 TP1、DP2、EP2。完整 Decode 图配套的训练和推理都使用 CANN BF16 Indexer。
两种推理后端分别覆盖一种压缩布局，各自与连续训练比较。在这三组实验中，两个队列分别处理 131 和 1057 个
token 的提示词，各采样两个回答。
短请求完成后，空闲卡仍要为长请求提供专家。各组实验均在更新后收集完整 HP 快照，
清空旧前缀、重载并重新采样。它们使用设备侧 Engram，完整 16 卡配方仍需验收。
另有 [`PagedSparseMLA.full`](../ops/attention/paged_sparse_mla.py) 将整段 KV 临时整理为顺序页做**无梯度**打分。

## 6. 正式 Trainer 如何更新已捕获的图

[SyncTrainer](../../trainer/sync.py)使用两个训练 rank 和两个推理 rank。
[双卡共卡配方](../../../examples/gsm8k/configs/deepseek_v41_unified_2npu.yaml)让训练与推理进程轮流使用同一对设备。
采样期间训练状态卸载到 CPU。训练前 vLLM 休眠，保留权重备份并释放 KV 池，Trainer 再恢复训练分片和优化器。
更新后只唤醒推理权重。每个训练 rank 通过 IPC 把参数桶交给同卡 worker。
分卡配方则直接通过 HCCL 发送到另一对设备。两种部署共用 HP 的参数布局和版本检查。

以一层的 16 个专家为例，
训练侧先将分片还原为 HP 的分组投影，桶中的名称仍是 `mlp.experts.gate_up_proj` 和
`mlp.experts.down_proj`。推理 rank 0 从桶里取专家 0 至 7，rank 1 取专家 8 至 15。
[映射器](../../weight_sync/model_adapter.py)保留整个投影和 HP 参数名。对原生 vLLM 的逐专家拆分和改名仍在原路径使用。
本轮使用 full_gather，两个 worker 都接收完整的专家投影，按归属截取后才落入本地权重，传输量还有优化空间。

[发布流程](../../weight_sync/transfer.py)先暂停服务，清除旧前缀，然后开始新版本。每次只在接收缓冲里保留一个桶。
[模型](../models/deepseek_v41/rollout.py)检查参数名、形状和类型，将当前桶写到已捕获的地址。
每个 worker 保留已接收参数的名称，收齐后刷新专家派生布局并清除 Engram 历史，向 Trainer 报告已提交的版本。
共卡时还要等传输缓冲释放、训练状态再次卸载，再唤醒 KV、清除旧前缀并复核版本。
只有所有 worker 返回同一目标版本才恢复采样。失败时保持暂停，不能把已经部分覆盖的参数当成上一版继续使用。

[四卡 GSM8K 配方](../../../examples/gsm8k/configs/deepseek_v41_unified_4npu.yaml)和
[真实损失入口审计](../../../tests/st/_deepseek_v41_sync.py)将上述链路串起来。随机初始化模型可能整组都得零分。
这时 GRPO 优势和梯度也会是零，仍能验证发布协议和分数，但无法验证更新后的参数真的改变了计算。
为此另用合成奖励验证连续五次非零更新，检查两卡的 Query 投影、专家下投影及输出层转成 BF16 后均发生变化。
五次采样共 960 个动作，R、O、T 逐位相同。合成奖励不计入任务正确率。
在另一次 32 步 GSM8K 规则奖励实验中，第 17 和 28 步得到非零梯度。这两次发布后仍能逐位对齐，整轮共核对 6144 个动作。

双卡共卡实验沿用同一审计入口。MC2 推理在 32 步 GSM8K 规则奖励下核对了 6144 个动作，
4 步有非零梯度。另一次合成奖励运行中，连续 5 步均有非零更新，核对了 960 个动作。
两次运行的 R、O、T 均逐位相同。每次发布的 10 个桶均通过 IPC 确认并释放。
两个 worker 各自在启动时捕获完整 Decode 图，更新时无需重新捕获。

### 八卡共卡时，为什么训练 DP2 可以对应推理 DP8

[八卡配方](../../../examples/gsm8k/configs/deepseek_v41_unified_8npu.yaml)中，训练侧把 8 张卡分成两个 CP 组。
每组的 4 张卡处理同一个提示组，沿序列维度分工。由组内一个 rank 提交生成请求，再把结果广播给组内其他 rank。
推理侧由 vLLM 将请求分配到 8 个独立队列，每个队列持有完整的请求历史，EP8 跨队列共享路由专家。
例如每个提示生成 8 条回答，训练侧每步仍然只有 16 条回答。重算和训练都按 HP 的连续序列区间执行，
审计时只收集分片的标量分数，每个 CP 组统计一次。

训练侧 VP8 决定 Engram 表的行归属。同一组物理卡还可以承担 EP8，二者分别切分表和专家。
统一推理的[分片入口](../models/deepseek_v41/moe.py)只切分专家。
共卡和分卡的单机示例都选用 `model.engram_storage: shared_host`。训练、推理只存一份主机查表数据。

### 同一张 CPU 表，两种读取方式

[Trainer](../../trainer/build.py) 在创建模型之前，由 rank 0 将每层的 BF16 表从初始 checkpoint 分块写入本机共享内存。
[存储管理](../models/deepseek_v41/shared_engram.py)记录形状、文件身份、内容和哈希布局摘要。
训练进程和稍后启动的推理 worker 各自映射同一文件，映射的虚拟地址可以不同。
模型还在 meta 设备上时就将表移出普通参数集合。这样，首次加载和每轮共卡切换都无需在 NPU 上还原整表。

| 环节 | 训练 | 推理 |
| --- | --- | --- |
| 行号的来源 | HP 用 CP 左侧上下文与当前样本计算哈希 | 从分页历史还原每个请求的窗口，再调用同一套 HP 哈希 |
| 如何读表 | 对行号去重，HP `vocab_lookup` 路由给 VP owner。CPU 按行索引，只返回命中向量，再还原重复位置 | 各 worker 通过 CANN 注册共享页，由 vLLM-Ascend 的 UVA kernel 直接读取本地请求的行 |
| 有无跨卡查表通信 | VP>1 时通过 HP 交换请求和结果 | TP1 下各 DP 队列直接查表，无额外 Engram 集合通信 |

[读取适配](../models/deepseek_v41/host_lookup.py)只改变查表和存储边界，保留 HP 的 WKV、归一化和门控。
按 token 和哈希头的原始顺序还原 BF16 行是两边的数值约定。共享的是表内容，每个请求的 token 历史仍由各自的调度器维护。

### 冻结 Engram 后，哪些内容随策略更新

[统一 RL 配方](../models/deepseek_v41/engram.py)在 HP 构建并行布局前冻结每个 Engram 层的查表权重。
相同的 n-gram 仍会查到相同的向量。模型通过投影和归一化学习如何把这些向量融入当前隐状态。

| 内容 | 训练时 | 发布和唤醒时 |
| --- | --- | --- |
| `engram.embed.weight` | 按 VP 分行查表，无梯度和优化器状态 | 仅从初始 checkpoint 加载，在分桶前排除，跳过这张表的聚合与传输 |
| `engram.wkv.weight`、`q_weight`、`k_weight` | 正常反向和更新 | 每轮必须收齐，原地写回图引用的地址 |
| 请求的 token 历史 | 由当前样本计算 | 按请求维护，换版本时清空，避免旧前缀影响新请求 |

普通词嵌入 `model.embed_tokens.weight` 继续训练和发布。续训检查点用摘要绑定原始表与哈希资产，
恢复时检查两者是否一致。最终 HF 导出时再将完整 CPU 表加回模型权重。
共享主机模式下 `dp_shard_size` 只作用于 HP 管理的参数，整张查表权重无需 FSDP 聚合，也不随优化器卸载。

### Level 2 休眠时哪些数据需要保留

Level 2 会丢弃 vLLM 权重池中的数据。共享表在 CPU 上跨轮存活，设备图引用的是分块地址数组。
[推理模型](../models/deepseek_v41/rollout.py)首次预热时完成注册，并在可丢弃的池外创建这份数组。
回放固定形状的 Decode 图时，行号可以变化，地址数组保持不动。唤醒后先发布全部可变权重，再恢复 KV 池。
服务退出时释放各自的映射，Trainer 在服务关闭后清理本次作业的共享文件。

vLLM-Ascend 仍会复制模型通过 `named_buffers()` 暴露的缓冲区。
仅凭权重名字无法恢复图里引用的其他常量。例如 DP 掩码依赖固定行号，MegaMHC 依赖每个图规格的任务描述符。
如果这些常量在模型加载期间创建，唤醒后地址还在，内容却可能丢失。

因此[行号](../models/deepseek_v41/moe.py)在首次准备批次时创建，
[MegaMHC 计划](../models/deepseek_v41/attention.py)随 Engram 历史页在整图捕获前准备。
两者都在可丢弃的权重池之外，跨版本复用。动态有效行掩码在每一步重新写入。
该路径使用 `FULL_DECODE_ONLY`，休眠等级不改变训练和推理的 TorchNPU Level 3 数值策略。

在 910B4 八卡裁剪模型的 MC2 休眠对照中，Level 1 每个 worker 备份 176 MiB 权重池，
Level 2 的权重池备份为 0，仍有 3,928 字节的注册缓冲区备份。训练状态卸载另占主机内存。

使用共享表后，在相同八卡配置下复测 Level 2。初始 checkpoint 有 106 个张量，
其中一张 96 × 8 的表由 Trainer 单独加载，HP 加载其余 105 个。每轮只发布这 105 个条目。
在进程映射中检查到 8 个训练进程与 8 个推理进程的文件设备号和 inode 相同。
相比已冻结的设备表，每次训练卸载或恢复均少搬运 3,072 字节的 FP32 主权重。
八个 worker 各唤醒五次，逐次比对 1,536 字节的 BF16 表和初始文件，内容和地址均保持稳定。
五轮非零更新共核对 960 个有效动作，采样、旧策略重算和训练分数逐位相同。

## 7. 分页 Indexer 如何避免全池复制

vLLM 把长程 KV 和 Index K 放在同一个物理页中。以 C2 为例，每页的 Index K 是 64 行、每行 128 个
BF16 元素。它占 8192 个元素，相邻两页的 Index K 起点却相距 65536 个元素。
[分页 Indexer](../ops/attention/paged_indexer.py)把原始视图和页表送进 HP 的 LightningIndexerV2 入口。

CANN 9.2.1 的 910B 专用定义要求先将 K 连续化。旧 Arch22 内核用紧凑页长乘以物理页号寻址，
所以这次转换让地址正确，代价是**每次选键都复制整个预分配池**。91,179 页的 C2 池每次要复制约
1.39 GiB，即使请求只用到几页。直接删除转换会读到其他缓存数据。

[页距补丁](../patches/ops-transformer/arch22/lightning_indexer_v2/key-stride.patch)同时修改两处。
Host 允许 K 保留第零维的跨页步长，已有 tiling 将实际步长传给内核。
Arch22 在搬运每个有效页时按下式寻址，所有偏移以 BF16 元素为单位。

```text
K 地址 = 首个 Index K 的地址 + 物理页号 × K.stride(0) + 页内行号 × 128
```

视图的起始偏移已经包含在首地址中。物理页号来自 vLLM 的原始页表，TopK 比较与输出仍用请求内逻辑编号。
C1 的页距是 82048 个元素，包含额外的占位区，不能按 16384 个元素的紧凑页长整除。
直接使用步长可同时覆盖 C1 和 C2，无需改变缓存分配、写入、前缀复用和图回放时的页表更新。

在 910B4 上固定两个 Query，重排物理页并访问池的首尾页。C1 的 40,960 页和 C2 的 91,179 页
两组中，算子调用的额外峰值分配分别从 1356 和 1501 MiB 降至约 76 MiB，选出的逻辑位置逐位相同。
[构建及部署说明](../patches/README.md#910b-分页-lightning-indexer)列出所需的 Host 和设备端组件。

[运行配方与环境要求](../models/deepseek_v41/README.md) · [补丁版本和构建组合](../patches/README.md) · [统一执行目录](../README.md)
