# DeepSeek-V4.1 在 Ascend 上的训推一致性设计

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

当前[单机 EP 实现](../models/deepseek_v41/moe.py)让各卡共享调度流，复制稠密层和 Attention，每行 token 只分给一张来源卡发起路由。
即使某张卡没有本地有效行，它仍可能持有其他 token 选中的专家，必须参与通信。
最终 AllGather 的是已经加上共享专家输出的隐藏向量，每个 token 一份，恢复行序后交给下一层。

### 静态图固定哪些量，哪些量仍能变化

[MoE 局部图](../models/deepseek_v41/moe_graph.py)复用 vLLM-Ascend 的 `ACLGraphWrapper`。
加载权重后，每层按若干种输入 token 行数预先捕获。**固定的是输入规格、缓冲地址和算子调用顺序。每次命中的专家、每个专家的工作量和路由权重仍由 NPU 动态计算。**

一次调度若有 3 行有效输入，可以在 MoE 内补齐到 4 行图，回放后只取回前 3 行。补齐行不进入 Attention、KV 缓存或采样。
超出图规格时，使用同一后端直接执行。这样 vLLM 可以继续动态组批，Attention 和 mHC 保持 eager，
只有 MoE 进入局部静态图。发布新权重时先清除旧版本的前缀缓存，再原地刷新参数和派生缓冲，并检查图捕获的地址仍然有效。

## 5. 怎样判断两端已经对齐

最终比较的是**同一版权重、同一批实际采样动作**。保留 vLLM 生成时记录的 logprob，
由独立 HP 模型读入完整序列，使用前一位置的 logits 为每个动作打分，再按 FP32 位模式逐项比较。
仅比较图回放和推理 eager 的输出，无法发现两者相对于训练端共同存在的偏差。

在 910B4 的 BF16 裁剪模型上，已分别验证以下两条链路。

- **Attention。** 独立 HP 训练进程使用连续 KV 和配套反向，vLLM 使用分页 KV。分块 Prefill、混合 Decode 和前缀复用下，70 个采样动作的带梯度前向、评估前向均与推理逐位一致，并检查了反向梯度。这里要求前向逐位一致，反向检查梯度有效性。
- **MoE。** 固定同一份权重和请求，在 EP=2、8 上分别运行 MC2 + HP 和补丁版 CANN MegaMoE。四组的 90 个动作及分数一致，独立 HP 本地 GMM 模型重算也逐位相同。训练侧 EP GMM 与 Hyper-Multicore Push 的对齐另在 MoE 层验证。

上述验证分开覆盖训练与推理的计算边界。仓库内 [`PagedSparseMLA.full`](../ops/attention/paged_sparse_mla.py) 还支持把整段 KV 临时整理为顺序页做**无梯度**打分，
它与 HP 训练侧的连续 KV 反向是两个入口。完整训练配方的 CP、EP、分布式权重发布和 RL 更新尚未作为一条端到端链路验收。

[运行配方与环境要求](../models/deepseek_v41/README.md) · [补丁版本和构建组合](../patches/README.md) · [统一执行目录](../README.md)
