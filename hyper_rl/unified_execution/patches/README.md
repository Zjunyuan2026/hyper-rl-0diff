# 算子与运行时补丁

补丁按 `上游源码树/架构/算子` 存放。同一个算子在不同源码树中的接口可能不同。
[组合清单](__init__.py)记录每个独立构建使用的基准版本、文件和应用顺序。
Hyper-RL 的 Python 导入、模型构造及 worker 启动都不会应用补丁。

## 选择构建组合

| 组合 | 施加位置及版本 | 选择条件 | 补丁 |
| --- | --- | --- | --- |
| `vllm-shutdown` | vLLM `ced6857a` | 多 API 进程正常停服时的可选修复 | [先取消空闲消费者](vllm/runtime/idle-shutdown.patch) |
| `train-explicit` | ops-transformer `0b080751` | HP 连续 KV，推理显式 SWA 索引 | [CSA 和单 Query SWA](ops-transformer/arch22/sparse_flash_mla/smla-level3.patch) |
| `train-paged` | ops-transformer `0b080751` | 实验性共进程 HP 连续 KV 和原生 vLLM 分页 CSA | 在上一行基础上增加[分页 CSA 分核](ops-transformer/arch22/sparse_flash_mla/paged-csa-metadata.patch) |
| `train-aligned` | ops-transformer `0b080751` | HP 连续 KV，保留多 Query SWA | [仅修 CSA](ops-transformer/arch22/sparse_flash_mla/csa-only.patch) |
| `paged-explicit` | vLLM-Ascend `c09d3e20b` | 分页 Attention，显式 SWA | [CSA 分核](vllm-ascend/arch22/sparse_flash_mla/csa-metadata.patch)、[KV 顺序](vllm-ascend/arch22/sparse_flash_mla/ordered-kv.patch) |
| `paged-aligned` | vLLM-Ascend `c09d3e20b` | 分页 Attention，多 Query SWA | 在上行基础上增加 [Query 对齐](vllm-ascend/arch22/sparse_flash_mla/aligned-swa.patch) |
| `indexer` | CANN 9.2.1 内置 OPP 的 `op_impl/ai_core/tbe` | 可选 CANN Indexer | [TopK 同分选键](cann-opp/arch22/lightning_indexer_v2/indexer-topk.patch) |
| `indexer-stride` | ops-transformer `0b080751` | 910B 分页 BF16 Indexer，和上一行的同分规则一起构建 | [K 页距与 Host 声明](ops-transformer/arch22/lightning_indexer_v2/key-stride.patch) |
| `mega-moe` | ops-transformer `0b080751` | 可选 CANN MegaMoE | [仅 BF16 关闭 ShuffleK](ops-transformer/arch22/mega_moe/disable-shufflek-bf16.patch) |
| `mhc-decode` | Hyper-Multicore `716051ac` | 910B 完整 Decode 图，短行 MegaMHC | [前向调度](hyper-multicore/arch22/mega_mhc/decode-schedule.patch) |

Qwen3 的 V4 补丁由 [Docker 构建流程](../../../docker/README.md#构建-v4-补丁-wheel)管理。
`vllm-shutdown` 只调整没有未完成请求、也不拥有 EngineCore 进程的 API 子进程退出顺序。
队列关闭时产生的结束信号可能先到达仍在等待的消费者，触发 `EngineDeadError`。
补丁先请求取消该消费者，仍保留服务运行期间的异常、未完成请求和拥有引擎时的关闭流程。
不应据此忽略运行期间出现的 `EngineDeadError`。

在 [DS4.1 配方](../models/deepseek_v41/README.md)里，`swa_backend` 决定一起使用的
`train-*` 和 `paged-*` 后缀。每份源码从干净副本开始，同角色的两个方案互斥。
`indexer_backend="native"` 不需要 Indexer 补丁，`moe_backend="mc2"` 不需要 MegaMoE 补丁。
训练侧和推理侧的 ops-transformer 包应独立构建。MegaMoE 构建物还需通过
[内核和 Host 库校验](../ops/moe/cann_megamoe.py)。

## 910B 短行 MegaMHC

补丁只更新 Hyper-Multicore 里生成执行计划的 Python 代码，复用原有设备二进制。
在 Hyper-RL 根目录运行以下命令。`HMC_SOURCE` 指向干净的 Hyper-Multicore 源码副本，
`HMC_WHEEL` 指向该版本构建的原始 wheel。把独立产物放到 `OUT`，与原 wheel 分开。

```bash
set -e
patch=$(python -m hyper_rl.unified_execution.patches mhc-decode --check "$HMC_SOURCE")
work=$(mktemp -d)
mkdir -p "$OUT"
python -m wheel unpack -d "$work" "$HMC_WHEEL"
tree=$(find "$work" -mindepth 1 -maxdepth 1 -type d -name 'hyper_multicore-*')
git -C "$tree" apply --check "$patch"
git -C "$tree" apply "$patch"
python -m wheel pack --build-number 1mhcdecode -d "$OUT" "$tree"
```

在 rollout 镜像中安装新 wheel 并重新捕获图。同版本已经安装时，指定生成的 wheel 路径，
使用 `python -m pip install --no-deps --force-reinstall`。训练镜像可以继续使用原包。
未安装补丁时完整 Decode 图仍可用，初始化会提示使用默认调度。已有补丁但创建计划失败时直接报错。
回退时恢复原 wheel 并重启 worker。适用条件见[完整 Decode 图](../models/deepseek_v41/README.md#完整-decode-图)。

## 910B 分页 Lightning Indexer

仅更新内置 TopK 内核可以保证同分选键，旧版 910B Host 仍会在每次调用时连续化整个 Index K。
分页推理推荐构建独立的 LightningIndexerV2 包，同时包含同分规则、ACLNN、tiling 和设备内核。
在干净的 ops-transformer `0b080751` 源码树和已准备好依赖的 CANN 9.2.1 编译环境中运行。
先从 Hyper-RL 根目录取得补丁路径。`-p4` 去掉 OPP 目录前缀，从而复用同一份 TopK 补丁。

```bash
set -e
topk=$(python -m hyper_rl.unified_execution.patches indexer)
stride=$(python -m hyper_rl.unified_execution.patches indexer-stride --check "$OPS_TRANSFORMER")
cd "$OPS_TRANSFORMER"
git apply --check -p4 --directory=attention "$topk"
git apply -p4 --directory=attention "$topk"
git -c core.whitespace=cr-at-eol apply "$stride"
bash build.sh --pkg --soc=ascend910b --ops=lightning_indexer_v2 -j16
bash build_out/cann-ops-transformer-custom_linux-aarch64.run --quiet --install-path="$LI_INSTALL"
```

`LI_INSTALL` 取独立空目录的绝对路径。启动进程前，将
`$LI_INSTALL/vendors/custom_transformer` 加入 `ASCEND_CUSTOM_OPP_PATH`，保留本角色的 SparseFlashMLA
包及已有依赖。使用 HP 的 `cann_ops_transformer` 扩展时，它会逐个查找这些目录中的 `op_api/lib`。
确保优先命中带步长支持的 LightningIndexerV2。避免覆盖其他同名 vendor 或只升级 Host。
旧 Arch22 内核将页号乘以紧凑页长，若关闭 Host 连续化而沿用旧内核，就会读到别的缓存区域。

启动检查使用非零偏移和跨页间隙验证 C1/C2 选键。旧 Host 先复制再计算也能给出正确结果，
因此还需在真实大池的设备轨迹里检查 LightningIndexerV2 之前是否有全池尺寸的
`aclnnContiguous_SliceAiCore_Slice`。参见[原理与验证](../docs/deepseek_v41.md#7-分页-indexer-如何避免全池复制)。

## 列出和检查

从 Hyper-RL 根目录运行。最后三个命令需要环境变量分别指向对应上游的源码根目录。

```bash
python -m hyper_rl.unified_execution.patches
python -m hyper_rl.unified_execution.patches paged-aligned
python -m hyper_rl.unified_execution.patches train-aligned --check "$OPS_TRANSFORMER"
python -m hyper_rl.unified_execution.patches paged-aligned --check "$VLLM_ASCEND"
python -m hyper_rl.unified_execution.patches indexer --check "$CANN_TBE"
```

[检查工具](__main__.py)先验证目标文件存在，再执行 `git apply --check`。
它只检查补丁上下文。另行确认上游版本、编译产物及实际加载路径。
更新内核后需重新做单算子、跨批次、训练与推理分数的逐位比较。
所有运行时补丁集中在此目录。构建脚本根据组合名取得路径，避免在模型代码中硬编码补丁位置。

Qwen3 使用的 [FlashAttention V4 构建补丁](../../../docker/patches/flash-attn-npu-v4-canonical-rowsum.patch)
随[镜像及 wheel 构建流程](../../../docker/README.md)维护，避免出现两个源文件。
