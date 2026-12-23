# 算子补丁

补丁按 `上游源码树/架构/算子` 存放。同一个算子在不同源码树中的接口可能不同。
[组合清单](__init__.py)记录每个独立构建使用的基准版本、文件和应用顺序。
Hyper-RL 的 Python 导入、模型构造及 worker 启动都不会应用补丁。

## 选择构建组合

| 组合 | 施加位置及版本 | 选择条件 | 补丁 |
| --- | --- | --- | --- |
| `train-explicit` | ops-transformer `0b080751` | HP 连续 KV，推理显式 SWA 索引 | [CSA 和单 Query SWA](ops-transformer/arch22/sparse_flash_mla/smla-level3.patch) |
| `train-aligned` | ops-transformer `0b080751` | HP 连续 KV，保留多 Query SWA | [仅修 CSA](ops-transformer/arch22/sparse_flash_mla/csa-only.patch) |
| `paged-explicit` | vLLM-Ascend `c09d3e20b` | 分页 Attention，显式 SWA | [CSA 分核](vllm-ascend/arch22/sparse_flash_mla/csa-metadata.patch)、[KV 顺序](vllm-ascend/arch22/sparse_flash_mla/ordered-kv.patch) |
| `paged-aligned` | vLLM-Ascend `c09d3e20b` | 分页 Attention，多 Query SWA | 在上行基础上增加 [Query 对齐](vllm-ascend/arch22/sparse_flash_mla/aligned-swa.patch) |
| `indexer` | CANN 9.2.1 内置 OPP 的 `op_impl/ai_core/tbe` | 可选 CANN Indexer | [TopK 同分选键](cann-opp/arch22/lightning_indexer_v2/indexer-topk.patch) |
| `mega-moe` | ops-transformer `0b080751` | 可选 CANN MegaMoE | [仅 BF16 关闭 ShuffleK](ops-transformer/arch22/mega_moe/disable-shufflek-bf16.patch) |

在 [DS4.1 配方](../models/deepseek_v41/README.md)里，`swa_backend` 决定一起使用的
`train-*` 和 `paged-*` 后缀。每份源码从干净副本开始，同角色的两个方案互斥。
`indexer_backend="native"` 不需要 Indexer 补丁，`moe_backend="mc2"` 不需要 MegaMoE 补丁。
训练侧和推理侧的 ops-transformer 包应独立构建。MegaMoE 构建物还需通过
[内核和 Host 库校验](../ops/moe/cann_megamoe.py)。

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
