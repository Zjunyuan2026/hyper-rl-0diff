# Miles 原生 vLLM-Ascend 两步 GRPO 验证

这是实验入口。与 [0diff 基线](ds41_16n_0diff.zh.md) 共用同一份 Miles 权重、元数据、训练算子包和 16 机模板。原生模式允许有限的训练与推理 LogP 数值差异，按 FP32 位模式统计差异，并记录每步耗时。它保留真值判奖和权重发布校验。不要沿用历史任务的 PASS 作为当前任务的结果。

## 2026-12-26 A3 验证记录

| 范围 | 实测结果 |
| --- | --- |
| 修复前的 16 机 Miles 任务 | 256 个 rank 加载了 40 层。日志出现原生模型类和 924 个目标张量。首次预热在 `aclnnHcPre` 失败，未进入 GSM8K 采样，完成 0/2 步。该任务的 AscendJob 和 Pod 已清理。 |
| 提前注册原生算子后的两 Die 探针 | 首次生成通过。重发时发现 `wo_a` 在初次装载后被重新打包。 |
| 提交 `e2d0401` 的两 Die 探针 | 北京时间 02:47 两个进程都报告 `PASS native layout only`，包含标记检查、释放、重发和第二次生成。 |

修复后的 16 机闭环仍待验证。旧版 `--vllm` 的 0diff 结果来自 HP 前向，不能用于验收 `--native`。正式重跑应使用包含上述修复的同一提交，在任务运行期间保持工作树不变。

## 模型与分片

- 每台 16 个 Die。每个 Die 上 HP 训练分片与独立 vLLM 推理分片交替工作。vLLM 使用 TP1 和原生 `AscendDeepseekV41LLMForCausalLM` 的前向、分页注意力和增量解码。该入口对原生引擎做了适配，用进程内的权重加载器、跨机 EP 分发和只读主机查表。没有使用原生 FusedMoE 的分布式调度。
- 每个 EP128 组横跨 8 台，每层每个 rank 容纳 3 个路由专家，共两组。40 层和每层 384 个专家都参与路由。梯度更新同时覆盖稠密参数和被选中的路由专家。原始路由偏置与两张 Engram 表冻结，Engram 的投影可训练。
- 每个 Pod 的 `/dev/shm/<任务名>` 保存压缩权重和 scale，按需读取第 1、14 层的行并解码成 BF16。只读表通过节点内共享内存复用。两侧各自持有可变参数。训练的 FP32 主权重和 AdamW 状态在 CPU，训练过程也会把较大的激活卸载到 CPU。
- 短回答每步 32 道训练题，每题 8 条回答，最多 12 个新 token，EOS 后的填充不参与训练。每组回报完全相同则该组优势为零。全批无混合回报时换题，最多尝试四批。采样前的版本必须等于优化器版本。

## 先验证原生算子和权重布局

在有两颗空闲 Die 的相同 A3 镜像中执行。将 `META` 指向容器内已经准备好的 Miles 元数据目录。

```bash
cd /repo
source scripts/ds41_hp_env.sh && timeout -k 10s 180s torchrun --standalone --nproc-per-node=2 ds41_native.py "$META"
```

探针与正式任务都会在导入 PyTorch 前将镜像中的 vLLM 自定义算子路径追加到训练算子路径之后。这让 CANN 能在首次初始化时发现 A3 的 `HcPre`，同时保留 HP 连续注意力的优先级。环境修改只影响当前进程。如果报 `aclnnHcPre`，检查 `FLASH continuous API ready` 中的路径和 `ascend910_93` 下的内核及配置。

每个探针进程使用合成权重和占位查表，仅执行共享专家分支。初次加载后，vLLM 将 `wo_a` 从 `[8192, 4096]` 按 8 组打包为 `[8, 4096, 1024]`。探针检查非零标记从 `[1025, 7]` 映射到 `[1, 7, 1]`，释放权重后把标记从 1 改成 2，再发布并重新生成。两个进程均输出 `PASS native layout only` 且命令正常退出才算探针通过。它不验证真实 Miles 数值、跨机专家路由或 GRPO 更新。

## 复跑与验证

先按基线文档准备模板、元数据和模型，使用包含 `--native` 的代码版本。在管理机仓库根目录设置 `TEMPLATE`、`ZONE`、`MODEL`、`DATA` 和 `META`。下列时间限制只是资源保护上限。

```bash
args=(--native --template "$TEMPLATE" --zone "$ZONE" --model "$MODEL" --data "$DATA" --meta "$META" --minutes 30)
sudo -v && python -u ds41_16n.py train-check "${args[@]}"
```

确认目标区域、输入挂载和命名空间正确。实际提交会占用 16 个节点，保持提交终端运行直至自动回收。

```bash
sudo -v && python -u ds41_16n.py train "${args[@]}"
```

将 `D` 设为本次命令打印的结果目录。使用同时安装了 PyArrow 和 tokenizers 的环境执行完整检查。

```bash
python -B scripts/ds41_audit.py "$D" --meta "$META"
cat "$D/steps.json"
```

检查原生模型类、初始版本 0、更新后版本 1 和 2、各 rank 的完成标记和 512 条回答。审计应显示 64 道不同原题、512 个复算奖励，以及两步各自的 LogP 差异。检查 `changed_dense`、`changed_expert`、`changed_first_action` 和 `mixed_groups` 均大于零。模型参数更新仅保留到进程退出，结果目录不含续训检查点。

`rollout_s` 包含采样和判奖，`release_rescore_backward_s` 含回收推理权重、重算、反向和记录落盘，`optimizer_s` 包含分片归约、CPU 更新和权重聚合，`publish_check_s` 包含重新发布和首个动作检查。计时取 rank 0 经过同步点的墙钟时间，不能据此单独认定 CPU 卸载是瓶颈。
