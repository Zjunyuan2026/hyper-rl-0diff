# 在 A3 上验证 256 token 的严格训推一致性

本次变更基于 `34d4720`。以 `105ac4e` 为运行快照。沿用[两步基线的私有环境与输入](ds41_16n_0diff.zh.md#运行前准备)，另需开发 Pod 以只读方式将管理机仓库挂到 `/repo`，供离线复核。

| 入口 | 训练样本 | 比较范围 |
| --- | --- | --- |
| `--vllm` | 每步 32 题 × 8，短答上限 12 | 两步逐位验收 |
| `--vllm --strict256` | 每步 32 题 × 8，解题上限 256 | 两步逐位验收，新分支独立启用 |
| 原有 `scripts/ds41_batch4.sh epoch` | 每步 128 题 × 8，共 50 步 | 原生 vLLM-Ascend，统计训推偏差 |

## 复跑

从管理机仓库根目录执行，保留已有配置和挂载。不需要切换分支。建议使用 tmux 运行。先在独立目录下准备快照并预检。

```bash
git fetch origin ds41-strict256 &&
  git merge-base --is-ancestor 105ac4e FETCH_HEAD &&
  P=$(mktemp -d results/strict-XXXXXX) &&
  (set -o pipefail; git archive 105ac4e | tar -x -C "$P") &&
  bash "$P/scripts/ds41_strict256.sh" train-check
```

可用两颗开发 Die 运行四层 EP2 小模型。先对同一个提示和种子比较两种路径的 16 个动作与原始 LogP，再对两个版本分别检查全部 256 个位置。两次之间仅更新小模型输出头。此压力测试保留 EOS 后的位置，以覆盖最长生成形状。

```bash
sudo kubectl exec -n lql zhangjunyuan-hyper-rl-0diff-master-0 -- bash -c '
  cd "$1" && export PROJECT_ROOT="$PWD" TASK_QUEUE_ENABLE=1 DS41_PAGED_OPP=0 &&
  source scripts/ds41_hp_env.sh &&
  timeout -k 5s 480s torchrun --standalone --nproc-per-node=2 ds41_strict_probe.py
' check "/repo/$P"
```

正式提交会占用 16 台 256 Die。确认有资源和授权后，在保存了 `P` 的同一会话执行一次。脚本检查同类任务，执行服务端预检，最多监视 90 分钟，退出时按 UID 尝试回收并在成功后审计。可用环境变量 `META`、`TEMPLATE`、`MODEL`、`DATA`、`ZONE` 和 `AUDIT_POD` 适配本地部署。

```bash
bash "$P/scripts/ds41_strict256.sh" train
```

## 连续十步

从包含十步扩展的分支获取快照，在同一根目录按以下方式预检。默认仍为两步。

```bash
git fetch origin ds41-strict256 &&
  REV=$(git rev-parse FETCH_HEAD) && echo "$REV" &&
  P=$(mktemp -d results/strict-XXXXXX) &&
  (set -o pipefail; git archive "$REV" | tar -x -C "$P") &&
  bash "$P/scripts/ds41_strict256.sh" train-check 10
```

确认预检和资源授权后，可运行 `bash "$P/scripts/ds41_strict256.sh" train 10`。十步从初始权重开始，每步仍为 32 题 × 8 条回答，最多尝试 12 批来完成 10 次有效更新。审计 0 到 10 的全部 11 次发布、320 道不同题目及 2,560 条进入更新的回答。该模式不额外跑测试集。监视超时为 420 分钟，清理与离线审计可能需要额外时间。

## 如何验收

- 每个 rank 上 vLLM 使用独立 HP 推理副本。推理保留 384 宽的注意力，只计算新位置的 MoE 前馈，按行复用未变化的冻结 Engram 查表结果。每次新请求和每次重新发布都丢弃历史前缀。这里没有开启注意力 KV Cache。
- 提示使用 Miles 对话格式和分步解题指令，筛选不超过 128 token 的题目。各 EP 同行执行固定次数的生成。奖励、训练和审计只保留到第一个 EOS，含 EOS。区分自然结束和达到上限仍无 EOS 的回答。未测试 512 宽输入。
- 分别读取两条 `FLASH 0diff` 的 `tokens`、`bitdiff` 和 `nonfinite`。比较的是相同上下文下实际采样动作的 FP32 LogP。任意位差或非有限值导致失败。检查两次更新的 dense 和 expert 变化、每次发布的 964 个张量及更新后的首动作位差。最终版本仅复核首动作。
- 验收包括 `No matching Pods remain`、两次离线逐动作检查、64 题和 512 个奖励复算。记录位于 `results/<作业名>/steps.json` 和 `step-*-rank-*.json`。未保存训练权重。审计失败时先检查现有目录，不要重复提交作业。

## 性能口径

`rollout_s` 包含生成、解码和奖励汇总。`step_s` 计入推理副本释放、前反向、优化器、重新发布和首动作检查，不含作业启动。各步生成吞吐按有效动作数除以该步 `rollout_s` 计算。每个 rank 每步只有一个请求。相同数据规模的 50 步需要每个 rank 每步生成四条回答，另有六次评测。不能直接把这两步的平均耗时乘以 50。
