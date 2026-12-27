# 在 A3 上验证 256 token 的严格训推一致性

本次变更基于 `34d4720`。历史两步实测快照为 `105ac4e`，每步 32 题。当前分支的严格长回答入口每步使用 128 题。沿用[两步基线的私有环境与输入](ds41_16n_0diff.zh.md#运行前准备)，另需开发 Pod 以只读方式将管理机仓库挂到 `/repo`，供离线复核。

| 入口 | 训练样本 | 比较范围 |
| --- | --- | --- |
| `--vllm` | 每步 32 题 × 8，短答上限 12 | 两步逐位验收 |
| `--vllm --strict256` | 每步 128 题 × 8，解题上限 256 | 两步或十步逐位验收 |
| 原有 `scripts/ds41_batch4.sh epoch` | 每步 128 题 × 8，共 50 步 | 原生 vLLM-Ascend，统计训推偏差 |

## 复跑历史 32 题基线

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

## 每步 128 题，连续两步或十步

在管理机仓库根目录获取快照并记录提交号。预检时确认出现 `128 questions x 8 = 1024 responses`。旧版 `7b8d04b` 仍使用每步 32 题。两步预检及运行时将末尾的 `10` 换成 `2`。

```bash
git fetch origin ds41-strict256 &&
  REV=$(git rev-parse FETCH_HEAD) && echo "$REV" &&
  P=$(mktemp -d results/strict-XXXXXX) &&
  (set -o pipefail; git archive "$REV" | tar -x -C "$P") &&
  bash "$P/scripts/ds41_strict256.sh" train-check 10
```

确认预检和资源授权后，在 tmux 内运行一次 `bash "$P/scripts/ds41_strict256.sh" train 10`。十步从初始权重开始，复用原生训练前十批的题目分组与种子。每个 rank 顺序生成四条回答。四个微批共用同一策略版本，按全部有效 token 数归一化，累计四次反向后进行一次全局位差检查。只有检查通过才更新和发布一次。整批没有混合奖励时会停止，避免跳过原定题目。十步应有 11 次发布、1,280 道不同题目和 10,240 条训练回答。监视超时为 420 分钟，清理与离线审计可能需要额外时间。

十步任务只在初始版本和第十次更新发布后评测，各用同一组 500 道独立测试题和固定种子，每题生成一条回答。每次评测执行两轮，每轮 256 个进程同步采样。最后 12 个填充位置不参与统计。评测只做推理和奖励复算。逐 token 训推位差覆盖训练回答，发布后另对训练提示的首动作复核。

在普通 SSH 窗口用 `tmux new-session -s ds41ten128` 建立会话后再运行上面的命令。看到作业进度后，按 Ctrl+B，松开再按小写 d。用 `tmux ls` 确认会话仍在且没有 attached 标记，就可以断开 SSH。重连同一台管理机后用 `tmux capture-pane -pt ds41ten128 -S -40` 查看进度。不要重复提交。

在 `results/<作业名>/` 下查看 `report.html` 中的 18 张图、`metrics.json`、`metrics.csv` 和 `test_rewards.csv`。测试回答按 `test-{0,10}-rank-*.json` 保存。首次评测和每个完整更新后刷新阶段报告，训练表从第一个完整步骤开始写入。若启动终端异常退出且作业已停止，可用 `python -B "$D/ds41_report.py" "$D" --interrupted` 从该作业目录重建已完成部分，其中 `D` 为结果目录。此次不保存模型和优化器检查点。

完整十步结束并回收后，脚本在已有开发 Pod 上用 Matplotlib 绘图，将 18 张图保存到结果目录下的 `plots.zip` 和 `plots/`。训练曲线保留逐步数据，MA5 从第 5 步开始，取当前和前四步的平均值。测试曲线用直线连接两个实测点。若开发 Pod 不可用，可在有 Matplotlib 的环境运行以下命令重新导出，变量 `D` 指向完整结果目录。

```bash
python -B scripts/ds41_strict_plots.py render "$D/metrics.json" > "$D/plots.zip" &&
  python -B scripts/ds41_strict_plots.py unpack "$D"
```

新格式使用 `step-*-lane-*-rank-*.json`。检查每步四个微批、三个梯度累积时间以及 1,024 条回答。每个微批按最长提示选择 384 或 512 的宽度，分别卸载 12 或 40 层激活。512 宽度允许最多 256 token 的提示。各 EP 进程在长提示预填充时执行相同次数的通信。

## 历史两步基线验收

- 每个 rank 上 vLLM 使用独立 HP 推理副本。推理保留 384 宽的注意力，只计算新位置的 MoE 前馈，按行复用未变化的冻结 Engram 查表结果。每次新请求和每次重新发布都丢弃历史前缀。这里没有开启注意力 KV Cache。
- 提示使用 Miles 对话格式和分步解题指令，筛选不超过 128 token 的题目。各 EP 同行执行固定次数的生成。奖励、训练和审计只保留到第一个 EOS，含 EOS。区分自然结束和达到上限仍无 EOS 的回答。未测试 512 宽输入。
- 分别读取两条 `FLASH 0diff` 的 `tokens`、`bitdiff` 和 `nonfinite`。比较的是相同上下文下实际采样动作的 FP32 LogP。任意位差或非有限值导致失败。检查两次更新的 dense 和 expert 变化、每次发布的 964 个张量及更新后的首动作位差。最终版本仅复核首动作。
- 验收包括 `No matching Pods remain`、两次离线逐动作检查、64 题和 512 个奖励复算。记录位于 `results/<作业名>/steps.json` 和 `step-*-rank-*.json`。未保存训练权重。审计失败时先检查现有目录，不要重复提交作业。

## 性能口径

`rollout_s` 包含生成、解码和奖励汇总。`step_s` 计入推理副本释放、前反向、优化器、重新发布和首动作检查，不含作业启动。各步生成吞吐按有效动作数除以该步 `rollout_s` 计算。历史基线每个 rank 每步一个请求，当前长回答模式每个 rank 每步四个请求。估时应分别计入每个微批的计算和每次更新的固定开销。
