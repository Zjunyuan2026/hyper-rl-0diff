# DeepSeek-V4.1-Flash 在 A3 上复跑两步 GRPO

这份指南适用于已准备好私有镜像、算子和共享文件系统的 A3 集群。目标是在 16 台机器上完成两次真实更新，验证 HP 与 vLLM 之间的权重同步及逐 token LogP 一致性。**只检查旧结果时，直接跳到[离线验收](#离线验收)，无需申请训练节点。**

| 固定项 | 基线 |
| --- | --- |
| Git 标签 | `ds41-flash-16n-0diff-v1` |
| 实机提交 | `9a54a3b9d9fb9c60d5ffb5eaf66053a4cd200c12` |
| 启动入口 | [ds41_16n.py](../ds41_16n.py) 的 `train --vllm`。省略 `--vllm` 会运行共享 HP 权重的另一条路径 |
| 模型 | DeepSeek-V4.1-Flash-BF16-Miles，40 层，每层 384 个路由专家，保留原始维度和词表 |
| 训练 | GSM8K，每步 32 题，每题 8 条回答，最多 12 个新 token，输出 `#### NUMBER` |
| 验收范围 | 两步短回答、三次发布、有效动作的 FP32 LogP 逐位一致。保留日志和审计记录，不保存更新后的模型或优化器检查点 |

## 运行前准备

在 **A3 管理机的 Bash** 中运行。下列路径按已验证的相对布局给出。先进入仓库根目录。模板、私有算子、模型、数据和元数据需要单独保留，Git 标签只固定代码。不要把这些资产、作业清单或回答记录提交到 Git。

- 管理机能运行 `python` 和 `sudo -n kubectl`。集群支持 AscendJob，当前身份有权在所选区域与命名空间创建、查询和删除本次作业。需同时满足 16 台的 NPU、CPU、内存和调度约束。
- `configs/hyper_rl_0diff.json` 是已有的单 Master 模板，含命名空间、节点选择器和一个训练容器。每台 8 卡、16 Die，`huawei.com/Ascend910` 的 requests 和 limits 都为 16。所有节点以相同绝对路径访问共享仓库、模型和数据。模板将仓库根目录以可写 hostPath 挂入容器，原环境为 `/home/rl`。
- 模板的 `/dev/shm` 使用可写的内存型 emptyDir。启动器设为 600 GiB，并把模型、数据单独只读挂到 `/inputs/model` 和 `/inputs/data`。每台还需要容纳 CPU 侧 AdamW 状态和卸载的激活，原环境的容器内存上限为 1500 GiB。
- 已验证环境使用 A3、CANN 9.2.1、Python 3.12、Torch 2.10、torch_npu 2.10.0.post7、vLLM 0.30.0 及匹配的 vLLM Ascend。保留原镜像及其摘要。`.validation/` 下需要 `hp_5d16466e`、`hyper_multicore_0.5.0`、`train_smla_v1`、`vllm_ascend_csa_v2`、`indexer_topk_v1`。保留 OPP 符号链接及目标目录。容器会执行[静态检查](../scripts/ds41_preflight.py)，训练入口会加载[专用环境](../scripts/ds41_hp_env.sh)。
- 模型目录包含 `config.json`、`tokenizer.json`、`tokenizer_config.json`、`model.safetensors.index.json` 及索引引用的全部分片。基线索引覆盖 44 个分片、46,968 个键。数据目录包含 `train.parquet` 和 `test.parquet`，训练集使用 `question`、`answer` 两列。

## 固定代码和输入

建议将本页保留在浏览器中。标签指向实机跑过的原提交，文档随后才加入 main。不要在其他任务仍从这个目录加载代码时切换版本。下面的检查只允许工作区内的已跟踪文件保持干净。

```bash
BASE=ds41-flash-16n-0diff-v1
SHA=9a54a3b9d9fb9c60d5ffb5eaf66053a4cd200c12
git fetch origin "refs/tags/$BASE:refs/tags/$BASE" &&
  test "$(git rev-parse "$BASE^{commit}")" = "$SHA" &&
  git diff --quiet HEAD -- &&
  git switch --detach "$SHA" &&
  git log -1 --oneline
```

确认显示 `9a54a3b`。以下变量及函数在同一终端中使用。`ZONE` 改成获准使用的区域。`META` 改成已有元数据目录，或按下一节生成。目录必须在仓库内，并对所有训练容器可读。

```bash
TEMPLATE=configs/hyper_rl_0diff.json
MODEL=../models/DeepSeek/DeepSeek-V4.1-Flash-BF16-Miles
DATA=../dataset/gsm8k-6400-500
ZONE=production
META=results/flash-meta-KyPa0O
```

### 重建缺失的元数据

已有完整且与输入匹配的 `META` 时跳过。缺失时先把 `ASSET` 指向同一模型的原版 `engram_released.json`，包含原始 token 映射及哈希参数。不要用随机表替代。以下命令新建目录，仅读取分片头并复制必要的小文件，不改原始权重。

```bash
ASSET=/path/to/engram_released.json
python - "$MODEL" "$DATA" "$ASSET" <<'PY'
import json, pathlib, shutil, struct, sys, tempfile
model, data, asset = map(pathlib.Path, sys.argv[1:])
index = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
headers = {}
for name in sorted(set(index.values())):
    with (model / name).open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        if not 0 < size <= 100_000_000:
            raise ValueError(name)
        header = json.loads(stream.read(size))
    headers.update({k: v for k, v in header.items() if index.get(k) == name})
if headers.keys() != index.keys():
    raise ValueError("Index and shard headers disagree")
pathlib.Path("results").mkdir(exist_ok=True)
out = pathlib.Path(tempfile.mkdtemp(prefix="flash-meta-", dir="results"))
for file in ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json"):
    shutil.copyfile(model / file, out / file)
shutil.copyfile(data / "train.parquet", out / "train.parquet")
shutil.copyfile(asset, out / "engram_released.json")
(out / "headers.json").write_text(json.dumps(headers))
print("META=" + str(out), "keys", len(headers))
PY
```

把输出中的 `META=目录` 单独复制到当前终端执行。容器若使用不同的账号，请按集群权限规则赋予该目录的读取和遍历权限。

## 预检和启动

建议在 `tmux` 中完成版本选择、变量设置和启动。启动器在监控期间需要持续可用的 `sudo -n kubectl` 权限。先执行以下命令，只创建本地检查目录并做服务端 dry run。

```bash
ds41_baseline() {
  case "$1" in
    train-check|train) ;;
    *) return 2 ;;
  esac
  test "$(git rev-parse HEAD)" = "$SHA" &&
    git diff --quiet HEAD -- &&
    sudo -v &&
    python -u ds41_16n.py "$1" --vllm --template "$TEMPLATE" --zone "$ZONE" \
      --model "$MODEL" --data "$DATA" --meta "$META" --minutes 30
}
ds41_baseline train-check
```

确认 `HP + independent vLLM`、只读输入挂载、`600Gi` 和 `created (server dry run)`。这一步不能验证调度、容器权限、HCCL 或设备算子。**预检成功后，只执行一次下行提交训练。**

```bash
ds41_baseline train
```

保留这个终端。正式提交也会先显示 dry run，随后打印 `Emergency cleanup` 和实时状态。记下正式任务的 `ds41-grpo-…` 名称和命名空间，预检目录与正式任务名称不同。30 分钟上限包含调度、缓存和训练，清理另计。需要更长窗口时在提交前按资源预算调整 `--minutes`。按 Ctrl+C 会触发清理。

## 监控

在第二个管理机窗口进入同一仓库，填写正式任务名和命名空间。不要按目录修改时间猜测任务名。下列查询可以重复执行。

```bash
J=ds41-grpo-替换为正式任务后缀
NS=替换为模板命名空间
D="results/$J"
L="$D/runs/probe"
sudo kubectl get ascendjob,pod -n "$NS" -l "ds41-probe=$J"
tail -5 "$D/start-0.log"
grep 'FLASH ' "$L/node0.log" | tail -15
grep -hE '^DIFF |OutOfMemoryError|NPU out of memory|^\[rank[0-9]+\]: .*Error:' "$L"/node*.log | head -5
```

训练进程启动前还没有 `node0.log`。先看 `Running 16 Pending 0 Staged 16`，再看 `FLASH HCCL 256 128 2` 和 `FLASH loading` 中的 `"engine": "vllm"`。每轮依次检查以下事件。

| 日志 | 判断依据 |
| --- | --- |
| `published` | 初始版本 0 及两次更新后的版本 1、2，每次 256 个 rank、每 rank 964 个张量 |
| `vllm_rollout`、`rewards` | 第二轮应使用版本 1。批内至少一组奖励不同才更新，最多尝试 4 批 |
| `vllm_released` | 到这里已释放推理副本。`max_extra_gib` 是所有 rank 相对训练模型常驻显存的最大增量，超过 6 GiB 会停止 |
| `0diff`、`optimizer` | 所有有效动作的 `bitdiff` 和 `nonfinite` 均为 0。进入优化器后仍要等新版本发布 |
| `step_complete` | 两步的梯度范数、`changed_dense`、`changed_expert`、`changed_first_action` 都大于 0，`post_publish_bitdiff=0` |
| `FLASH PASS`、`PASS 16 nodes / 256 ranks` | 等全部进程退出并生成 `pass` 文件后，再做离线验收 |

## 离线验收

在仓库根目录操作。回看旧结果时，先设置 `D=results/正式任务名` 和 `META=results/对应的元数据目录名`。可从 `$D/probe.json` 的 `metadata` 字段核对容器中使用的路径。第一条审计仅需 Python 标准库。第二条还需要 PyArrow 和 tokenizers，会用原始题目和已保存的回答重新判奖。

```bash
python -B scripts/ds41_audit.py "$D"
python -B scripts/ds41_audit.py "$D" --meta "$META"
```

如果管理机缺少依赖，可改在已有且能读取同一仓库的环境中执行第二条。以下例子假设 `D` 和 `META` 都是仓库相对路径，已有容器把仓库挂在 `/repo`。

```bash
POD_NS=替换为已有验证容器的命名空间
POD=替换为已有验证容器所在的Pod名
sudo kubectl exec -n "$POD_NS" "$POD" -- python -B /repo/scripts/ds41_audit.py "/repo/$D" --meta "/repo/$META"
```

完整验收须同时看到以下标记，并确认两行 `Step` 都显示 `ranks=256` 和 `BitDiff=0`。判对数量和吞吐不作为一致性门槛。

```text
PASS HP -> vLLM versions 0, 1, 2 on 256 ranks, 964 tensors/rank, both post-update BitDiff=0
PASS 64 GSM8K prompts and 512 recomputed rewards
PASS HP two-step action and update records
```

保留整个 `D`，特别是 `probe.json`、`steps.json`、`step-*-rank-*.json`、`rank-*.ok`、`pass` 和 `runs/probe/node0.log`。审计从保存的两组 LogP 重算位差，从日志复核发布顺序。权重数据的逐位比较在发布时执行，无法仅凭日志重建更新后的模型。

## 清理与排错

启动器正常退出、捕获中断或检测到失败时，会核对任务 UID 并尝试删除作业。确认第一窗口出现 `No matching Pods remain`，再查本次标签，预期没有资源。

```bash
sudo kubectl get ascendjob,pod -n "$NS" -l "ds41-probe=$J"
```

若管理机异常断开、sudo 失效或自动清理失败，先核对正式任务名、命名空间、标签和创建时间。仅在确认需要终止该任务时使用第一窗口打印的 `Emergency cleanup` 命令，然后重复上述查询。避免删除已有的验证 Pod。全部进程结束后，原来使用 main 分支的工作区可执行 `git switch main`。

| 现象 | 处理 |
| --- | --- |
| `Pending` 或 `ImagePullBackOff` | 查看 `sudo kubectl describe pod -n "$NS" POD名` 的 Events，核对镜像、节点条件和拉取权限。不要同时重复提交 |
| `Staged` 长时间不动 | 检查各节点 `start-*.log` 的 `Stage`、`Staged`、`STAGED`，以及共享目录、内存和文件权限。管理机读不到 OPP 时要在实际容器内核查 |
| `Tokenizer not available` | 使用 token ID 输入时可能出现预热警告。检查后续是否出现 `published`、`vllm_rollout` 和 `rewards`，并排查真正的异常栈 |
| `cmp_ratio` 参数错误 | 核对 `ds41_hp_env.sh`、训练 OPP 和 `ds41_vrun.py` 里先预热连续注意力再加载 vLLM 的顺序 |
| 反向 OOM | 对比 `starting_vllm` 与 `vllm_released` 的 `allocated_gib`，检查 `max_extra_gib`。确认使用固定提交中的 `_drop`，它会显式释放推理参数存储 |
| 出现 `DIFF` 或发布失败 | 保留首个异常、rank、token 位置、模型版本及日志。不要替换采样 LogP、放宽阈值或用共享 HP 路径代替验收 |

## 实现范围

- [推理副本与发布](../ds41_vengine.py)使用同进程、同 Die 的独立参数存储。vLLM 负责调度和采样，每个 rank 的 TP 为 1。自定义 HP 前向通过 HCCL 运行跨 8 台的 EP128，每层本地 3 个路由专家，共两组。没有统一跨节点的 vLLM 调度器。
- [短回答训练](../ds41_vtrain.py)固定输入宽度 128，只选择提示长度不超过 116 个 token 的题目。推理每步重算前缀，关闭 KV Cache。为保持 EP 调用次数相同，各 rank 生成 12 个 token，计分及 LogP 验收到首个 EOS 为止，包含该 EOS。未覆盖原生分页 KV Cache 或长上下文。短序列配置关闭分层候选池。
- [权重加载](../ds41_storage.py)保留 BF16 专家及部分 FP32 参数。第 1、14 层的冻结 Engram 表以 MXFP8 存于每台机器的 `/dev/shm/<任务名>`，每台约 188.83 GiB，16 个 rank 及训推双方共享只读映射。CPU 按行解码为 BF16，再传回 NPU。冻结表不参与发布，路由偏置也不做梯度更新。
- [分片 AdamW](../ds41_update.py)在 CPU 上维护 FP32 主权重及动量。每步先释放推理副本，再反向和更新，随后按本地分片重建副本、复制并逐位核对参数。更新后每个 rank 另取一次首动作做训推比对，第二轮采样使用更新后的版本 1。
