# A3 复跑 DS4.1 Flash 的 GSM8K 50 批实验

[复跑脚本](../scripts/ds41_replay.sh)固定使用提交 `34d4720c840e4a5529a8cb9ddf2f7c8ebbff0f6c` 的训练入口。默认 `check` 只预检，`run` 通过预检后申请 16 台 A3。每次从原模型开始，无续训检查点。原生 vLLM-Ascend 与 HyperParallel 分别计算采样动作的 LogP，允许出现数值差异。本实验不保证逐位 0Diff。

## 1. 代码来源

原作业从管理机仓库根目录运行 `git archive` 导出的 `scripts/ds41_batch4.sh epoch`。挂载仓库的 HEAD 当时为 `6a4f205b81b60467ab8d8113dc410c70ac3fb8f7`。作业目录留存的 21 个根目录 `ds41_*.py` 与 `ds41_report.html` 共 22 个文件均与固定提交逐字节一致。复核时两版共用的 `hyper_rl/`、`scripts/ds41_hp_env.sh`、`scripts/ds41_preflight.py`、`ds41_storage.py` 无差异。

脚本检查这些挂载路径的已跟踪文件，将固定提交解包到独立的 `results/batch4-XXXXXX`，从仓库根目录启动。运行期间保持挂载目录不变。新环境建议从 `ds41-batch4-probe` 完整克隆到共享盘，保留上述提交历史。已有共享仓库可以按第 3 节直接提取脚本，无需切换分支。

## 2. 准备环境

管理机使用 Linux、Bash、Git、tar、cmp、tmux 和 Python（参考版本 3.9.9）。需要可持续使用的 `sudo -n kubectl` 权限，能进入同一命名空间的开发 Pod、执行服务端 dry run、创建和回收 AscendJob、查询 Pod。集群需支持跨节点 Ray 和 HCCL。管理机无需安装训练端 Torch。

### 容器和制品

使用获授权的 A3 镜像。原作业清单引用标签 `consistency-v0.30.0-cann9.2.1-a3-with-wheels`。下表来自同标签开发容器，CANN 版本取自镜像标签。原训练 Pod 已回收，未记录它们的实际镜像摘要。两套 vLLM 都是可编辑安装，开发容器中均有跟踪文件改动。仅按上游提交和版本号安装无法还原这些改动。迁移时保留镜像、差异和编译产物，并核对主机驱动、固件与 CANN 的兼容性。

| 组件 | 参考版本 |
| --- | --- |
| Python / CANN | 3.12.16 / 9.2.1 |
| torch / torch_npu | `2.10.0+cpu` / `2.10.0.post7` |
| vLLM | `0.30.0+empty`，`ced6857afa0ea7b2e3f0846a62e1394e90f15607` |
| vLLM-Ascend | `0.30.0`，`c09d3e20b9c45c80b34ae3781440d90904a44023` |
| 其他 | Ray 2.48.0、NumPy 1.26.4、PyArrow 24.0.0、safetensors 0.8.0、tokenizers 0.22.2、Transformers 5.14.1 |

将以下安装目录和软链接目标放到共享仓库的 `.validation/`。镜像、模板、私有包、权重、数据和原始记录均通过内部授权渠道取得，Git 仓库不含完整镜像构建配方。

| 目录 | 内容 |
| --- | --- |
| `hp_5d16466e` | HyperParallel 官方 wheel `1.2.0+g5d16466e` 的安装目录 |
| `hyper_multicore_0.5.0` | Hyper-Multicore 及环境脚本 |
| `train_smla_v1` | 训练扩展的 `python/`、`opp/`、`wheels/` |
| `train_smla_paged` | 分页推理和训练共进程使用的 OPP 与 `metadata.sha256` |
| `vllm_ascend_csa_v2` | CSA 的 `csrc/`、`python/` 和 `opp/` |
| `indexer_topk_v1` | Indexer 生成文件与算子包 |

仅当缺少 `train_smla_paged` 时，在开发容器的固定版本源码根目录，准备好 `train_smla_v1`、CANN 编译工具和含 `0b08075141913daeaf1e856faf7480ed393c8949` 的 ops-transformer 仓库后执行以下命令。构建脚本复制训练 OPP，替换 AICPU 元数据库，拒绝覆盖已有目标。新编译包需按[原生推理验证说明](ds41_native.zh.md)复查解码及 HP 梯度。

```bash
export DS41_ARTIFACTS=/home/rl/.validation
bash scripts/ds41_build_paged.sh /path/to/ops-transformer
```

### 模板、挂载和输入

准备获准的单 Master AscendJob JSON 模板，含 `metadata.namespace`、`nodeSelector.zone`、一个容器，无 initContainers。每台 requests 与 limits 均为 170 CPU、1500 GiB 内存、`huawei.com/Ascend910` 16 个 Die。`/dev/shm` 使用可写的内存型 emptyDir。启动器设置其上限为 600 GiB，生成 1 Master 和 15 Worker，`minAvailable=16`。已生成的多机 `job.json` 不能直接作为模板。

- 共享仓库须在所有节点拥有相同的绝对路径。模板以 hostPath 将仓库挂到 `/home/rl` 读写和 `/repo` 只读。开发 Pod 同样挂载，以便检查私有包并运行 CPU 排程。
- `MODEL` 为 DeepSeek-V4.1-Flash-BF16-Miles 的 44 个分片、索引、配置和分词器所在目录。`DATA` 包含 `train.parquet` 的 6400 题和 `test.parquet` 的 500 题，字段为 `question` 和 `answer`。两个目录均须与可写挂载分离。启动器追加只读挂载 `/inputs/model` 和 `/inputs/data`。
- `META` 位于仓库内，含与模型相同的 `config.json`、`model.safetensors.index.json`、`tokenizer.json`、`tokenizer_config.json`，与数据相同的 `train.parquet`，以及 `headers.json` 和原版 `engram_released.json`。缺失时仅按[重建缺失的元数据](ds41_16n_0diff.zh.md#重建缺失的元数据)一节准备，保留输出的目录名。
- 可选设置 `INPUT_SHA256` 和 `PRIVATE_SHA256` 指向管理机上可信的校验清单。前者以仓库根目录为基准，后者以开发容器的 `/home/rl/.validation` 为基准。索引一致无法证明每个权重分片的内容一致，严格复核时在输入清单中包含分片。

## 3. 管理机复跑

在挂载仓库根目录执行。已经存在同名会话时，用 `tmux ls` 和 `tmux capture-pane -pt ds41-replay -S -30` 确认现有任务的状态，避免重复提交。

```bash
tmux new-session -s ds41-replay -c "$PWD"
```

进入 tmux 后设置现场路径和开发 Pod 名。下面的命令从远端分支取出本次使用的脚本并打印它的版本。若浅克隆缺少训练提交，先补齐 Git 历史。

```bash
export TEMPLATE=configs/hyper_rl_0diff.json
export ZONE=production
export MODEL=../models/DeepSeek/DeepSeek-V4.1-Flash-BF16-Miles
export DATA=../dataset/gsm8k-6400-500
export META=results/flash-meta-REPLACE_ME
export AUDIT_POD=REPLACE_ME
git fetch origin ds41-batch4-probe &&
    git rev-parse FETCH_HEAD &&
    mkdir -p results &&
    REPLAY=$(mktemp results/replay-XXXXXX) &&
    git show FETCH_HEAD:scripts/ds41_replay.sh > "$REPLAY" &&
    bash "$REPLAY" check
```

`check` 创建独立目录和日志，核对共用代码、输入副本、私有包、排程与服务端 dry run。确认 `PASS BATCH schedule steps=50 rows=6400 responses=51200`、`50 GRPO batches` 和 `Preflight complete`。静态检查无法验证实际 NPU 运行、通信或数值。若共用文件有差异，先排查改动或在新目录准备固定版本，不要覆盖现有工作。

确认资源和命名空间正确后，在同一 tmux 窗口执行一次。`run` 会再次预检，随后通过 `epoch` 提交，监控上限 540 分钟。若已有 `ds41-probe` 资源，先确认归属。预检和正式提交各有一份日志和结果目录，使用最后一次的 `Live log` 和作业名。

```bash
bash "${REPLAY:?Run the preceding preparation block first}" run
```

出现 `Running` 后按 Ctrl+B，松开，再按小写 d。确认 `tmux ls` 仍列出会话后可以断开 SSH。重新登录同一管理机后用 `tmux attach -t ds41-replay` 返回。不要在训练窗口按 Ctrl+C。tmux 无法抵御管理机重启、进程被终止或凭据失效。

## 4. 监控与验收

在普通 SSH 窗口进入同一仓库，替换下方的日志、作业名和命名空间。运行期间可以把各 Pod 的实际镜像摘要留在内部作业目录。

```bash
F=logs/ds41-batch4-REPLACE_ME
J=ds41-grpo-REPLACE_ME
NS=REPLACE_ME
D=results/$J
grep -E 'FLASH (HCCL|batch4_plan|eval_complete|logp|report)|PASS|Error:|Timeout|No matching Pods' "$F" | tail -18
sudo kubectl get ascendjob,pod -n "$NS" -l "ds41-probe=$J"
sudo kubectl get pod -n "$NS" -l "ds41-probe=$J" -o 'custom-columns=NAME:.metadata.name,ID:.status.containerStatuses[0].imageID' | tee "$D/image-ids-$(date +%Y%m%d-%H%M%S).txt"
```

- 通信组应打印 `FLASH HCCL 256 128 2`。推理用 TP1、EP128，每 Die 4 请求。开启 MoE 图、compact EP、pinned spill 和分页 OPP。进程自行加载环境并请求关闭透明大页，无需修改宿主机设置。
- 训练每批 128 题，每题 8 条回答，每条最多生成 256 token。每个 rank 执行四次 HP 反向，宽度 384 和 512 分别卸载 12 层和 40 层。CPU AdamW 学习率 1e-6，关闭流水线。整批零优势时可能跳过更新，分别记录 `batches` 和 `updates`。
- 完成后核对 `PASS 50 GSM8K batches, 6 evaluations and cleanup` 和 `No matching Pods remain`，再按正式作业标签查询确认没有遗留资源。结果保存在 `results/<作业名>/`，含 `report.html`、`metrics.json`、`metrics.csv`、`test_rewards.csv`、各 rank 回答、LogP 和计时。按[指标说明](ds41_native.zh.md#50-批-gsm8k-性能实验)比较不同复跑。采样、并行计算和共享资源争用会影响奖励与耗时。

以下命令在管理机核对作业留档、训练覆盖率、LogP 配对和评测次数。`D` 需指向正式作业目录。

```bash
python -B - "$D" <<'PY'
import json, pathlib, subprocess, sys
d = pathlib.Path(sys.argv[1])
rev = "34d4720c840e4a5529a8cb9ddf2f7c8ebbff0f6c"
def git(*args):
    return subprocess.check_output(["git", *args])
names = git("ls-tree", "--name-only", rev).decode().splitlines()
files = [f for f in names if f.startswith("ds41_") and f.endswith((".py", ".html"))]
assert len(files) == 22
for f in files:
    assert (d / f).read_bytes() == git("show", rev + ":" + f), f
m = json.loads((d / "metrics.json").read_bytes())
assert m["summary"]["state"] == "complete"
assert [r["batch"] for r in m["train"]] == list(range(1, 51))
assert all(r["responses"] == 1024 and r["paired_tokens"] == r["tokens"] for r in m["train"])
assert [(r["batch"], r["questions"]) for r in m["test"]] == [(i, 500) for i in range(0, 51, 10)]
print(m["summary"])
PY
```

正常超时或失败时，启动器尝试回收并从已落盘的批次或评测生成部分报告。管理机进程被强行终止时，先检查集群资源。仅在确认作业中断后，用 `python -B "$D/ds41_report.py" "$D" --interrupted` 重建该目录的部分报告。此命令会改写报告和 CSV，无法恢复模型或优化器状态。
