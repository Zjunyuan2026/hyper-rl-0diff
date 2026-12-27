# Miles 原生 vLLM-Ascend 两步 GRPO 验证

使用原生 vLLM-Ascend 文本解码器做两次 GRPO 更新。完整回答入口和短回答入口共用 Miles 权重、元数据、训练算子包和 16 机模板。若要严格检查逐位一致性，另见 [HP 前向的 0diff 基线](ds41_16n_0diff.zh.md)。

## 在开发 Pod 验证四请求并发

在独立工作目录执行以下命令。仅使用两颗开发 Die，不会提交 AscendJob。

```bash
export PROJECT_ROOT="$PWD" DS41_PAGED_OPP=1 TASK_QUEUE_ENABLE=1
source scripts/ds41_hp_env.sh
python -B ds41_batch_plan.py /repo/results/flash-meta-KyPa0O
timeout -k 5s 300s torchrun --standalone --nproc-per-node=2 ds41_batch_probe.py /repo/results/flash-meta-KyPa0O
```

第一条 Python 命令仅用 CPU 检查 6,400 行数据、答案格式和 51,200 个采样种子。50 步各含 4 个微批，每个微批分配 32 题，每题由连续 8 个 rank 回答。提示超过 128 token 的题目集中到少数微批，保留 256 个生成位置。此检查不启动训练。

HP 小模型用 EP2 跑四次反向。按八条合成回答的有效 token 总数归一化，每次把梯度归约至 CPU 分片，最后只裁剪和更新一次。独立参考路径先在设备上累加 FP32 梯度，再归约并核对全局范数及各分片的一阶、二阶矩。

原生解码用 40 层合成权重，按调度器的请求顺序分别维护历史。检查等长提示、跨页边界、生成 token 对应的 LogP、第二层压缩注意力和 40 层局部图回放。预热后对比四请求并发与逐条串行的用时，每种方式共生成 64 个 token。探针使用空 Engram 表和共享专家，不含完整 EP128 路由。速度比只适用于该开发环境，不能直接用于估计真实训练总时长。

在探针命令末尾增加 `--long-decode` 可以单独检查四条合成请求各生成 256 个 token 的情形。它在 128、256、384 的页边界和最后一次解码时检查第二层，核对每层回放 255 次，并报告释放推理权重后的显存。这个选项跳过 HP 小模型和短请求计时。

### 50 批 GSM8K 性能实验

复跑前请参阅 [A3 环境与 50 批复跑手册](ds41_a3_epoch.zh.md)，使用[固定训练版本的启动脚本](../scripts/ds41_replay.sh)检查环境、提交并核对作业留档。

初始评测完成后即输出阶段报告，后续按已审计的批次更新。监控超时或训练返回非零状态时，管理机用已保存的训练批次和评测重建报告，保留非零退出码。初始评测之前没有可绘制的数据。若管理机进程被强行终止，已落盘的阶段报告仍可查看。手动重建中断报告时加 `--interrupted`。

完整实验在每个训练进程启动时单独请求禁用透明大页，记录成功或警告，保持节点系统设置不变。跨节点通信组超时为 30 分钟，短测仍为 12 分钟。每台机器的首个进程在每批前后将主机内存压力和内存整理计数写到 `host-*.jsonl`，这些计数也包含同机其他进程的影响。

从管理机项目根目录运行独立分支的 `bash scripts/ds41_batch4.sh epoch-check` 做服务端预检。`epoch` 才提交 16 台作业，限定 540 分钟。训练独立从原始模型开始，结束后按 UID 回收。不保存模型或 AdamW 检查点，中断后只保留已完成的记录，不能续训。不要与短测并行提交。使用长期存活的终端会话，确保管理机的非交互 kubectl 凭据在整个作业期间有效。

每个数据批次包含 128 题，每题 8 条，50 批覆盖 6400 题。初始与每 10 批使用固定种子、温度 1.0 对相同的 500 道测试题各采样一条，共 6 次。256 个进程各执行相同的 4 请求调度，测试只计前 500 个独立位置，其余同步填充不参与奖励或反向。测试集与训练集按提示 token 序列检查无交集。每条回答在首个 EOS 处结算，最长 256 token。未输出可解析答案会降低奖励。训练奖励对应更新前策略，测试奖励对应该批发布后的策略。

作业目录内的 `report.html` 可以离线查看，`metrics.csv`、`test_rewards.csv` 和 `metrics.json` 用于导出。每批保留 `batch-*-rank-*.json`、评测回答 `test-*-rank-*.json` 和 256 个进程的阶段计时。若需重建，使用 `python -B results/<job>/ds41_report.py results/<job> --wall-s <实际总秒数>`。训练原始记录含回答、题号、有效动作及对应的两个 LogP 序列，不包含完整词表概率。每批的最大误差位置从 0 起算。整体 MAE 和 RMSE 均按有效 token 加权。

批内计时从采样前计到写入各进程记录、复核奖励和全局同步完成。HP 前向和损失的分界包含取回 LogP 的等待。反向与同步耗时还包括输入构造和钩子管理。激活卸载时间包含可能的队列等待，属于 HP 内部耗时。前三次梯度归并单独计时，最后一次包含在 AdamW 阶段。权重发布包含复制、校验、重建图对象及屏障，实际图捕获计入下次解码。全程计时包含排队、初始化、6 次测试和自动清理。日志中 `batch4_complete` 的 `batch_s` 与 `logp` 可用于进度核对。

### 不同难度与零优势批次

四并发 EP128 在 vLLM 初始化时会对 1024 个模拟 token 做预热。相同输入可能集中到少数专家，预热将路由交换按 128 行拆分。引擎初始化完成后检查并关闭全部 40 层的预热分块，避免实际请求长度不同导致通信次数不一致。

独立分支的 `scripts/ds41_batch4.sh` 默认只做服务端预检，显式传入 `train` 时提交一次 16 台、70 分钟上限的短测。请从管理机挂载的仓库根目录运行，分支可以解包在 `results` 的直接子目录中。启动器将本分支的 `ds41_*.py` 复制到作业目录。每批 128 题，每题 8 条，取计划中的两个常规批次和包含最长提示的批次。384 宽度卸载前 12 层，512 宽度卸载全部 40 层。每批发布权重后直接采下一批，保留所有回答和 LogP，最后独立复核 3072 条记录和组内优势。短测不保存可续训的模型检查点。

回收后 `batch4_estimate` 按实测启动收尾、首批、49 个常规批次与 5 个长序列微批次的额外成本外推。若 `all_batches_updated` 为假，某批没有执行 AdamW，结果不能用于评估 50 次有效更新。单次短测无法覆盖集群长尾或正式保存检查点的时间。

并发探针与正式模型共用 `ds41_model.GRPO_SETTINGS`。HP 小模型默认的索引器辅助损失系数为 0.001，GRPO 将它设为零。探针会核对生效配置，并在零优势批次的每次反向后检查本地梯度，随后再检查全局累积梯度。

独立分支的 `ds41_batch_step.validate_step` 将四请求采样、逐题分组奖励、四次反向和一次分片更新接在一起。该函数供验证使用，原来的两步启动器保持原样。每道题的 8 条回答独立计算均值和标准差。全对或全错的题仍进入反向和有效 token 总数。若整批 128 题都没有组内奖励差异，检查全局梯度为零，保留 AdamW 状态和策略版本，恢复原权重，数据批次照常推进。若全局梯度与零优势矛盾则报错。50 个数据批次不保证有 50 次有效更新。

开发探针参数 `--check-rewards` 使用两颗 Die 和 HP 小模型检查一次有效更新、一次零优势批次、再次有效更新，期望策略版本依次为 1、1、2。检查的回答长度为 1、8、16、256，最长提示为 233。此探针不提交集群作业。

## 一条命令运行完整回答

在已经准备好 Miles、GSM8K、元数据和作业模板的管理机上，从仓库根目录执行。先按下文验证独立的 `train_smla_paged` 包。以下训练命令申请 16 台 A3，训练和推理共用 256 个 Die。运行期间保持终端开启，并保持工作树不变。

```bash
DS41_PAGED_OPP=1 bash scripts/ds41_rollout.sh
```

完整回答模式默认在整个 HP 训练前向中卸载大激活。用以下命令只卸载前 12 层，保留 CPU 分片 AdamW、原生 TP1 解码、EP128 和每题 8 条回答。每条命令各提交一个作业，已有基线时只运行对照命令。

```bash
DS41_PAGED_OPP=1 DS41_OFFLOAD_LAYERS=12 bash scripts/ds41_rollout.sh
```

`DS41_OFFLOAD_LAYERS` 允许 0 到 40 的整数。1 到 39 选择从第 0 层开始的连续前缀，只转移所选层内为反向保存且至少有 65,536 个元素的非参数张量，保留原始精度。40 保留原有全程卸载行为，包含解码层外的操作。0 关闭激活卸载，在 64 GiB 单 Die 上曾因反向工作区不足而退出。旧开关 `DS41_ACTIVATION_OFFLOAD=0/1` 分别等价于 0 和 40，两个开关不能同时指定。

`FLASH offload` 记录配置层数。`FLASH hp_forward` 中的 `offloaded_gib` 是 rank 0 保存到 CPU 的张量字节数之和，包含重复保存的张量，实际显存节省量需看分配和预留的显存。审计会核对作业配置、两步报告和各 rank 的层数与搬运记录。
`FLASH timing` 分开记录释放引擎、前向与损失、反向、记录与清理、权重发布、发布后复测的耗时。
时间取自 rank 0，包含对应阶段的通信等待。`max_peak_gib` 是截至该步反向结束时各 rank 的累计分配峰值中的最大值，包含之前的推理阶段。显存不足时作业失败并进入回收流程，不会自动改回卸载模式。

省略 `DS41_PAGED_OPP=1` 会继续使用旧训练包，该配置在 A3 上出现过原生解码偏差。新包仅用于显式选择的原生作业。`train --vllm` 的短回答 0diff 基线仍使用原包。

### HP 激活搬运和分片 AdamW

两个开关默认关闭，均只用于完整回答模式。每次运行都会执行两步更新和发布后复测。

```bash
DS41_PAGED_OPP=1 DS41_MOE_GRAPH=1 DS41_OFFLOAD_LAYERS=12 DS41_PINNED_SPILL=1 DS41_PIPELINE_ADAM=1 bash scripts/ds41_rollout.sh
```

- `DS41_PINNED_SPILL=1` 在当前 NPU 流上异步复制连续激活，反向前同步。每个 rank 按需分配并复用最多 4 GiB 锁页主机内存，每台上限 64 GiB。非连续、超过单块 64 MiB 或超出池容量的张量仍同步复制。锁页分配失败会终止任务。
- `DS41_PIPELINE_ADAM=1` 用参数原始精度传回权重，梯度、主权重和两个矩仍为 FP32。全局梯度裁剪完成后，单个 CPU 线程预先处理下一桶，主线程按原顺序回传并聚合上一桶。保留逐桶主权重校验。

`FLASH hp_profile` 和 `FLASH adam_profile` 以秒记录 256 个 rank 的最小值、中位数、P95、最大值和最大值所在 rank。每步的完整记录按 rank 顺序保存在 `hp_profile-版本.json` 和 `adam_profile-版本.json`。层计时包含主机提交与等待，最后未完成的 NPU 工作计入 `head_fence`。只打印耗时最长的层。激活保存耗时 `pack` 包含在前向内。优化器的 `reduce_d2h` 包括梯度打包、归约与传回，`max_bucket` 是其中最慢一桶。CPU 计算时间 `cpu_math` 可与回传和聚合 `gather_h2d` 重叠，主线程等待 CPU 的耗时看 `cpu_wait`。这些分项不能全部相加。

### 可选的专家通信优化

完整回答模式支持 `DS41_COMPACT_EP=1`。默认关闭，短回答逐位一致入口不接受该选项。HP 和原生 vLLM 共用同一组专家归属关系。新路径在设备上按专家编号和原始位置排序，主机仅接收计数并构造 HCCL 变长通信所需的列表。零命中的远端收发 0 行。每个发送方仅给自己的 3 个专家各留 1 个零行，以兼容空专家和没有真实输入的 rank。

HP 在接收端本地重建基线的零行位置和分组边界，以维持分组矩阵乘法反向的归约顺序。推理直接按精简后的分组计算。回传依次恢复来源和 TopK 槽位顺序。EP128 单 token 解码每层每个 rank 从 390 行变为 9 行，包含本地行，实际通信耗时需单独测量。

先在开发容器运行下面的对照。使用模型配置和合成 BF16 专家权重，核对 HP 分组、前向、输入梯度、路由权重梯度、两组专家投影梯度及原生推理专家输出。计时只覆盖开发组的局部专家通信和计算，不代表 EP128 整步速度。

```bash
cd /repo
export DS41_PAGED_OPP=1 TASK_QUEUE_ENABLE=1
source scripts/ds41_hp_env.sh
torchrun --standalone --nproc-per-node=2 ds41_ep_probe.py results/flash-meta-KyPa0O
```

### 可选的单 token MoE 局部 ACL 图

`DS41_MOE_GRAPH=1` 在原生 vLLM 解码器的 40 层中捕获共享专家和路由打分、TopK 及权重归一化。
此模式在导入 torch_npu 前将当前进程的 `TASK_QUEUE_ENABLE` 设为 1，开发检查与多机训练使用相同设置。HP 训练和推理共享进程，计时对比也包含任务队列模式的影响。
vLLM 外层保持 `enforce_eager=True`，多 token 预填充、注意力、主机 Engram 查询和动态 EP128 分派仍逐算子执行。
图和输入输出缓冲区额外占用显存。每轮释放推理权重前先同步并销毁图，发布后首次单 token 解码重新捕获并与普通执行结果逐值核对。
`FLASH moe_graph` 记录当前版本、各层最少回放次数和当前显存。正式运行前可用已有开发容器检查两次权重版本的图回放。该检查使用合成参数，不覆盖跨节点 EP 通信。

```bash
DS41_PAGED_OPP=1 DS41_MOE_GRAPH=1 bash scripts/ds41_rollout.sh check-native
DS41_PAGED_OPP=1 DS41_MOE_GRAPH=1 DS41_OFFLOAD_LAYERS=12 bash scripts/ds41_rollout.sh
```

只检查输入和服务端模板可执行 `DS41_PAGED_OPP=1 bash scripts/ds41_rollout.sh train-check`。换环境时可在命令前指定 `MODEL`、`DATA`、`META`、`TEMPLATE`、`ZONE`、`MINUTES` 和 `AUDIT_POD`。默认监控上限 55 分钟，另计回收和审计耗时。管理机缺少 PyArrow 或 tokenizers 时，脚本使用已有开发 Pod 的 `/repo` 只读复算，要求该 Pod 能读到同一仓库及其下的元数据。脚本不会新建或删除开发 Pod。

每批使用 32 道 GSM8K 训练题，每题采样 8 条回答。提示要求逐步求解并用 `#### NUMBER` 结束，最多 128 个提示 token 和 256 个新 token。为保持 EP 集合通信次数一致，各 rank 执行相同长度的生成，回答和训练动作只保留到首个 EOS（含 EOS）。没有 EOS 时保留 256 个新 token，可能截断解题过程。全批奖励无组内差异时跳过该批，最多尝试八批，必须完成两次有效更新。

从 `69eb8f6` 起，完整回答使用 Miles 单轮聊天格式，等价于在给定的 `chat_template.jinja` 里设置 `add_generation_prompt=True` 和 `enable_thinking=False`。这种设置把 256 个新 token 留给可见的解题过程和答案。对话以 `<｜Assistant｜></think>` 结尾，`FLASH prompt` 应显示 `[128804, 128822]`。旧版完整回答和短回答实验均未附加第二个控制 token，复核旧记录时仍使用当时的格式。采样参数为 temperature 1、top_p 1。

完整回答入口会记录 `FLASH cache_pages`。当 V4.1 注意力的缓存规格页大于引擎配置的算子块时，元数据构造器按规格页计算槽位，避免压缩缓存的页号和页内偏移被缩小的块长改变。该调整只在当前推理进程生效。若两者相同，原有页长保持不变。

首次有效更新前，`FLASH layer_cos` 比较 rank 0 在同一题、同一批 token 上的原生推理与 HP 训练前向。每个注意力或 MLP 子层对应一对输入和输出余弦相似度。位置 0 是预测首个动作的提示末尾，位置 1 是预测第二个动作的首个增量解码位置。若首个动作就是 EOS，则只比较位置 0。该抽查用于定位偏差，不能代表整个批次。

| 查看位置 | 内容 |
| --- | --- |
| 终端和启动时打印的 `logs/ds41-rollout-*` | `FLASH decode` 每 32 个解码位置报告进度，`FLASH generation` 汇总有效长度、EOS 和达到上限的数量，`FLASH sample` 打印 rank 0 的题目与回答。 |
| `results/<任务名>/runs/probe/node0.log` | `train` 为训练采样，`post_publish` 为每次同步后用同题、同种子重新生成。版本 1 还会在下一批新题上采样。 |
| `results/<任务名>/step-{1,2}-rank-*.json` | 512 条用于更新的回答，包括提示、动作 ID、回答文本、采样与训练 LogP、奖励和优势。 |
| `results/<任务名>/post-{1,2}-rank-*.json` | 两次发布后的 512 条独立验证回答，包含新策略版本、回答文本、动作 ID 与采样 LogP。它们不参与梯度更新。 |
| `results/<任务名>/steps.json` | 两次更新的梯度范数、权重变更计数、LogP 偏差与分段用时。完整回答模式的 `publish_check_s` 包含再次生成的时间。 |

启动器在完成、超时或捕获中断时检查任务 UID 并回收。成功时应看到 `No matching Pods remain`、两个版本的 `post-publication rollout`、`512 recomputed rewards` 和最后的 `PASS two native GRPO updates, full rollouts and cleanup`。缺少最后一行时，按下文用结果目录复查资源和审计。日志保留在管理机，模型更新仅在本次进程内有效。

将 `D` 设为本次结果目录，可在回收后离线对照同一问题在更新前后的回答。末尾两个数字分别指定第几步（1 或 2）和 rank（0 到 255）。

```bash
python -B -c 'import json,sys,pathlib; d,s,r=sys.argv[1:]; a,b=[json.loads((pathlib.Path(d)/f"{k}-{s}-rank-{r}.json").read_bytes()) for k in ("step","post")]; print("row",a["row"],"reward",a["reward"]); [print("version",x["version"],"tokens",len(x["sampled"]),x["response"],sep="\n") for x in (a,b)]' "$D" 1 0
```

带 `--meta` 的审计会输出 `paired responses`。其中 `train_formatted` 和 `post_formatted` 分别统计训练采样、发布后回答在末尾 300 个字符中可提取数字答案的条数，`train_correct` 和 `post_correct` 统计与原题标准答案相符的条数。两次回答使用相同题目和种子。发布后的分数只用于诊断，不影响训练。

## 2026-12-26 A3 原生解码修复验证

提交 `812a642` 在两颗 A3 开发 Die 上通过 `check-native`，用时 2 分 9 秒。`FLASH continuous API ready` 显示训练和推理共用的进程已加载 `train_smla_paged`。两颗 Die 都通过了 64 头的原生 KV 可见性检查（比例 1、2）和 HP 连续注意力前向、反向检查（比例 0、1、2）。

原生第 2 层在长度 76、77、130 上的解码与预填充各自对 CPU 参考的余弦相似度均为 0.999999，9 个抽查层均通过。此项使用合成权重。仍需用 Miles 真实权重检验两步训练的 LogP 差异和 GSM8K 回答。

## 2026-12-26 A3 修复前的完整回答验证记录

提交 `4b9a7f8` 已跑通两步。使用 Miles 40 层、每层 384 个路由专家，16 台 A3 共卡。每次发布均在 256 个 rank 上处理每 rank 964 个源张量。两个版本的稠密参数和路由专家都有实际权重变化。版本 1 用于第二次训练采样，版本 1 和 2 还分别在原题上重新生成回答。脚本完成回收，随后查询该任务的 AscendJob 和 Pod 均为空。

| 更新 | 训练有效 token | 每条平均 token | 发布后有效 token | 答对 | 有非零优势的组 | LogP 平均绝对差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 → 1 | 39,943 | 156.03 | 38,859 | 1/256 | 1/32 | 0.9740055 |
| 1 → 2 | 43,624 | 170.41 | 43,825 | 1/256 | 1/32 | 0.9055134 |

从启动到回收和审计结束共 47 分 36 秒。两次更新对应的采样、释放与重算反向、优化器、发布与再生成合计分别约 569 秒和 863 秒，未计入初始化和无有效优势的重试批次。发布与再生成耗时包含完整回答，不能直接当作权重同步耗时。

审计复核了 64 道不同原题和 512 条用于更新的回答，另核对 512 条发布后回答。训练采样中可提取答案的条数为 5 和 9，各答对 1 条。两次发布后可提取答案的条数为 8 和 3，均答对 0 条。此处严格沿用 GSM8K 奖励函数的提取规则。

**验收范围仅为闭环和记录完整性。** 上表两批经组内奖励差异筛选，不能用作 GSM8K 测试集准确率。83,567 个有效动作中有 83,471 个动作的 FP32 LogP 存在位差。rank 0 抽查发现，第 2 层注意力在提示末尾的输出余弦相似度为 0.999932，首次增量解码时输入为 0.999951，输出为 0.609640。当时实际缓存页和配置均为 128。该结果只定位到一次明显分叉，尚不能确定具体原因。本次运行早于 `69eb8f6` 的聊天模板修复。

## 2026-12-26 A3 短回答验证记录

短回答实测提交为 `a89aa80247958897189256092454e312823e8b66`。

| 范围 | 实测结果 |
| --- | --- |
| 全量模型与发布 | 16 台、256 个 rank、两组 EP128。版本 0、1、2 均完成 HP → vLLM 发布。每个 rank 的 964 个源张量映射到 924 个初始目标张量，其中 40 层共享专家的 gate/up 分别合并。 |
| 更新与复核 | 两步稠密参数和路由专家均有非零梯度对应的实际权重变化。审计复核了 64 道原题和 512 条回答的奖励。两次更新共 4,356 个有效动作，4,353 个动作的 FP32 LogP 有位差。 |
| 验收边界 | 两次更新各只有 1 个组产生非零优势，答对 2/256 和 1/256。LogP 平均绝对差分别为 3.39217 和 3.350087。该结果验证短回答的训练和发布流程，不能证明训练收敛、模型质量或数值一致性。 |

实测共采样 4 批，另有 2 批全零奖励被跳过，因此 512 条审计记录只覆盖实际用于更新的两批。原生模式要求 LogP 及重要性比率有限，报告位差和平均绝对差，未设置漂移上限。每次重新运行都要独立验收。运行期间保持工作树不变。

## 模型与分片

- 每台 16 个 Die。每个 Die 上 HP 训练分片与独立 vLLM 推理分片交替工作。vLLM 使用 TP1 和原生 `AscendDeepseekV41LLMForCausalLM` 的前向、分页注意力和增量解码。该入口对原生引擎做了适配，用进程内的权重加载器、跨机 EP 分发和只读主机查表。没有使用原生 FusedMoE 的分布式调度。
- 每个 EP128 组横跨 8 台，每层每个 rank 容纳 3 个路由专家，共两组。40 层和每层 384 个专家都参与路由。梯度更新同时覆盖稠密参数和被选中的路由专家。原始路由偏置与两张 Engram 表冻结，Engram 的投影可训练。
- 每个 Pod 的 `/dev/shm/<任务名>` 保存压缩权重和 scale，按需读取第 1、14 层的行并解码成 BF16。只读表通过节点内共享内存复用。两侧各自持有可变参数。训练的 FP32 主权重和 AdamW 状态在 CPU，训练过程也会把较大的激活卸载到 CPU。
- 短回答每步 32 道训练题，每题 8 条回答，最多 12 个新 token，EOS 后的填充不参与训练。每组回报完全相同则该组优势为零。全批无混合回报时换题，最多尝试四批。采样前的版本必须等于优化器版本。

## 先验证原生算子和权重布局

在管理机运行 `bash scripts/ds41_rollout.sh check-attention` 可单独检查原生单步解码能否同时看到滑窗和压缩 KV。该命令在已有开发 Pod 上使用两颗空闲 Die，不提交训练作业。它先按共卡环境预热训练算子的前向和反向，再复用 `PagedSparseMLA` 的可见性检查。检查用不同的特征维度标记两组 KV，在长度 129 的最后一个位置核对每个头的输出。两个进程都必须通过压缩比例 1 和 2。失败时先检查算子包和 [Arch22 的分核补丁](../hyper_rl/unified_execution/patches/vllm-ascend/arch22/sparse_flash_mla/csa-metadata.patch)。通过此项也需继续做下面的同 token 对照和真实权重验证。

在有两颗空闲 Die 的相同 A3 镜像中执行。将 `META` 指向容器内已经准备好的 Miles 元数据目录。

```bash
cd /repo
source scripts/ds41_hp_env.sh && timeout -k 10s 180s torchrun --standalone --nproc-per-node=2 ds41_native.py "$META"
```

探针与正式任务都会在导入 PyTorch 前将镜像中的 vLLM 自定义算子路径追加到训练算子路径之后。这让 CANN 能在首次初始化时发现 A3 的 `HcPre`，同时保留 HP 连续注意力的优先级。环境修改只影响当前进程。如果报 `aclnnHcPre`，检查 `FLASH continuous API ready` 中的路径和 `ascend910_93` 下的内核及配置。

每个探针进程使用合成权重和占位查表，仅执行共享专家分支。初次加载后，vLLM 将 `wo_a` 从 `[8192, 4096]` 按 8 组打包为 `[8, 4096, 1024]`。探针检查非零标记从 `[1025, 7]` 映射到 `[1, 7, 1]`，释放权重后把标记从 1 改成 2，再发布并重新生成。两个进程均输出 `PASS native layout only` 且命令正常退出才算探针通过。它不验证真实 Miles 数值、跨机专家路由或 GRPO 更新。

### 单独检查原生解码

在开发容器的仓库根目录执行，`META` 与前一项探针一致。使用两颗空闲 Die，不提交训练作业。

```bash
source scripts/ds41_hp_env.sh && timeout -k 10s 190s torchrun --standalone --nproc-per-node=2 ds41_native.py "$META" --compare-pages
```

`NATIVE PAGE COMPARE` 使用固定合成投影，分别比较 75、76 和 129 个提示 token 后的增量解码与新请求整段预填充。两条路径使用相同的首个生成 token，输出选定层注意力输入和输出的余弦相似度。`NATIVE VIEW` 显示缓存形状和步幅，`NATIVE VIEWS` 输出视图总数和不同起始地址的数量。共享起始地址时，页表仍可指向不同物理页。

两颗 Die 都先测引擎默认分配的缓存（`shared`），再单独分配长上下文 KV（`long`），最后分开长上下文 KV、滑动窗口和压缩器状态（`all`）。第一颗保留原始步幅（`strided`），第二颗使用连续布局（`compact`）。此探针只用于诊断，不代表真实权重下的正确率。

在相同开发环境中，可进一步检查首个压缩注意力层的分页算子。

```bash
source scripts/ds41_hp_env.sh && timeout -k 8s 185s torchrun --standalone --nproc-per-node=2 ds41_native.py "$META" --compare-attention
```

`NATIVE ATTENTION` 对比第 2 层同一位置的增量解码与整段预填充。第一颗 Die 保留原生索引（`vendor`），第二颗枚举全部可见的压缩键（`all-keys`）。`coverage` 检查索引是否恰好覆盖历史，`op_vs_ref` 依次给出增量解码和预填充的算子输出与 CPU FP32 复算的余弦相似度。复算按实际页表读取滑窗 KV 和压缩 KV，并将每个头的 sink 纳入 softmax 分母。

在 A3 上，独立分配缓存或改成连续布局后，第 2 层差异仍出现。使用 `5bc2e79` 检查总长度 76 和 77 时，原生索引均覆盖全部可见压缩键，两条路径的查询、原始 KV、压缩 KV 和 CPU 参考输出余弦均约为 1。原生预填充与参考的余弦约为 1，原生增量解码分别为 0.656661 和 0.890780。枚举全部可见压缩键后，增量解码分别为 0.692468 和 0.890780。结果将偏差缩小到单步压缩注意力调用，尚不能区分元数据、算子包和内核实现。

第二颗 Die 还会运行 `explicit-decode` 对照。它只在探针进程内对带压缩历史的单 token 查询使用设备端矩阵乘法和 softmax，预填充仍调用原生算子。比较输出中的长度为提示长度，`NATIVE ATTENTION` 的长度则含首个生成 token。该对照不会改变训练脚本的解码路径。

把上述参数换成 `--compare-opp`，两颗 Die 都使用原生索引。第一颗使用训练和推理共存的环境（`combined`），随后运行 `explicit-decode`。第二颗在导入 PyTorch 前移除训练包的自定义算子和动态库路径，跳过 HP 训练算子预热（`isolated`）。不能直接把推理包排到训练包前面，实测该顺序会在 HP 预热阶段拒绝无压缩 KV 时的 `cmp_ratio=1`。

在 A3 的合成权重对照中，单独使用镜像推理包仍能复现偏差。下表前三行比较第 2 层算子与 CPU 复算。后两行只替换压缩注意力的单步计算，比较各层输出投影后的增量结果和整段预填充结果。

| 对照 | 总长度 76 | 总长度 77 | 总长度 130 |
| --- | ---: | ---: | ---: |
| 镜像原生包单独解码 | 0.447511 | 0.890779 | 0.444989 |
| 训练与镜像原生包共存时解码 | 0.888927 | 0.890779 | 0.444989 |
| 以上两种环境下的预填充 | 0.999999 | 0.999999 | 0.999999 |
| 显式单步计算，第 2 层 | 0.999998 | 0.999998 | 0.999996 |
| 显式单步计算，第 39 层 | 0.998377 | 0.997212 | 0.999111 |

### 保留原生融合算子的修复验证

两次在隔离推理进程里把 `vllm_ascend_csa_v2` 放在镜像包前面，原生解码与 CPU 复算在以上三个长度的余弦均为 0.999999。共进程时训练包优先，追加该推理包后仍有偏差。直接让推理包优先会破坏 HP 连续注意力。即使把纯滑窗前向的 `cmp_ratio` 调整为 0，训练前向仍报 tiling 失败。这些试验未改变正式训练的调用参数。

补丁组合 `train-paged` 在 `ops-transformer` 的训练补丁上补充原生分页 CSA 的分核条件。仅匹配 Arch22、TND 查询、PA_BBND 缓存、512 维、压缩 TopK 512、隐式滑窗和压缩比例 1 或 2。在该分支关闭元数据算子的分行调度，保持进程 Level 3，继续使用 vLLM 原生 SparseFlashMLA。显式计算只存在于诊断探针。

先在具备 CANN 9.2.1 编译工具和依赖的开发容器内执行以下命令。把 `OPS_TRANSFORMER` 设为包含提交 `0b08075141913daeaf1e856faf7480ed393c8949` 的本地 Git 仓库路径。脚本从该提交提取临时副本，只重建 AICPU 库，并将训练 OPP 复制到独立的 `$DS41_ARTIFACTS/train_smla_paged`（默认使用 `/home/rl/.validation`），拒绝覆盖已存在的目标。

```bash
cd /repo && bash scripts/ds41_build_paged.sh "$OPS_TRANSFORMER"
```

离线环境也可以把 `OPS_TRANSFORMER` 指向可信的 `ops-transformer-0b080751.git.tar.gz`。归档内应为同名裸仓库目录，保留该提交的 Git 对象。构建先比对训练包的元数据头文件和两个 AICPU 注册项，再用 CANN 的 HCC 交叉编译器和静态库直接构建前向、反向元数据算子。默认工具链根目录为 `/usr/local/Ascend/cann`，可用 `DS41_CANN_ROOT` 指定。原训练包的主机端 tiling 和 AICore 内核保持不变。

在管理机仓库根目录执行下行，确认两颗开发 Die 的原生两路 KV 检查与 HP 连续前向、反向检查都通过。后者对长度 384 的纯滑窗和两种压缩比例检查最后一行两个标记维度的输出，以及各输入梯度是否有限、非零。

```bash
DS41_PAGED_OPP=1 bash scripts/ds41_rollout.sh check-attention
```

也可以在管理机直接执行以下完整检查。此命令包含上述算子检查，随后在两颗开发 Die 上分别以合成权重启动 40 层原生模型。两个进程都加载训练算子包和 vLLM，保留原生索引、分页缓存与融合注意力，CPU 参考值只用于比对。

```bash
DS41_PAGED_OPP=1 bash scripts/ds41_rollout.sh check-native
```

检查长度 76、77、130 时第 2 层的压缩键覆盖和解码、预填充各自对 CPU 参考值的余弦相似度（至少 0.999），同时要求第 0、1、2、3、8、14、20、21、39 层注意力输入及输出在同一 token 的两条路径间均达到 0.99。阈值用于发现短序列解码异常。通过不能证明训练与推理逐位一致，也不能代表真实模型正确率。该检查不会提交训练作业。

如需隔离训练包进行故障对照，在开发容器的干净 shell 中设置好 `META` 后执行以下命令。

```bash
cd /repo && export DS41_PAGED_OPP=1 && source scripts/ds41_hp_env.sh && timeout -k 8s 195s torchrun --standalone --nproc-per-node=2 ds41_native.py "$META" --compare-opp
```

验证通过后，管理机入口使用 `DS41_PAGED_OPP=1 bash scripts/ds41_rollout.sh` 才会选择该包并提交 16 机任务。每个 rank 在原生模型启动前再次检查两路 KV。未设置该变量的入口仍使用原环境，保留上述已知偏差。检查通过也不能代替真实权重下的奖励和 LogP 验收。

## 复跑短回答与单独审计

先按基线文档准备模板、元数据和模型。管理机使用已验证的代码或其兼容后续版本。下列 Bash 命令每行可单独复制，先在仓库根目录按实际情况替换元数据目录和调度区域。时间限制是资源保护上限。

```bash
TEMPLATE=configs/hyper_rl_0diff.json; ZONE=production; MODEL=../models/DeepSeek/DeepSeek-V4.1-Flash-BF16-Miles; DATA=../dataset/gsm8k-6400-500; META=results/flash-meta-REPLACE_ME
args=(--native --template "$TEMPLATE" --zone "$ZONE" --model "$MODEL" --data "$DATA" --meta "$META" --minutes 40)
git merge-base --is-ancestor a89aa80 HEAD && test -s "$META/engram_released.json" && sudo -v && python -u ds41_16n.py train-check "${args[@]}"
```

预检通过后确认目标区域、输入挂载和命名空间正确。实际提交会占用 16 个节点，保持提交终端运行直至自动回收。每个 Die 的本地 TCPStore 由系统直接分配端口。监控会扫描所有节点的 torchrun 失败记录，发现端口绑定冲突或子进程失败时进入清理流程。不要手工终止其他任务的端口监听进程。

```bash
sudo -v && python -u ds41_16n.py train "${args[@]}"
```

将 `D` 设为本次命令打印的结果目录。使用同时安装了 PyArrow 和 tokenizers 的环境执行完整检查。

```bash
python -B scripts/ds41_audit.py "$D" --meta "$META"
cat "$D/steps.json"
NS=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["metadata"]["namespace"])' "$D/job.json") && sudo kubectl get ascendjob,pod -n "$NS" -l "ds41-probe=$(basename "$D")"
```

检查原生模型类、初始版本 0、更新后版本 1 和 2、各 rank 的完成标记和 512 条回答。审计应显示 64 道不同原题、512 个复算奖励，以及两步各自的 LogP 差异。检查 `changed_dense`、`changed_expert`、`changed_first_action` 和 `mixed_groups` 均大于零。模型参数更新仅保留到进程退出，结果目录不含续训检查点。

`rollout_s` 包含采样和判奖，`release_rescore_backward_s` 含回收推理权重、重算、反向和记录落盘，`optimizer_s` 包含分片归约、CPU 更新和权重聚合，`publish_check_s` 包含重新发布和首个动作检查。计时取 rank 0 经过同步点的墙钟时间，不能据此单独认定 CPU 卸载是瓶颈。
