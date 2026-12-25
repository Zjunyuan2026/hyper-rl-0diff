# GSM8K 训练示例

[English](README.md) | **简体中文**

这里提供完整模型在 GSM8K 上的 native 与 unified 训练对照，比较 reward、耗时和吞吐。验证算子或并行改动后逐 token 的 log-prob 是否一致，请使用[两步数值验收](../consistency/README.md)。

<a id="deepseek-v4-1-parallel"></a>

## DeepSeek V4.1 单机同步训推测试

[训练网格与参数分片](../../docs/architecture.zh.md#计算并行与参数分片)分别配置。
`run_deepseek_v41_parallel.sh` 根据训练 DP、TP 和 CP 写入 `train.world_size`。
默认沿用原配方的分片大小，即训练 DP。可用 `DP_SHARD_SIZE` 单独指定分片组大小。
例如训练 DP2、TP1、CP4 可选 `DP_SHARD_SIZE=8`，每轮全局提示词数保持不变。

从仓库根目录执行。训练和推理轮流使用同一组设备。启动参数依次为 **训练 DP、训练 TP、推理 DP、推理 TP**。训练 DP × TP × CP = 推理 DP × TP × PCP = 可见设备数。EP 复用训练设备。

### 4L4E 八卡训练 CP

使用下方 4L4E 示例的模型、数据、日志和设备环境变量。训练侧用 `CP` 选择 1、2、4，默认 1。每个微批次包含一个右侧填充的文档。以下命令保持推理 DP8、TP1，使用真实采样和固定奖励，每组训练两步。

```bash
(for cp in 1 2 4; do CP=$cp PCP=1 EP=1 PREFLIGHT_ONLY=0 GLOBAL_PROMPTS=8 STEPS=2 MODE=reward_fixture bash examples/gsm8k/scripts/run_deepseek_v41_parallel.sh "$((8/cp))" 1 8 1 || exit $?; done)
```

检查每步梯度范数、优化器更新次数、同步确认桶数和训推 LogProb 差异。固定奖励仅用于验证训练流程，各组独立采样，不能据此判断数值一致性。使用真实 GSM8K 奖励时将 `MODE` 设为 `train`。

### 4L4E 八卡推理 PCP

使用相同环境变量，固定训练 DP8、TP1、CP1，依次运行推理 DP8/PCP1、DP4/PCP2、DP2/PCP4，推理 TP 均为 1。
`PCP` 默认 1，对应 `rollout.vllm.context_parallel_size`。PCP 大于 1 时使用 vLLM-Ascend 原生预填充上下文并行和 V2 模型运行器，DCP 保持 1。需要镜像支持 DeepSeek V4.1 的原生 PCP 和 Engram 共享内存。
PCP 大于 1 时，HyperRL 仅在推理进程中设置 `VLLM_MOE_SKIP_PADDING=0`。这会额外计算填充行，避免 vLLM-Ascend 0.30 将本地掩码应用到跨 DP 和 PCP 汇聚的路由分数上。

```bash
(for pcp in 1 2 4; do CP=1 PCP=$pcp EP=1 PREFLIGHT_ONLY=0 GLOBAL_PROMPTS=8 STEPS=2 MODE=reward_fixture bash examples/gsm8k/scripts/run_deepseek_v41_parallel.sh 8 1 "$((8/pcp))" 1 || exit $?; done)
```

### 本地单元测试

在已安装项目测试依赖的环境中运行以下命令，无需 NPU、模型或数据集。覆盖并行配置、序列对齐、权重重载和指标聚合。

```bash
python -m pytest -q tests/ut/trainer/test_deepseek_v41_parallel.py tests/ut/trainer/test_deepseek_v41_cp.py \
  tests/ut/rollout/test_rollout_topology.py tests/ut/utils/test_monitoring_metrics.py
```

### A3 回归测试

实测环境为 Python 3.12、CANN 9.2.1、vLLM 和 vLLM-Ascend 0.30.0，需安装[项目锁定的 Hyper-Parallel wheel](../../pyproject.toml) 和训练依赖。
根据可用设备选择下面一组命令。若另有 Engram 资源文件，在 `unset` 之后设置 `export ENGRAM_ASSETS=/path/to/engram_assets.json`。请将路径替换为容器内的绝对路径。HF 和 vLLM 目录须包含同一策略的对应权重、配置和 tokenizer。
模型与数据可只读挂载。每次测试使用独立、可写且支持符号链接的日志目录。

每组依次执行预检、原权重重载、3 步人工奖励训练和 3 步真实 GSM8K 奖励训练。任一命令失败，后续命令不会执行。
预检只准备文件并检查配置。重载和人工奖励使用不同的训推拓扑，真实奖励使用相同拓扑。

#### 4L4E，8 个设备，训练 EP 4

```bash
unset EP EDP_SHARD ENGRAM_ASSETS PREFLIGHT_ONLY DEEPSEEK_V41_HCPRE
export HF_MODEL=/models/DeepSeek-V41-tiny-4L-4E-hf
export VLLM_MODEL=/models/DeepSeek-V41-tiny-4L-4E-vllm
export TRAIN_DATA=/data/gsm8k/train.parquet
export LOG_DIR=/output/deepseek_v41/4l4e
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export GLOBAL_PROMPTS=8 STEPS=3 DEEPSEEK_V41_RUNTIME=compat
RUN=examples/gsm8k/scripts/run_deepseek_v41_parallel.sh

PREFLIGHT_ONLY=1 bash "$RUN" 2 4 4 2 &&
MODE=reload bash "$RUN" 2 4 4 2 &&
MODE=reward_fixture bash "$RUN" 2 4 4 2 &&
MODE=train bash "$RUN" 4 2 4 2
```

#### 8L8E，16 个设备，训练 EP 8

```bash
unset EP EDP_SHARD ENGRAM_ASSETS PREFLIGHT_ONLY DEEPSEEK_V41_HCPRE
export HF_MODEL=/models/DeepSeek-V41-tiny-8L-8E/hf
export VLLM_MODEL=/models/DeepSeek-V41-tiny-8L-8E/vllm
export TRAIN_DATA=/data/gsm8k/train.parquet
export LOG_DIR=/output/deepseek_v41/8l8e
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export GLOBAL_PROMPTS=16 STEPS=3 DEEPSEEK_V41_RUNTIME=compat
RUN=examples/gsm8k/scripts/run_deepseek_v41_parallel.sh

PREFLIGHT_ONLY=1 bash "$RUN" 4 4 8 2 &&
MODE=reload bash "$RUN" 4 4 8 2 &&
MODE=reward_fixture bash "$RUN" 4 4 8 2 &&
MODE=train bash "$RUN" 8 2 8 2
```

### 检查结果

在同一终端查看本次日志。三个阶段应分别出现 `completed reload`、`completed reward_fixture`、`completed train`。

```bash
grep -hE 'completed |reload=0->1|rollout_log_probs_diff_mean|Failed to load weights|Traceback|Non-finite' "$LOG_DIR"/*.log
```

- **重载**。策略版本从 0 切换到 1，参数保持不变。各 rank 的贪心 token 应一致，LogP 最大绝对差不超过 `RELOAD_ATOL`（默认 0.01）。两种模型实测均为 0。
- **人工奖励**。每个提示的 4 条回答按采样序号获得 0、1、2、3 分。每步应有 `reward/mean=1.5`、`train/advantage_min < 0 < train/advantage_max` 和有限且为正的 `train/gradient_norm`。此模式仅用于测试。
- **两种训练模式**。每步 `training/log_probs_valid_tokens` 应为正，`training/rollout_log_probs_diff_mean` 应为有限值，`weight_sync/streaming_acked_buckets` 应等于正数 `weight_sync/streaming_bucket_count`。检查是否出现 NaN、权重加载失败或异常回溯。
- **实测参考**。按有效 token 加权的三步训推 LogP MAE（人工奖励 / 真实奖励）为 4L4E 的 0.003667 / 0.003511 和 8L8E 的 0.004830 / 0.004710。采样会影响结果，这些值仅供对照。真实奖励均为零，本次仅验证流程，不证明收敛。

### 4L4E 八卡并行配置

下表使用 CP=PCP=1。八卡时先分别选择两端的 TP，再用 `DP = 8 / TP` 算出各自的 DP。下表每个单元格都给出了完整的四个参数。

| 训练 DP | 训练 TP | 默认训练 EP | 推理 DP8、TP1 | 推理 DP4、TP2 |
| ---: | ---: | ---: | :--- | :--- |
| 8 | 1 | 1 | `8 1 8 1` | `8 1 4 2` |
| 4 | 2 | 4 | `4 2 8 1` | `4 2 4 2` |
| 2 | 4 | 4 | `2 4 8 1` | `2 4 4 2` |
| 1 | 8 | 4 | `1 8 8 1` | `1 8 4 2` |

在设置好上面的 4L4E 环境变量后，任选一条运行。无需修改 [YAML 配置](configs/deepseek_v41_tiny_gsm8k_8npu.yaml)。

```bash
# 训推并行相同，均为 DP4、TP2
MODE=train STEPS=3 bash "$RUN" 4 2 4 2

# 训推并行不同，训练 DP2、TP4，推理 DP4、TP2
MODE=train STEPS=3 bash "$RUN" 2 4 4 2
```

- **推理 TP 限制**。当前模型只有 2 个 Engram 头，现有推理分片方式要求头数能被 TP 整除。因此 `2 4 4 2` 可用，反过来的 `4 2 2 4` 会在预检时失败。
- **专家并行 EP**。启动脚本按训练 TP 自动选择表中的 EP。EP 使用同一组设备，不再乘入总卡数。训练 TP 大于 1 时需要 EP 大于 1，且 EP 必须整除 4 个路由专家。
- **批量大小**。`GLOBAL_PROMPTS` 默认是 8，必须能被训练 DP 整除。例如训练 DP2 时，每组分到 4 条提示。比较不同拓扑时建议保持全局提示数不变。

### 更换模型规模和镜像

上表只适用于当前 4L4E 模型。更换模型时，把 `HF_MODEL` 和 `VLLM_MODEL` 指向同一策略的两份权重目录，
先执行 `PREFLIGHT_ONLY=1 bash "$RUN" 4 2 4 2`。检查日志里的层数、专家数、EP 和运行模式。
预检通过仅表示配置和文件准备成功。全量模型的显存需求、算子支持和训练精度仍需在目标硬件验证。

- 训练 TP 为 1 时默认 EP 为 1，否则取总卡数与路由专家数的最大公约数。可用 `EP` 和 `EDP_SHARD` 覆盖。
  当前训练方案要求 TP 大于 1 时 EP 也大于 1。词表大小能被 TP 整除时，启动器让 Hyper-Parallel 规划词嵌入和输出层的切分。
- 推理启用 Engram 时，哈希列数为 `engram_n_heads × (engram_max_ngram_size - 1)`。
  DP 组共享表时列数须能被推理 TP 整除。还要满足注意力头数和分组等约束。
- 训练配置中的 `v41_model_mode=validation_crop` 默认使用 `compat`，保留旧 A3 镜像的 HcPre、路由、加载和退出适配。
  只有镜像已修复 HcPre premix 时才可在兼容模式下使用 `DEEPSEEK_V41_HCPRE=native32`。
- `v41_model_mode=full` 或未声明该字段时默认使用 `native`，直接使用镜像内的 vLLM 和 vLLM-Ascend。
  已修复的镜像也可用 `DEEPSEEK_V41_RUNTIME=native` 对减层模型关闭兼容补丁。若旧减层模型缺少模式字段，需先核对导出配置，
  切换 `DEEPSEEK_V41_RUNTIME` 不会改变模型的 Engram 布局。

Engram 资源优先取 `ENGRAM_ASSETS`，其次取训练目录中的 `engram_assets.json`。缺省时由 Hyper-Parallel
从推理目录的嵌套 `text_config` 重建，减层模型沿用导出的桶大小和对齐参数，全量模型使用 `released=True`。
脚本在 `LOG_DIR/runtime` 生成临时配置并链接权重，仅 `compat` 会复制并修改 4 个镜像 Python 文件。
正常退出后只保留日志和编译缓存。同一日志目录一次只运行一个任务。

## 50 步训练配方

| 模型 | Native | Unified | 运行入口 |
| --- | --- | --- | --- |
| Qwen3-4B · 8 NPU | [配置](configs/qwen3_4b_gsm8k_native_50step.yaml) | [配置](configs/qwen3_4b_gsm8k_unified_50step.yaml) | [宿主机 Docker 启动器](scripts/run_qwen3_4b_8npu.sh) · [运行命令](#启动八卡实验) |
| Qwen3-30B-A3B · 16 NPU | [配置](configs/qwen3_30b_a3b_gsm8k_native_16npu.yaml) | [配置](configs/qwen3_30b_a3b_gsm8k_unified_16npu.yaml) | [容器内启动器](scripts/run_qwen3_moe_16npu.sh) · [运行命令](#启动十六卡实验) |

两组实验共用[数据划分](#划分-gsm8k-数据集)和[文件校验](#校验训练集和验证集)流程。训练与验证结果见 [50 步结果](#50-步结果)。

## 其他训练配方

| 任务 | 配置 |
| --- | --- |
| Qwen3-4B，使用 Codex | [Codex GRPO](configs/qwen3_4b_gsm8k_codex_50step.yaml) |
| GSPO，使用内部 runner | [GSPO](configs/qwen3_4b_gsm8k_gspo.yaml) |
| PPO，使用 Critic 与内部 runner | [PPO](configs/qwen3_4b_gsm8k_ppo.yaml) |
| 模型奖励，使用内部 runner | [Reward Model](configs/qwen3_4b_gsm8k_model_reward.yaml) |
| DeepSeek Harness | [DeepSeek Harness](configs/deepseek_multi_turn.yaml) |
| Qwen3-30B-A3B，使用内部 runner | [MoE GRPO](configs/qwen3_30b_a3b_gsm8k_vllm.yaml) |
| Qwen3-30B-A3B，使用 Codex | [MoE Codex](configs/qwen3_30b_a3b_codex_multi_turn.yaml) |

按算法和 agent runner 选择配方，再通过 CLI 覆盖部署相关路径。
Codex 配方保留已有的 50-step 文件名；实际运行步数由 `--train.max_steps` 选择。
路由重放见 [MoE 指南](../../docs/moe_code_agent.zh.md)，
外部 runner 见 [Agentic RL 指南](../../docs/agentic_rl.zh.md)。

## 运行训练

从仓库根目录启动。每步使用 128 道题，每题采样 8 个回答，生成上限为 1,024 token。训练温度为 1，验证在固定的 500 题上贪心生成。

### 划分 GSM8K 数据集

输入目录需要包含 RL 格式的 `train.parquet` 和 `test.parquet`，两者均含 `prompt` 和 `extra_info` 列。从原始训练集和测试集分别抽样：

| 原始文件 | 抽样 | 用途 |
| --- | --- | --- |
| `train.parquet` | 从 7,473 题中抽 6,400 题 | 每步 128 题，50 步使用全部 6,400 题 |
| `test.parquet` | 从 1,319 题中抽 500 题 | 每次验证都使用这 500 题 |

[数据准备脚本](scripts/prepare_50step_data.py)对两个文件分别初始化 `random.Random(42)`，无放回抽样，按抽取顺序写出。训练配置设置了 `data.shuffle: false`。先在仓库根目录设置示例和切分目录：

~~~bash
example=examples/gsm8k
export GSM8K_DATA=/absolute/path/to/gsm8k-6400-500
~~~

已有切分文件时直接进入校验。首次准备数据时执行：

~~~bash
source_data=/absolute/path/to/full-rl-format-gsm8k
mkdir -p "$GSM8K_DATA"
docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/$example/scripts:/scripts:ro" -v "$source_data:/source:ro" \
  -v "$GSM8K_DATA:/prepared" --entrypoint python \
  swr.cn-east-3.myhuaweicloud.com/huawei-hyper-rl/hyper-rl:v0.23.0.post1-code-agent-arm64 \
  /scripts/prepare_50step_data.py /source /prepared
~~~

### 校验训练集和验证集

在宿主机执行以下命令。两个文件都显示 `OK` 即可按相同题目和顺序复现实验。

~~~bash
(cd "$GSM8K_DATA" && sha256sum -c - <<'SHA256'
c6042460fb5167bee9f972177c643ecb7f25c33333d77b852415d04cc0239670  train.parquet
29e894be64353f5d4b2caa445be5b9e33d4e1dfd5c73a0bd337db247013ee29a  test.parquet
SHA256
)
~~~

### 启动八卡实验

完整 Qwen3-4B 采用训练 FSDP8/TP1、rollout DP4 × TP2。两份配方均由 Actor 重算旧策略 log-prob，使用图执行、前缀缓存和 chunked prefill；unified 还启用 Level 3、PIK 和 V4 Attention。

在可用的八张 NPU 上依次执行。每组使用独立的新结果目录，每 5 步保存一次。按本次约 53 GiB/份的记录，每组为十份 checkpoint 预留约 540 GiB 及日志空间。启动脚本选择对应镜像并安装挂载仓库的 RL 运行时。unified 需要修补版 V4 wheel，可用仓库的[构建脚本](../../docker/build_v4_wheel.sh)生成。[镜像说明](../../docker/README.zh.md)

~~~bash
export GSM8K_MODEL=/absolute/path/to/Qwen3-4B
runs=/absolute/path/to/results
GSM8K_RESULTS="$runs/native" "$example/scripts/run_qwen3_4b_8npu.sh" native

export V4_WHEEL=/absolute/path/to/flash_attn_npu-0.5.0+hpbi1-cp312-cp312-linux_aarch64.whl
GSM8K_RESULTS="$runs/unified" "$example/scripts/run_qwen3_4b_8npu.sh" unified
~~~

离线运行时可设置 `EXTRA_WHEELS`，指向包含 `peft==0.21.2` 和 `accelerate==1.12.0` 两个 wheel 的目录。日志写入 `$GSM8K_RESULTS/train.log`，实际解析配置位于 `checkpoints/effective_config.json`。冒烟检查可在命令末尾加 `--train.max_steps=3`。

### 启动十六卡实验

在已安装 Hyper-RL、vLLM-Ascend 0.30 及所需算子的容器内，从仓库根目录依次运行。完整 Qwen3-30B-A3B 使用训练 FSDP8/TP2/EP8，rollout DP8/TP2/EP16。两份配方均启用 decode 全图，每个 engine 最大并发 128。启动器在 `GSM8K_RESULTS` 下为每次运行创建单独目录。

~~~bash
export GSM8K_MODEL=/models/Qwen3-30B-A3B
export GSM8K_DATA=/data/gsm8k-6400-500
export GSM8K_RESULTS=/results
runner=examples/gsm8k/scripts/run_qwen3_moe_16npu.sh
bash "$runner" native 50
bash "$runner" unified 50
~~~

短跑可将 `50` 改为 `2`。Native 默认关闭 R3；给 native 命令追加 `--train.router_replay.mode=R3` 即可验证路由回放。每次训练的 `train.log` 都记录 Actor 与 rollout 的采样 token 概率差，运行信息和设备采样分别写入 `run-info.txt` 和 `resources.log`。

## 50 步结果

### Qwen3-4B

两组均在八张 NPU 上完成了 50 步单轮 GRPO 训练，使用规则奖励，并在相同的 500 道题上贪心评估。Native 使用 vLLM 0.23，Unified 使用 vLLM 0.30。

| 指标 | Native | Unified |
| --- | ---: | ---: |
| 初始验证答对 | 179/500（35.8%） | 195/500（39.0%） |
| 第 50 步验证答对 | 472/500（94.4%） | 465/500（93.0%） |
| 第 41–50 步平均训练秒/步 | 89.08 | 116.61 |
| 第 41–50 步 rollout 输出 tokens/s | 12,219 | 11,184 |

训练步计时包含 rollout、训练和权重发布，评估与 checkpoint 另外计时。输出吞吐按区间总输出 token 数除以总生成时间计算。unified 第 5、25 步的独立复核分别覆盖 380,967、211,810 个响应 token，两次全词表 logits 最大绝对差均为 0。对同一份 unified step 50 权重独立冷启动复评三次，均为 465/500，均值 93.0%，样本标准差为 0，500 题的回答文本与逐题 reward 均一致。该复评衡量固定权重的评估重复性。两条训练曲线各来自一次独立训练。

![Qwen3-4B 在 GSM8K 上的训练和验证 reward](images/qwen3_4b_gsm8k_reward.png)

### Qwen3-30B-A3B

第 50 步，native 和 unified 均答对 468/500（93.6%）。两组每个训练步均有有效的概率对照，unified 在全部 50 步的采样 token 最大绝对 log-prob 差均为 0。50 步平均训练耗时分别为 248.25 秒/步和 371.61 秒/步。

![Qwen3-30B-A3B 在 GSM8K 上的 50 步训练 reward 和验证准确率](images/qwen3_30b_a3b_gsm8k_reward.png)

## 奖励与 Agent 交互

规则奖励由 `agent.py::compute_gsm8k_reward()` 实现。
它从生成文本中提取答案，并与数据集答案比较。
模型奖励配方改用其配置的奖励模型。

通过所选 YAML 配方配置多轮交互、聊天模板、
轮次上限及观察预算，也可使用 CLI 覆盖本次运行的这些设置。

rollout 配置见 [vLLM 指南](../../docs/vllm_rollout.zh.md)。
