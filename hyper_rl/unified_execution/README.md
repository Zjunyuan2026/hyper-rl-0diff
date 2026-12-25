# Ascend BF16 训推一致性使用指南

在 Hyper-RL 的同步 GRPO 中，训练和推理各自构建 HyperParallel（HP）模型。vLLM 继续负责排队、分页 KV、前缀复用、分块 Prefill、图回放和采样。验收时，固定策略版本、token 前缀、逻辑位置和实际采样动作，检查三份原始 FP32 logprob 的位模式。

- **R** 是 vLLM 在采样时保留的原始分数。
- **O** 是 Actor 在更新前、关闭梯度后独立重算的分数。
- **T** 是 GRPO 损失实际使用的带梯度前向分数。

[实现原理和代码地图](docs/architecture.md) · [Qwen3 详细推导](../../docs/unified_execution_guide.md) · [DS4.1 算子与并行](docs/deepseek_v41.md) · [A2 记录](docs/deepseek_v41_roadmap.md)

## 1. 选择配方

从完整 YAML 开始。表中的卡数指总设备数，跨节点时按集群启动器分配。`torchrun` 只启动训练进程，Hyper-RL 负责启动 vLLM。

| 模型与入口 | 训练 | 推理 | 使用场景 |
| --- | --- | --- | --- |
| [Qwen3-4B 双卡](../../examples/consistency/configs/qwen3_4b_rl.yaml) | TP2、SP | TP2 | 完整 Dense 权重，两步验收 |
| [Qwen3-4B 八卡](../../examples/gsm8k/configs/qwen3_4b_gsm8k_unified_50step.yaml) | TP1、稠密分片 8 | DP4、TP2 | 跨 TP 的长配方 |
| [Qwen3-30B-A3B 前四层](../../examples/consistency/configs/qwen3_moe_4l_rl.yaml) | TP4、SP、EP4 | DP2、TP2、EP4 | 四卡检查静态图和权重发布，另有 [CP/PCP 配方](../../examples/consistency/configs/qwen3_moe_4l_cp_rl.yaml) |
| [Qwen3-30B-A3B 完整模型](../../examples/gsm8k/configs/qwen3_30b_a3b_gsm8k_unified_16npu.yaml) | TP2、EP8 | DP8、TP2、EP16 | 16 卡配方，单机四卡结果不能代替此项验收 |
| [DS4.1 A2 双卡](../../examples/gsm8k/configs/deepseek_v41_unified_2npu.yaml) | DP2、EP2、VP1 | DP2、EP2 | 共卡，IPC，休眠 Level 1 |
| [DS4.1 A2 四卡](../../examples/gsm8k/configs/deepseek_v41_unified_4npu.yaml) | 0、1 卡，DP2、EP2 | 2、3 卡，DP2、EP2 | 分卡，HCCL，训练进程数为 2 |
| [DS4.1 A2 八卡](../../examples/gsm8k/configs/deepseek_v41_unified_8npu.yaml) | DP2、CP4、EP8、VP8，稠密分片 8 | DP8、EP8 | 共卡，IPC，休眠 Level 2 |

DS4.1 限定 910B4 上的裁剪文本模型、BF16、TP1、推理 PCP1。训练逻辑 DP 由 HP 从进程数和计算网格推导。EP、VP 共用已有设备。`train.fsdp_config` 单独描述参数分片，分片度不再乘到进程数里。各配方的验证边界见[并行和验收记录](docs/deepseek_v41_roadmap.md)。

## 2. 准备运行环境

1. 在仓库根目录按 [Docker 说明](../../docker/README.md)安装运行时和 vLLM 插件，使用[固定 HP wheel](../../.artifacts/manifest.json)。当前 A2 配套环境为 CANN 9.2.1、PyTorch 2.10.0、torch-npu 2.10.0.post7、vLLM 和 vLLM-Ascend 0.30.0。训练进程、服务和 worker 必须使用同一份 Hyper-RL。
2. Qwen3 需要带 canonical rowsum 修复的 `flash_attn_npu-0.5.0+hpbi1`。按[示例准备步骤](../../examples/consistency/README.md)挂载权重和 GSM8K，前四层 MoE 可用[裁剪脚本](../../examples/consistency/scripts/prepare_checkpoint.py)生成。
3. DS4.1 需要[训练目录和增量推理目录](models/deepseek_v41/README.md#在正式-synctrainer-中按桶发布)。二者使用同一初始权重、tokenizer 和 Engram 资产。设置 `HYPER_RL_V41_TRAIN_VENDOR`、`HYPER_RL_V41_ROLLOUT_VENDOR`，分别加载连续和分页 SparseFlashMLA。检查 SHMEM 网卡、HCCL 缓冲、共享内存和主机注册额度。
4. [补丁清单](patches/README.md)给出构建树和依赖。A2 对齐方案使用 `train-aligned`、`paged-aligned`、`indexer`、`indexer-stride`。`mega-moe` 只给 CANN MegaMoE 使用。运行 `python -m hyper_rl.unified_execution.patches` 只列举补丁，运行时不会自动修改第三方包。

## 3. 统一组件配置

三个模型共用 `consistency` 区块。以 Qwen3-30B-A3B 为例，完整 YAML 还包含模型路径、HP 替换计划、调度和发布设置。

```yaml
consistency:
  schema_version: 1
  mode: batch_invariant
  attention_backend: flash_attention_npu_v4
  moe_backend: all_gather
  batch_invariant:
    provider: torch_npu_level3
    fill_uninitialized_memory: false
```

| `model.name` | `attention_backend` | `moe_backend` 选择 | HP 训练组件 |
| --- | --- | --- | --- |
| `qwen3` | `flash_attention_npu_v4` | `none` | GQA、PIK 行投影，普通 MLP |
| `qwen3_moe` | `flash_attention_npu_v4` | EP1 为 `local`，EP>1 默认 `all_gather`，可选 `all_gather_rs` | GQA、PIK、HP GroupedExperts，两端共用专家 FFN |
| `deepseek_v41` | `sparse_flash_mla` | EP1 为 `local`，EP>1 默认 `mc2`，可选 `cann_megamoe` | HP 融合工厂，EP1 用 GMM，多卡用 Hyper-Multicore MegaMoE Push |

`moe_backend` 指定推理专家执行方式。DS4.1 的值必须与增量目录 `config.json` 一致。Qwen3 经 `rollout.vllm.expert_parallel_size` 指定 HP 分片，不打开 vLLM 自己的专家切分。DS4.1 多卡由 vLLM 建立 DP=EP 的通信组，需要 `enable_expert_parallel: true`。

- Qwen3 使用 `train.plan_overrides` 显式声明替换。`num_leaves: auto` 在训练和推理构建之前共同解析。`all_gather_rs` 只用于推理 TP>1、SP 关闭、EP 包含多个完整连续 TP 组的配置。它减少结果回传范围，对专家输入的收集量没有影响。
- DS4.1 使用 `model.training_backend: deepseek_v41_ascend_bf16`、`model.indexer_backend: cann` 和 `train.plan_overrides: []`。`model.engram_storage: shared_host` 让同机训练 VP 和推理 UVA 共享冻结大表，`device` 可用于对照。完整 Decode 图选择 `FULL_DECODE_ONLY`、`mode: 0`、至少一次预热，关闭异步调度和嵌套 MoE 局部图。
- 所有数值配方均设 `rollout.vllm.batch_invariant: false`，不要设置 `VLLM_BATCH_INVARIANT=1`。Level 3 由 HP 统一设置。`sleep_level` 控制内存生命周期，与数值确定性等级无关。

## 4. 先验收，再启动常规训练

在已准备好设备、数据和算子的仓库根目录运行。下面的双卡示例可替换为表中其他 YAML，同时调整可见卡和训练进程数。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
recipe=examples/consistency/configs/qwen3_4b_rl.yaml
torchrun --standalone --nproc-per-node=2 examples/consistency/scripts/run_consistency.py \
  "$recipe" --audit-actions --report /results/qwen3_4b/consistency.json
```

DS4.1 八卡共卡可用同一入口。四卡分离时只让训练进程看到训练卡，另在 YAML 指定推理卡。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HCCL_BUFFSIZE=384
recipe=examples/gsm8k/configs/deepseek_v41_unified_8npu.yaml
torchrun --standalone --nproc-per-node=8 examples/consistency/scripts/run_consistency.py \
  "$recipe" --train.max_steps=2 --audit-actions --report /results/ds41/consistency.json
```

[验收脚本](../../examples/consistency/scripts/run_consistency.py)默认检查 R 与 O 的最大、平均绝对差。`--audit-actions` 进一步在每次参数更新前对 R、O、T 做逐位检查。它要求从头启动、每步记录诊断、`old_log_prob_source: actor`、原始分数、每轮只更新一次。检查报告须同时满足 `passed: true`、`audit_actions: true`、逐步 `audited_actions > 0`、`bit_mismatches: 0`，并核对 `sampled_version`。

常规训练用 `torchrun --standalone --nproc-per-node=8 scripts/train_rl.py "$recipe"` 启动上述八卡配置。常规入口不安装诊断钩子。验收通过只覆盖被检查版本上的有效采样动作。判断学习是否发生，还要检查奖励分布、梯度和更新后重新采样的结果。测性能时关闭动作审计。

## 5. 当前验收边界

- Qwen3-4B 完整模型和 Qwen3-30B-A3B 前四层分别用双卡、四卡运行两轮同步 GRPO，启用 `FULL_AND_PIECEWISE` 并确认回放。两组各 256 个有效动作三路逐位一致。短回答的 GSM8K 规则奖励均为零，不能据此判断训练收益。
- 同一套四层 Qwen3-MoE 配方用[组内测试奖励](../../tests/st/_deepseek_v41_reward_fixture.py)单独验收 `all_gather` 和 `all_gather_rs`。每条路径都完成两轮非零更新与发布，各 256 个动作逐位一致。训练为 TP4、SP、EP4，推理为 DP2、TP2、EP4。
- DS4.1 四层裁剪模型的四卡分卡回归通过 5 次非零更新、960 个动作。八卡共卡回归通过 32 次非零更新、6,144 个动作和 256 次 Level 2 休眠与唤醒。两种部署均验证了共享 Engram、完整 Decode 图和分桶发布。[详细记录](docs/deepseek_v41_roadmap.md)区分了真实任务奖励与合成压力测试。
- 这些结果不覆盖 16 卡完整 Qwen3-30B-A3B、完整 DS4.1 权重、A5 低精度、跨节点吞吐或所有并行度组合。

## 6. 失败时先定位哪一段

| 现象 | 首先核对 |
| --- | --- |
| 模型尚未启动就报错 | 注册名与 `model.name`、两端分片度、组件选择、checkpoint 元数据、vendor 和 wheel |
| 第一次 Prefill 正常，分块或 Decode 后出现位差 | 按请求恢复绝对位置，检查页表、缓存命中长度、SWA 计算块和 TopK 截止处同分 |
| 更换 TP、EP 或加入另一条请求后出现位差 | PIK 叶数、TP 副本归属、空来源是否参与通信、加权顺序和权重版本 |
| 更新后第一条请求开始偏离 | 桶确认、权重原址写入、派生权重刷新、旧前缀失效和休眠后映射 |
| 报告有零差值却没有学习 | 确认实际动作非空、独立重算、组内奖励有差异、梯度非零且参数发生变化 |
