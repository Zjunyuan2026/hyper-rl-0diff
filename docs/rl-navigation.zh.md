# Hyper-RL 功能导航

[English](rl-navigation.md) | **简体中文**

路径相对 ``；`tests/ut/` 相对仓库根目录。

| 功能 | 配置/入口 | 实现 | 验证 |
| --- | --- | --- | --- |
| [计算并行与参数分片](architecture.zh.md#计算并行与参数分片) | `train.world_size`, `train.accelerator`, `train.fsdp_config` | `hyper_rl/config/parallel.py` | `tests/ut/trainer/test_parallel.py` |
| 构建与支持矩阵 | `scripts/train_rl.py`、本次 YAML | `hyper_rl/config/loader.py`、`hyper_rl/config/`、`hyper_rl/trainer/build.py` | `tests/ut/trainer/test_config_runtime.py` |
| 显式替换规则 | `train.plan_overrides`、角色 overrides | `hyper_rl/config/resolve.py`、`hyper_rl/workers/adapters/qwen3.py` | `test_qwen3_master.py`、`test_moe_config.py` |
| 同步训练 | 默认执行模式 | `hyper_rl/trainer/sync.py` | `test_trainer_orchestration.py` |
| 分离异步 | `async_training` | `hyper_rl/trainer/fully_async.py`、`hyper_rl/async_runtime/producer.py` | `tests/ut/fully_async/` |
| 共卡异步 | `colocate_async` | `hyper_rl/trainer/colocate_async.py`、`hyper_rl/async_runtime/colocated.py` | `tests/ut/colocate_async/` |
| GRPO/PPO/GSPO | `algorithm.name` | `hyper_rl/algorithm/`、`hyper_rl/workers/actor.py`、`critic.py` | `tests/ut/algorithm/`、`policy/` |
| 概率、目标、bootstrap | `old_log_prob_source`、算法需求 | `hyper_rl/workers/targets.py`、`hyper_rl/data/experience.py` | 目标顺序、概率身份及 PPO 测试 |
| 共享优化器与驻留 | `train.optimizer`、`train.fsdp_config`、`train.offload_during_rollout` | `hyper_rl/workers/engine/` | optimizer precision、phase offload、checkpoint 测试 |
| 动态 batching / DP balance | 三类 token budget、`balance_dp_tokens` | `hyper_rl/workers/input/` | 分批预算、梯度、行顺序测试 |
| Agent 及真实轨迹 | `agentic`、examples | `hyper_rl/agentic/`、`hyper_rl/data/` | `tests/ut/agentic/`、`data/` |
| native-vLLM | `model_implementation: native` | `hyper_rl/rollout/vllm.py`、`vllm_plugin.py` | rollout runtime、plugin、sampler 测试 |
| full_gather IPC/HCCL | weight_sync、deployment | `hyper_rl/weight_sync/` | transaction、transport、worker 和 MoE 映射测试 |
| RM | `reward_model` | `hyper_rl/reward_model/runtime.py` | `tests/ut/reward_model/` |
| Teacher / OPD / MOPD | `distillation` | `hyper_rl/distillation/`、`hyper_rl/algorithm/distillation.py` | `tests/ut/distillation/` |
| MoE R3 | `train.router_replay.mode` | `hyper_rl/workers/adapters/router_*`、`hyper_rl/rollout/router_capture.py` | router replay 与 MoE 测试 |
| 保存与恢复 | `train.checkpoint` | `hyper_rl/trainer/checkpoint.py`、`hyper_rl/async_runtime/protocol.py` | schema、精度、拓扑、版本、RNG 与 buffer 恢复测试 |

设备测试入口位于 `tests/st/`；使用前按[系统测试说明](../README.zh.md#系统测试)分配设备。
详见[运行时架构](../docs/architecture.zh.md)和[native-vLLM 合同](../docs/vllm_rollout.zh.md)。
