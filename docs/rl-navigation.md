# Hyper-RL Feature Navigation

**English** | [简体中文](rl-navigation.zh.md)

Paths are relative to ``; `tests/ut/` is relative to the repository root.

| Feature | Configuration / entry point | Implementation | Validation |
| --- | --- | --- | --- |
| [Compute and storage meshes](architecture.md#compute-and-storage-meshes) | `train.world_size`, `train.accelerator`, `train.fsdp_config` | `hyper_rl/config/parallel.py` | `tests/ut/trainer/test_parallel.py` |
| Construction and support matrix | `scripts/train_rl.py`, this run's YAML | `hyper_rl/config/loader.py`, `hyper_rl/config/`, `hyper_rl/trainer/build.py` | `tests/ut/trainer/test_config_runtime.py` |
| Explicit replacement rules | `train.plan_overrides`, role overrides | `hyper_rl/config/resolve.py`, `hyper_rl/workers/adapters/qwen3.py` | `test_qwen3_master.py`, `test_moe_config.py` |
| Synchronous training | Default execution mode | `hyper_rl/trainer/sync.py` | `test_trainer_orchestration.py` |
| Disjoint asynchronous training | `async_training` | `hyper_rl/trainer/fully_async.py`, `hyper_rl/async_runtime/producer.py` | `tests/ut/fully_async/` |
| Colocated asynchronous training | `colocate_async` | `hyper_rl/trainer/colocate_async.py`, `hyper_rl/async_runtime/colocated.py` | `tests/ut/colocate_async/` |
| GRPO/PPO/GSPO | `algorithm.name` | `hyper_rl/algorithm/`, `hyper_rl/workers/actor.py`, `critic.py` | `tests/ut/algorithm/`, `policy/` |
| Probabilities, targets, and bootstrap | `old_log_prob_source`, algorithm requirements | `hyper_rl/workers/targets.py`, `hyper_rl/data/experience.py` | Target ordering, probability identity, and PPO tests |
| Shared optimizer and residency | `train.optimizer`, `train.fsdp_config`, `train.offload_during_rollout` | `hyper_rl/workers/engine/` | Optimizer precision, phase offload, and checkpoint tests |
| Dynamic batching / DP balance | Three token-budget types, `balance_dp_tokens` | `hyper_rl/workers/input/` | Batch budget, gradient, and row-order tests |
| Agent and actual trajectories | `agentic`, examples | `hyper_rl/agentic/`, `hyper_rl/data/` | `tests/ut/agentic/`, `data/` |
| Native-vLLM | `model_implementation: native` | `hyper_rl/rollout/vllm.py`, `vllm_plugin.py` | Rollout runtime, plugin, and sampler tests |
| full_gather IPC/HCCL | weight_sync, deployment | `hyper_rl/weight_sync/` | Transaction, transport, worker, and MoE mapping tests |
| RM | `reward_model` | `hyper_rl/reward_model/runtime.py` | `tests/ut/reward_model/` |
| Teacher / OPD / MOPD | `distillation` | `hyper_rl/distillation/`, `hyper_rl/algorithm/distillation.py` | `tests/ut/distillation/` |
| MoE R3 | `train.router_replay.mode` | `hyper_rl/workers/adapters/router_*`, `hyper_rl/rollout/router_capture.py` | Router replay and MoE tests |
| Save and resume | `train.checkpoint` | `hyper_rl/trainer/checkpoint.py`, `hyper_rl/async_runtime/protocol.py` | Schema, precision, topology, version, RNG, and buffer recovery tests |
| Qwen3 共享架构 | `consistency: {schema_version: 1, mode: architecture}` | `hyper_rl/unified_execution/`；共用公开 builder、`train.plan_overrides` 和 TP/SP | `tests/ut/unified_execution/test_contract.py`、`examples/consistency/scripts/run_qwen3_moe_consistency_docker.sh` |
| Qwen3-MoE 共享架构 | `examples/consistency/configs/qwen3_moe_4l_rl.yaml` | `hyper_rl/unified_execution/models/` 描述模型，复用公共 builder、HP TP/SP/EP 和 GroupedExperts；训练动态 EP，推理使用 vLLM-Ascend 路由打包与 HP 专家计算，按槽位顺序合并并支持图捕获 | `tests/ut/unified_execution/test_contract.py`、`tests/ut/unified_execution/test_weights.py`、`examples/consistency/scripts/run_qwen3_moe_consistency_docker.sh` |
| Prefill 分段图 | `compilation_config.mode: 3`、`cudagraph_mode: FULL_AND_PIECEWISE` | `hyper_rl/unified_execution/vllm/entrypoints.py`；HP forward 进入 vLLM 分段编译 | `examples/consistency/scripts/run_qwen3_moe_consistency_docker.sh` |
| Level 3 batch invariant | `consistency.mode: batch_invariant`；provider=`torch_npu_level3`，fill=false | `hyper_rl/unified_execution/batch_invariant.py`；Trainer 与推理 worker 独立初始化和核验 | `tests/ut/unified_execution/test_contract.py`、`tests/ut/rollout/test_unified_runtime.py`、两步 RL 示例 |
| 独立 PIK | `PikPlan` / `prepare_pik` / `pik_linear`；不自动替换模型 | `hyper_parallel/components/parallelism_invariant/row_parallel_linear/`；Level 3 BMM、Triton 固定树、HCCL 搬运 | `tests/ut/components/test_parallelism_invariant.py`、`tests/ut/unified_execution/test_model.py`、`tests/st/test_unified_execution.py`；详见 Unified Execution README |
| Dense Qwen3 PIK | `examples/consistency/configs/qwen3_4b_rl.yaml`；两端共用 plan_overrides | `unified_execution/modules/row_parallel_linear.py`、`execution_plan.py`；HP 参数切分与 PIK 固定规约/SP 输出 | `tests/ut/unified_execution/test_model.py`、`examples/consistency/scripts/run_qwen3_moe_consistency_docker.sh`；详见 Unified Execution README |
| Qwen3-MoE 普通行 PIK | `examples/consistency/configs/qwen3_moe_4l_rl.yaml` | 复用 `modules/grouped_query_attention.py` / `modules/row_parallel_linear.py`；仅 attention o_proj，专家内部无 PIK/ETP | `tests/ut/unified_execution/test_model.py`、`tests/st/test_unified_execution.py`、两步 RL 示例；详见 Unified Execution README |
| 替换组合的梯度验收 | 同前向原生 VJP、局部参考与真实更新；CP 另有逐参数对照，PP/ETP 未接入 | `modules/row_parallel_linear.py` 保留非 SP 的原生 dY SUM；独立 PIK 合同不变 | `tests/st/_context_parallel_model.py` |
| 共享 V4 attention | `consistency.attention_backend: flash_attention_npu_v4`；`native` 使用原生 eager Attention | `hyper_rl/unified_execution/ops/attention/flash_attention_v4.py` 数值调用；`hyper_rl/unified_execution/training/grouped_query_attention.py` mask/梯度接入；`hyper_rl/unified_execution/vllm/attention/backend_v4.py` paged KV/图元数据 | `tests/ut/unified_execution/test_attention.py`、`tests/ut/unified_execution/test_attention_backend.py`、`tests/st/test_unified_execution.py` |

Device-test entry points reside in `tests/st/`; allocate devices following the [system test instructions](../README.md#system-tests) before running them.
See the [runtime architecture](../docs/architecture.md) and [native-vLLM contract](../docs/vllm_rollout.md).

Unified execution, supported topologies and reproducible experiments are documented in the
[unified execution guide](../docs/unified_execution_guide.md) and
[MoE implementation](../docs/unified_execution_guide.md#moe-与专家并行).

Training CP consistency is described in [Unified Execution](../docs/unified_execution_guide.md#训练-attention-与-cp).
Its explicit recipe is [qwen3_moe_4l_cp_rl.yaml](../examples/consistency/configs/qwen3_moe_4l_cp_rl.yaml); see [CP contracts](../tests/ut/unified_execution/test_attention.py).

Inference PCP is configured independently through `rollout.vllm.context_parallel_size`;
see the [PCP contract](../docs/unified_execution_guide.md#推理-attention-与-pcp),
[explicit recipe](../examples/consistency/configs/qwen3_moe_4l_cp_rl.yaml),
[CPU contracts](../tests/ut/unified_execution/test_model.py).

HP EP groups are derived from the full DP×PCP×TP domain using `rollout.vllm.expert_parallel_size`;
see the [cross-PCP EP recipe](../examples/consistency/configs/qwen3_moe_4l_cp_rl.yaml)
and [domain and acceptance design](../docs/unified_execution_guide.md#专家域与权重所有权).
For the implemented role-specific EP paths, see the
[MoE numerical and transport contract](../docs/unified_execution_guide.md#moe-与专家并行).

## Unified MoE EP transports

- The Actor plan selects the HP `GroupedExperts` module family.
- [Training MoE](https://github.com/mindspore-ai/hyper-parallel/blob/cb2dabb516bcbbb8a46a6abf62f29cd1f0b3f08d/hyper_parallel/components/modules/moe/grouped_experts/grouped_experts.py) applies native token unpermute after HP returns the expert slots.
  [Native rollout experts](../hyper_rl/unified_execution/vllm/moe/all_gather.py) run native routing
  and GEMMs, then return unweighted expert slots to their source rows for ordered combination.
  [Graph registration](../hyper_rl/unified_execution/vllm/moe/grouped_experts.py) registers the shared EP backend and passes each layer’s published weights as graph inputs.
- Checks include the [role contract](../tests/ut/unified_execution/test_unified_ep.py),
  [row ownership and FP32 slot order](../tests/ut/unified_execution/test_unified_ep.py).
- Boundaries: [MoE execution contract](../docs/unified_execution_guide.md#数值契约).
