# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Exercise BF16 training roles and TP1 parallel layouts through the Trainer runtime."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from hyper_parallel.components.ops import ops
from hyper_parallel.distributed.mesh import ParallelTopologySpec, resolve_parallel_layout
from hyper_parallel.models import HyperAutoModelForCausalLM

from hyper_rl.algorithm import build_algorithm
from hyper_rl.config.loader import load_config
from hyper_rl.config.parallel import training_layout
from hyper_rl.config.resolve import build_runtime_config
from hyper_rl.config.validate import validate_config
from hyper_rl.unified_execution.models.deepseek_v41 import training
from hyper_rl.unified_execution.models.deepseek_v41.engram import validate_engram_tables
from hyper_rl.unified_execution.models.deepseek_v41.rollout import reload_incremental_state
from hyper_rl.weight_sync.transfer import WeightSource
from tests.support.repo_paths import repo_root


@pytest.fixture
def recipe(tmp_path: Path):
    """Resolve a single-role checkpoint without vLLM or NPU dependencies."""
    path = repo_root(__file__) / "examples/gsm8k/configs/deepseek_v41_tiny_gsm8k_8npu.yaml"
    config = load_config(str(path), [])
    (tmp_path / "config.json").write_text(json.dumps({
        "architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v4",
        "num_hidden_layers": 4, "n_routed_experts": 16, "num_experts_per_tok": 6,
        "head_dim": 512, "num_key_value_heads": 1, "sliding_window": 128,
        "index_topk": 512, "scoring_func": "sqrtsoftplus",
    }), encoding="utf-8")
    config["model"].update(weights_path=str(tmp_path), tokenizer_path=str(tmp_path),
                           training_backend="deepseek_v41_ascend_bf16")
    config["train"]["plan_overrides"] = []
    config["train"].update(world_size=1, activation_checkpoint="off", reference_cpu_offload=False)
    config["train"]["fsdp_config"]["dp_shard_size"] = 1
    config["rollout"]["vllm"].update(data_parallel_size=1, model_path=str(tmp_path))
    return config


@pytest.mark.parametrize("reference", [False, True])
def test_hp_role_selection(recipe, reference):
    """Keep the HP recipe explicit and preserve FP32-only parameters under HSDP."""
    runtime = build_runtime_config(recipe, reference=reference)
    assert runtime.model.callable is training.build_training_model
    assert runtime.model.torch_dtype == "bfloat16"
    assert runtime.fsdp_config.mix_precision.custom_params == {
        "model.layers.*." + name: {"param_dtype": "float32"}
        for name in ("attn_hc.*", "ffn_hc.*", "mlp.gate.bias")
    }
    del recipe["model"]["training_backend"]
    native = build_runtime_config(recipe, reference=reference)
    assert native.model.callable == HyperAutoModelForCausalLM.from_pretrained
    assert not native.fsdp_config.mix_precision.custom_params


def test_explicit_cann_indexer(recipe, tmp_path):
    """Keep the HP choice explicit, validate the paired paged dimensions for both roles."""
    assert build_runtime_config(recipe).model.indexer_backend == "native"
    recipe["model"]["indexer_backend"] = "auto"
    with pytest.raises(ValueError, match="indexer_backend"):
        build_runtime_config(recipe)
    recipe["model"]["indexer_backend"] = "cann"
    with pytest.raises(ValueError, match="index heads"):
        build_runtime_config(recipe)
    path = tmp_path / "config.json"
    fields = json.loads(path.read_text(encoding="utf-8"))
    fields.update(index_n_heads=8, index_head_dim=128)
    path.write_text(json.dumps(fields), encoding="utf-8")
    for reference in (True, False):
        assert build_runtime_config(recipe, reference=reference).model.indexer_backend == "cann"
    del recipe["model"]["training_backend"]
    with pytest.raises(ValueError, match="indexer_backend"):
        build_runtime_config(recipe)


def test_actor_rejects_incompatible_indexer(monkeypatch):
    """An independent Actor OPP must also pass the LI tie check before serving scores."""
    model = torch.nn.Linear(2, 2)
    model.model = SimpleNamespace(layers=[])
    model.config = SimpleNamespace(index_n_heads=8)
    original = ops.get_backends()
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_name=lambda: "Ascend910B4"), raising=False)
    monkeypatch.setattr(training, "initialize_batch_invariant", Mock())
    monkeypatch.setattr(HyperAutoModelForCausalLM, "from_pretrained", Mock(return_value=model))
    check = Mock(side_effect=RuntimeError("tie check failed"))
    monkeypatch.setattr(training, "verify_indexer_order", check)
    with pytest.raises(RuntimeError, match="tie check failed"):
        training.build_training_model("fixture", torch_dtype="bfloat16", indexer_backend="cann")
    check.assert_called_once_with(torch.device("cpu"), 8)
    assert ops.get_backends() == original


@pytest.mark.parametrize("heads,alignment", [(16, 16), (32, 8), (64, 4), (128, 2)])
def test_cp_query_alignment(heads, alignment):
    """Use the same multi-query tile as Arch22 and retain complete compressed pairs."""
    assert training.cp_query_alignment(heads) == alignment


def test_full_config_preflight(recipe, tmp_path, monkeypatch):
    """Validate the public Trainer configuration, including the unmodified native HP replacement targets."""
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: SimpleNamespace(type="npu"))
    for split in ("train", "test"):
        path = tmp_path / f"{split}.parquet"
        path.touch()
        recipe["data"][f"{split}_path"] = str(path)
    recipe["train"].update(prompt_batch_size=2, response_mini_batch_size=4)
    recipe["rollout"]["num_return_sequences"] = 2
    validate_config(recipe, build_algorithm(recipe["algorithm"]))
    del recipe["model"]["training_backend"]
    with pytest.raises(ValueError, match="multi-rank Trainer"):
        validate_config(recipe, build_algorithm(recipe["algorithm"]))
    source = repo_root(__file__) / "examples/gsm8k/configs/deepseek_v41_tiny_gsm8k_8npu.yaml"
    recipe["train"]["plan_overrides"] = load_config(str(source), [])["train"]["plan_overrides"]
    runtime = build_runtime_config(recipe)
    assert len(runtime.plan_overrides) == len(recipe["train"]["plan_overrides"])


@pytest.mark.parametrize("field,value,message", [
    ("model.training_backend", "typo", "model.training_backend"),
    ("train.accelerator.tp_size", 2, "TP=1"),
    ("train.accelerator.ep_size", 2, "ep_size"),
    ("train.accelerator.cp_size", 3, "CP=1, 2 or 4"),
    ("train.fsdp_config.edp_shard_size", 2, "edp_shard_size=1"),
    ("train.accelerator.vp_size", 2, "vp_size"),
    ("train.accelerator.vp_size", True, "vp_size must be a positive"),
    ("train.fsdp_config.mix_precision.param_dtype", "float16", "BF16"),
    ("train.token_log_probs_mode", "selected_chunked", "dense"),
    ("train.plan_overrides", [{"match": "model.layers.*"}], "plan_overrides"),
    ("rollout.vllm.batch_invariant", True, "Level 3"),
])
def test_fail_before_loading(recipe, field, value, message):
    """Incompatible topologies or precision must not silently select a different compute path."""
    section = recipe
    *parents, key = field.split(".")
    for name in parents:
        section = section[name]
    section[key] = value
    with pytest.raises(ValueError, match=message):
        build_runtime_config(recipe)


def test_engram_vp_overlaps_dp_cp(recipe, tmp_path):
    """Use HP's VP group within the eight training ranks without multiplying the Actor batch."""
    recipe["train"]["world_size"] = 8
    recipe["train"]["accelerator"].update(cp_size=4, ep_size=8, vp_size=8)
    recipe["rollout"]["vllm"]["data_parallel_size"] = 8
    with pytest.raises(ValueError, match="requires Engram layers"):
        build_runtime_config(recipe)
    path = tmp_path / "config.json"
    fields = json.loads(path.read_text(encoding="utf-8"))
    fields.update(v41_engram_layer_ids=[1], v41_engram_num_embeddings=[87], engram_n_heads=2)
    path.write_text(json.dumps(fields), encoding="utf-8")
    runtime = build_runtime_config(recipe)
    assert runtime.accelerator.vp_size == 8
    assert runtime.training.global_batch_size == 2 * recipe["train"]["prompt_batch_size"]
    del recipe["model"]["training_backend"]
    with pytest.raises(ValueError, match="Engram VP requires"):
        build_runtime_config(recipe)


@pytest.mark.parametrize("world,shard", [(8, 1), (8, 2), (8, 4), (8, 8), (16, 8)])
def test_hp_compute_and_parameter_meshes_are_independent(recipe, world, shard):
    """The online 16-rank recipe and its A2 variants must resolve identically in RL and HP."""
    train = recipe["train"]
    train.update(world_size=world, prompt_batch_size=3)
    train["accelerator"].update(cp_size=4, ep_size=8)
    train["fsdp_config"]["dp_shard_size"] = shard
    recipe["rollout"]["vllm"]["data_parallel_size"] = world
    runtime = build_runtime_config(recipe)
    hp = resolve_parallel_layout(ParallelTopologySpec.from_config(runtime), world)
    assert training_layout(train) == hp
    assert hp.dp_size == world // 4
    assert hp.dp_replicate_size == world // shard
    assert runtime.training.global_batch_size == 3 * (world // 4)
    assert runtime.fsdp_config.dp_shard_size == shard


@pytest.mark.parametrize("dp,cp,ep", [(1, 1, 1), (2, 1, 1), (2, 1, 2), (1, 2, 1), (2, 4, 8)])
def test_hp_operator_selection_and_failure_cleanup(recipe, monkeypatch, dp, cp, ep):
    """Keep the HP continuous core, the loaded role and the original exception intact."""
    recipe["train"]["world_size"] = dp * cp
    recipe["train"]["accelerator"].update(cp_size=cp, ep_size=ep)
    recipe["train"]["fsdp_config"]["dp_shard_size"] = dp
    recipe["rollout"]["vllm"]["data_parallel_size"] = dp * cp
    runtime = build_runtime_config(recipe)
    assert runtime.fsdp_config.dp_shard_size == dp
    assert runtime.accelerator.tp_size == 1
    assert (runtime.accelerator.cp_size, runtime.accelerator.ep_size) == (cp, ep)
    setup = SimpleNamespace(mesh_context=runtime.accelerator)
    factory = Mock(wraps=training.model_factory)
    monkeypatch.setattr(training, "model_factory", factory)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_name=lambda: "Ascend910B4"), raising=False)
    monkeypatch.setattr(training, "initialize_batch_invariant", Mock())
    previous = ops.get_backends()

    def check_loading(path, **kwargs):
        assert path == recipe["model"]["weights_path"]
        assert kwargs["config_overrides"]["v41_indexer_loss_coeff"] == 0
        assert kwargs["config_overrides"]["router_bias_update_rate"] == 0
        selected = ops.get_backends()
        assert selected["deepseek_sparse_attention"] == "cann"
        assert selected["dsa_indexer"] == "native"
        assert selected["swiglu"] == "native"
        assert selected["grouped_matmul"] == "torch_npu"
        raise RuntimeError("incomplete checkpoint")

    monkeypatch.setattr(HyperAutoModelForCausalLM, "from_pretrained", check_loading)
    with pytest.raises(RuntimeError, match="incomplete checkpoint"):
        runtime.model.build(distributed_setup=setup)
    factory.assert_called_once_with({"use_mega_mhc": True, "use_mega_gate": True, "use_mega_moe": ep > 1,
                                     "expert_dispatch_mode": "push"})
    assert ops.get_backends() == previous


@pytest.mark.parametrize("key,value", [
    ("head_dim", 64), ("engram_storage_backend", "host"), ("quantization_config", {"format": "fp8"}),
])
def test_unsupported_checkpoint(recipe, tmp_path, key, value):
    """Reject checkpoint features outside the validated BF16 training path."""
    path = tmp_path / "config.json"
    fields = json.loads(path.read_text(encoding="utf-8"))
    fields[key] = value
    path.write_text(json.dumps(fields), encoding="utf-8")
    with pytest.raises(ValueError, match="ascend_bf16"):
        build_runtime_config(recipe)


def test_snapshot_uses_rollout_dtypes():
    """Preserve FP32 exceptions, round BF16 projections once and reject partial publication."""
    module = torch.nn.Linear(3, 2)
    schema = {"weight": torch.bfloat16, "bias": torch.float32}
    state = training.snapshot_training_state(module, schema)
    assert state["bias"].data_ptr() != module.bias.data_ptr()
    assert state["bias"].dtype == torch.float32 and torch.equal(state["bias"], module.bias)
    assert state["weight"].dtype == torch.bfloat16 and torch.equal(state["weight"], module.weight.bfloat16())
    with pytest.raises(ValueError, match="state names"):
        training.snapshot_training_state(module, {"weight": torch.bfloat16})
    with pytest.raises(ValueError, match="dtype"):
        training.snapshot_training_state(module, dict(schema, weight=torch.float16))
    shard = SimpleNamespace(shape=(4, 3), to_local=lambda: module.weight)
    with pytest.raises(ValueError, match="shard"):
        training.snapshot_training_state(SimpleNamespace(state_dict=lambda: {"w": shard}), {"w": torch.bfloat16})


def test_isolated_snapshot():
    """A snapshot from the HP process still needs prefix eviction and matching rollout policy."""
    engine, worker = Mock(), Mock()
    state = {"w": torch.ones(1)}
    worker.hp = SimpleNamespace(unified_swa_backend="aligned", unified_fusion_backend="ascend_bf16",
                                unified_indexer_backend="native")
    engine.apply_model.side_effect = lambda load: [load(worker)]
    options = dict(indexer="native", fusion="ascend_bf16", swa="aligned")
    engine.reset_prefix_cache.return_value = False
    with pytest.raises(RuntimeError, match="evict"):
        reload_incremental_state(engine, state, **options)
    worker.load_weights.assert_not_called()
    engine.reset_prefix_cache.return_value = True
    worker.load_weights.return_value = {"hp.w"}
    reload_incremental_state(engine, {**state, "model.layers.1.engram.embed.weight": torch.zeros(1)}, **options)
    assert dict(worker.load_weights.call_args.args[0]) == state
    assert worker.load_weights.call_args.kwargs["prefix_reset"]


@pytest.mark.parametrize("cards,deployment,transport", [
    (2, "colocated", "ipc"), (4, "disjoint", "nccl"), (8, "colocated", "ipc"),
])
def test_unified_rollout(recipe, tmp_path, monkeypatch, cards, deployment, transport):
    """CP and VP can share the trainer world without multiplying the prompt batch or rollout devices."""
    from hyper_rl.config.resolve import resolve_unified_execution_config
    from hyper_rl.rollout.vllm import VLLMGenerationEngine
    from hyper_rl.unified_execution.contract import parse_unified_payload
    from hyper_rl.workers.engine.model import resolve_model, resolve_vllm_model

    path = Path(recipe["model"]["weights_path"]) / "config.json"
    source = repo_root(__file__) / f"examples/gsm8k/configs/deepseek_v41_unified_{cards}npu.yaml"
    recipe = load_config(str(source), [])
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: SimpleNamespace(type="npu"))
    world = 8 if cards == 8 else 2
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", ",".join(map(str, range(world))))
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(world))
    for split in ("train", "test"):
        data = tmp_path / f"{split}.parquet"
        data.touch()
        recipe["data"][f"{split}_path"] = str(data)
    recipe["model"].update(weights_path=str(tmp_path), tokenizer_path=str(tmp_path))
    fields = json.loads(path.read_text(encoding="utf-8"))
    fields.update(index_n_heads=8, index_head_dim=128, v41_engram_layer_ids=[1],
                  v41_engram_num_embeddings=[88], engram_n_heads=2)
    path.write_text(json.dumps(fields), encoding="utf-8")
    paged = tmp_path / "paged"
    paged.mkdir()
    save_file({"model.layers.1.engram.embed.weight": torch.ones(96, 8)}, tmp_path / "model.safetensors")
    (paged / "model.safetensors").symlink_to(tmp_path / "model.safetensors")
    meta = dict(model_type="hp_deepseek_v41", unified_incremental=True, moe_backend="mc2",
                hp_recipe=dict(config=fields, capacity=1152, attention_backend="ascend_paged_bf16",
                               indexer_backend="cann", fusion_backend="ascend_bf16", swa_backend="aligned"))
    (paged / "config.json").write_text(json.dumps(meta), encoding="utf-8")
    vllm = recipe["rollout"]["vllm"]
    vllm["model_path"] = str(paged)
    assert vllm["deployment"] == deployment
    assert vllm["compilation_config"]["cudagraph_mode"] == "FULL_DECODE_ONLY"
    layout = training_layout(recipe["train"])
    assert (layout.dp_size, layout.spec.cp_size, layout.spec.vp_size) == (2, world // 2, 8 if cards == 8 else 1)
    assert layout.spec.ep_size == vllm["data_parallel_size"] == world
    assert vllm["context_parallel_size"] == 1
    algorithm = build_algorithm(recipe["algorithm"])
    validate_config(recipe, algorithm)
    if deployment == "colocated":
        assert recipe["train"]["offload_during_rollout"]
        assert vllm["sleep_level"] == (2 if cards == 8 else 1)
        if cards == 8:
            recipe["train"]["checkpoint"]["save_steps"] = 1
            with pytest.raises(ValueError, match="intermediate checkpoints"):
                validate_config(recipe, algorithm)
            recipe["train"]["checkpoint"]["save_steps"] = 0
        vllm["visible_devices"] = "2,3"
        with pytest.raises(ValueError, match="visible_devices"):
            validate_config(recipe, algorithm)
        del vllm["visible_devices"]
    runtime = build_runtime_config(recipe)
    assert runtime.model.indexer_backend == "cann"
    assert runtime.training.global_batch_size == 2
    payload = resolve_unified_execution_config(recipe)["rollout"]["vllm"]["unified_execution"]
    assert parse_unified_payload(payload)["model_family"] == "deepseek_v41"
    assert payload["expert_parallelism"] == {"training": world, "inference": world}
    assert payload["moe_backend"] == "mc2"
    recipe["consistency"]["moe_backend"] = "cann_megamoe"
    with pytest.raises(ValueError, match="moe_backend"):
        build_runtime_config(recipe)
    recipe["consistency"]["moe_backend"] = "mc2"
    with pytest.raises(ValueError, match="policy"):
        parse_unified_payload({**payload, "attention_backend": "native"})
    model = resolve_model(recipe["model"])
    registration = resolve_vllm_model(model, "unified")
    resolved = resolve_unified_execution_config(recipe)
    monkeypatch.setattr("hyper_rl.rollout.vllm.package_version", lambda _: "0.30.0")
    engine = VLLMGenerationEngine(model, resolved["rollout"])
    command = engine._server_command("127.0.0.1", 18501)
    assert ("--enable-sleep-mode" in command) == (deployment == "colocated")
    assert json.loads(command[command.index("--weight-transfer-config") + 1]) == {"backend": transport}
    assert command[command.index("--tokenizer") + 1] == str(tmp_path)
    assert command[command.index("--shutdown-timeout") + 1] == "60"
    assert "--engram-config" not in command
    assert recipe["model"]["engram_storage"] == "shared_host"
    variable = "HYPER_RL_V41_ENGRAM_DIR"
    monkeypatch.setenv(variable, "/stale")
    assert variable not in engine._server_environment("0,1")
    rollout = resolved["rollout"]
    managed = {**rollout, "vllm": {**rollout["vllm"], "_engram_directory": str(tmp_path)}}
    assert VLLMGenerationEngine(model, managed)._server_environment("0,1")[variable] == str(tmp_path)
    assert "--language-model-only" not in command
    assert json.loads(command[command.index("--hf-overrides") + 1])["architectures"] == [
        "HyperParallelDeepseekV41ForCausalLM",
    ]
    table = "model.layers.1.engram.embed.weight"
    names = {"model.layers.0.self_attn.sinks", "model.layers.0.mlp.experts.gate_up_proj", "model.embed_tokens.weight",
             "model.layers.1.engram.wkv.weight", "model.layers.1.engram.q_weight", "model.layers.1.engram.k_weight"}
    state = {key: torch.ones(1) for key in names | {table}}
    assert WeightSource(registration, 1024).local_state(state).keys() == names
    assert table in state
    vllm["enable_expert_parallel"] = False
    with pytest.raises(ValueError, match="DP=EP"):
        build_runtime_config(recipe)


def test_frozen_table_checkpoints(tmp_path):
    """Compare separate files at startup, including the final partial block of a sharded table."""
    name = "model.layers.1.engram.embed.weight"
    other = tmp_path / "paged"
    other.mkdir()
    table = torch.zeros(16385, 8, dtype=torch.bfloat16)
    save_file({name: table}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="table names"):
        validate_engram_tables(tmp_path, other, [1])
    (other / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: "part.safetensors"},
    }), encoding="utf-8")
    save_file({name: table}, other / "part.safetensors")
    validate_engram_tables(tmp_path, other, [1])
    table[-1, -1] = -0.0
    save_file({name: table}, other / "part.safetensors")
    with pytest.raises(ValueError, match="content mismatch"):
        validate_engram_tables(tmp_path, other, [1])
    save_file({name: table.float()}, other / "part.safetensors")
    with pytest.raises(ValueError, match="metadata mismatch"):
        validate_engram_tables(tmp_path, other, [1])


def test_vendor_isolation():
    """The server replaces only the training SparseFlashMLA vendor, keeping all other providers."""
    from hyper_rl.config.deepseek_v41 import isolate_rollout_vendor

    env = dict(HYPER_RL_V41_TRAIN_VENDOR="/train", HYPER_RL_V41_ROLLOUT_VENDOR="/paged",
               LD_LIBRARY_PATH="/shared:/train/op_api/lib", ASCEND_CUSTOM_OPP_PATH="/train:/other:/paged")
    isolate_rollout_vendor(env)
    assert env["LD_LIBRARY_PATH"] == "/paged/op_api/lib:/shared"
    assert env["ASCEND_CUSTOM_OPP_PATH"] == "/paged:/other"
    del env["HYPER_RL_V41_ROLLOUT_VENDOR"]
    with pytest.raises(ValueError, match="distinct"):
        isolate_rollout_vendor(env)
