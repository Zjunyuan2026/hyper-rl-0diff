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
"""CPU checks for independent DS4.1 training CP and native rollout PCP."""

from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyper_parallel.components.losses.aux_loss import aux_loss_auto_scale
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.indexer import (
    CSA2Indexer,
    CSA2IndexerOutput,
)
from hyper_parallel.components.ops import dsa_indexer_kl
from hyper_rl.algorithm import build_algorithm
from hyper_rl.config.loader import load_config
from hyper_rl.config.validate import validate_config
from hyper_rl.rollout.vllm import build_vllm_engine
from hyper_rl.workers.actor import Actor
from hyper_rl.workers.adapters.deepseek_v41 import bind_context_parallel
from hyper_rl.workers.engine.model import _prepare_role_model, resolve_model
from tests.support.repo_paths import repo_root


@pytest.mark.parametrize("cp,pcp", [(2, 1), (4, 1), (1, 2), (2, 4)])
def test_cp_recipe(tmp_path: Path, cp: int, pcp: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep eight devices while choosing training and inference context sizes independently."""
    path = repo_root(__file__) / "examples/gsm8k/configs/deepseek_v41_tiny_gsm8k_8npu.yaml"
    config = load_config(str(path), [
        f"--train.fsdp_config.dp_shard_size={8 // cp}", f"--train.accelerator.cp_size={cp}",
        f"--rollout.vllm.data_parallel_size={8 // pcp}", f"--rollout.vllm.context_parallel_size={pcp}",
    ])
    (tmp_path / "config.json").write_text(json.dumps({
        "architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41", "n_routed_experts": 4,
        "num_hidden_layers": 4, "num_experts_per_tok": 2,
    }), encoding="utf-8")
    config["model"].update(weights_path=str(tmp_path), tokenizer_path=str(tmp_path))
    for split in ("train", "test"):
        dataset = tmp_path / f"{split}.parquet"
        dataset.touch()
        config["data"][f"{split}_path"] = str(dataset)
    config["rollout"]["vllm"]["model_path"] = str(tmp_path)
    algorithm = build_algorithm(config["algorithm"])
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: SimpleNamespace(type="npu"))
    validate_config(config, algorithm)
    engine = build_vllm_engine(config["rollout"], resolve_model(config["model"]))
    command = engine._server_command("127.0.0.1", 18501)
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")
    env = engine._server_environment("0,1,2,3,4,5,6,7")
    assert env["VLLM_USE_V2_MODEL_RUNNER"] == ("1" if pcp > 1 else "0")
    assert env["VLLM_MOE_SKIP_PADDING"] == ("0" if pcp > 1 else "1")
    assert command[command.index("--data-parallel-size") + 1] == str(8 // pcp)
    assert command[command.index("--tensor-parallel-size") + 1] == "1"
    if pcp > 1:
        assert command[command.index("--prefill-context-parallel-size") + 1] == str(pcp)
        assert command[command.index("--decode-context-parallel-size") + 1] == "1"
        options = json.loads(command[command.index("--additional-config") + 1])
        assert options["enable_pcp_embedding_lmhead_weight_sharding"] is False
        assert options["enable_pcp_o_proj_weight_sharding"] is False
    else:
        assert "--prefill-context-parallel-size" not in command
    config["rollout"]["vllm"]["data_parallel_size"] *= 2
    with pytest.raises(ValueError, match="devices must match"):
        validate_config(config, algorithm)
    config["rollout"]["vllm"]["data_parallel_size"] = 8 // pcp
    config["train"]["micro_batch_size"] = 2
    with pytest.raises(ValueError, match="micro_batch_size=1"):
        validate_config(config, algorithm)


class _TinyModel(torch.nn.Module):
    """Use a deterministic token head to isolate coordinate and gradient errors."""

    def __init__(self, mesh):
        super().__init__()
        self.config = SimpleNamespace(model_type="deepseek_v41", architectures=["DeepseekV41ForCausalLM"])
        attention = SimpleNamespace(cp_context=SimpleNamespace(mesh=mesh))
        self.model = SimpleNamespace(layers=[SimpleNamespace(self_attn=attention)])
        self.weight = torch.nn.Parameter(torch.arange(100).reshape(10, 10).float().sin())
        self.inputs = {}

    def forward(self, input_ids, **kwargs):
        """Record the local token metadata and return deterministic logits."""
        self.inputs = kwargs
        return {"logits": self.weight[input_ids]}


def _role(size, rank, *, bound=True, alignment=1):
    mesh = SimpleNamespace(size=lambda: size, get_local_rank=lambda: rank, get_group=lambda: "cp")
    model = _TinyModel(mesh if bound else None)
    if alignment > 1:
        model.unified_cp_query_alignment = alignment
    setup = SimpleNamespace(mesh_context=SimpleNamespace(cp_size=size, tp_size=1, ep_size=1, sequence_parallel=False))
    _prepare_role_model(model, setup, "dense", 0)
    return model


@pytest.mark.parametrize("size", [2, 4])
@pytest.mark.parametrize("valid", [3, 7])
def test_cp_matches_dense_targets_and_gradients(size: int, valid: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Include cross-shard labels, alignment padding and completely masked ranks."""
    ids = torch.arange(1, 8).unsqueeze(0)
    mask = ids <= valid
    ids = ids.masked_fill(~mask, 0)
    baseline = _role(1, 0)
    logits = baseline(input_ids=ids, attention_mask=mask)["logits"]
    expected = logits[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    targets = mask[:, 1:]
    (expected * targets).sum().backward()
    parts = []
    gradients = []
    width = 8 // size
    for rank in range(size):
        model = _role(size, rank)
        actor = SimpleNamespace(actor_model=model)
        local = Actor.sequence_log_probs(actor, ids, mask, cp_local=True)
        weights = Actor._local_targets(actor, targets)
        (local * weights).sum().backward()
        gradients.append(model.weight.grad)
        parts.append(local.detach())
        packed = model.inputs["packed_seq_params"]
        assert (packed.local_query_start, packed.local_query_length, packed.global_sequence_length) == (
            rank * width, width, 8)
        assert packed.document_boundaries() == (0, 8)
        positions = torch.arange(rank * width, (rank + 1) * width).unsqueeze(0)
        torch.testing.assert_close(model.inputs["position_ids"], positions)
        torch.testing.assert_close(model.inputs["router_token_mask"], positions < valid)
    torch.testing.assert_close(torch.cat(parts, 1)[:, :targets.shape[1]][targets], expected[targets])
    torch.testing.assert_close(sum(gradients), baseline.weight.grad)

    def gather(outputs, local, group):
        assert group == "cp"
        torch.testing.assert_close(local, parts[0])
        for output, part in zip(outputs, parts, strict=True):
            output.copy_(part)

    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    with torch.no_grad():
        restored = Actor.sequence_log_probs(SimpleNamespace(actor_model=_role(size, 0)), ids, mask)
    assert restored.shape == expected.shape
    torch.testing.assert_close(restored[targets], expected[targets])


def test_cp_rejects_missing_attention_mesh() -> None:
    """Never silently use CP1 attention for sharded queries."""
    with pytest.raises(ValueError, match="CSA2"):
        _role(2, 0, bound=False)


@pytest.mark.parametrize("degree", [2, 4])
def test_cp_aligned_swa_tiles(degree: int) -> None:
    """A 1062-token document splits at 544 instead of 531 for CP2, with no interior padding."""
    ids = (torch.arange(1062) % 10).unsqueeze(0)
    valid = torch.ones_like(ids, dtype=torch.bool)
    expected = torch.zeros(1, ids.size(1) - 1, dtype=torch.bool)
    expected[0, [543, 544, 1056, 1060]] = True
    masks, targets = [], []
    for rank in range(degree):
        model = _role(degree, rank, alignment=16)
        actor = SimpleNamespace(actor_model=model)
        local = Actor.sequence_log_probs(actor, ids, valid, cp_local=True)
        params = model.inputs["packed_seq_params"]
        assert params.local_query_start == 1088 // degree * rank
        assert local.shape == (1, 1088 // degree)
        masks.append(model.inputs["router_token_mask"])
        targets.append(Actor._local_targets(actor, expected))
    assert torch.equal(torch.cat(masks, dim=1), torch.nn.functional.pad(valid, (0, 26)))
    assert torch.equal(torch.cat(targets, dim=1), torch.nn.functional.pad(expected, (0, 27)))


def test_tp_cp_indexer_selection() -> None:
    """TP score reduction can return a leaf tensor. Only discrete selection may drop gradients."""
    model = _TinyModel(SimpleNamespace(size=lambda: 2, get_local_rank=lambda: 0))
    config = SimpleNamespace(index_n_heads=2, index_head_dim=4, index_topk=2, v41_kv_source_layer_ids=[],
                             q_lora_rank=4, hidden_size=4, v41_candidate_source_layer_id=0,
                             v41_candidate_topk_blocks=1, v41_candidate_block_size=2)
    model.indexer = CSA2Indexer(config=config, compress_ratio=2, apply_rope=lambda x, *_: x)
    model.model.layers[0].self_attn.indexer = model.indexer
    mesh = SimpleNamespace(cp_size=2, tp_size=2, ep_size=2, sequence_parallel=False)
    _prepare_role_model(model, SimpleNamespace(mesh_context=mesh), "dense", 0)

    def reduce_sum(scores):
        return scores.detach().requires_grad_(scores.requires_grad)

    hidden = torch.ones(1, 8, 4)
    key = torch.ones(1, 4, 4, requires_grad=True)
    out = model.indexer(hidden, hidden, None, (None, None), index_key=key, reduce_sum=reduce_sum)
    assert out.index_query.requires_grad and out.merge_weight.requires_grad and out.index_key is key


@pytest.mark.parametrize("size", [2, 4])
@pytest.mark.parametrize("valid", [5, 15, 16])
def test_indexer_kl_global_mean(size, valid):
    """Use HP KL and its real backward injection, including padding-only owners."""
    gen = torch.Generator().manual_seed(31)
    query = torch.randn(1, 16, 2, 4, generator=gen, requires_grad=True)
    key = torch.randn(1, 3, 4, generator=gen, requires_grad=True)
    weights = torch.randn(1, 16, 2, generator=gen, requires_grad=True)
    teacher = torch.randn(1, 2, 16, 4, generator=gen)
    bank = torch.randn(1, 3, 4, generator=gen)
    choices = torch.arange(3).expand(1, 16, 3).clone()
    choices.masked_fill_(choices > torch.arange(16).view(1, 16, 1), -1)
    mask = torch.arange(16).unsqueeze(0) < valid

    def run(degree, width, corrected):
        gradients = []
        for rank in range(degree):
            model = _role(degree, rank)
            indexer = torch.nn.Identity()
            indexer.loss_coeff = .001
            model.model.layers[0].self_attn.indexer = indexer
            scope = nullcontext()
            if corrected:
                bind_context_parallel(model, SimpleNamespace(cp_size=degree, tp_size=1,
                                                             sequence_parallel=False, ep_size=1))
                scope = model.rl_aux_loss_scope(mask)
            rows = slice(rank * width, (rank + 1) * width)
            with scope:
                out = indexer(CSA2IndexerOutput(choices[:, rows], key, None, query[:, rows], weights[:, rows]))
                kl = dsa_indexer_kl(
                    out.index_query, key, out.merge_weight, teacher[:, :, rows], bank,
                    out.topk_indices, torch.zeros(2), attention_scale=.5, loss_coeff=indexer.loss_coeff)
                # A zero main loss still receives the independent auxiliary gradient.
                loss = aux_loss_auto_scale(torch.ones(()), kl) * 0
                gradients.append(torch.autograd.grad(loss, (query, key, weights)))
            assert indexer.loss_coeff == .001
        return torch.cat([sum(parts).flatten() for parts in zip(*gradients)])

    expected = run(1, valid, False)
    assert expected.norm() > 0
    if valid == 16:
        torch.testing.assert_close(run(size, 16 // size, False), expected * size, atol=1e-9, rtol=1e-5)
    torch.testing.assert_close(run(size, 16 // size, True), expected, atol=1e-9, rtol=1e-5)


@pytest.mark.parametrize("mask", [[[0, 1]], [[0, 0]], [[1, 1], [1, 0]]])
def test_cp_rejects_unsupported_inputs(mask: list[list[int]]) -> None:
    """Only a single right-padded document is supported."""
    actor = SimpleNamespace(actor_model=_role(2, 0))
    with pytest.raises(ValueError, match="DeepSeek-V4.1 CP"):
        Actor.sequence_log_probs(actor, torch.ones_like(torch.tensor(mask)), torch.tensor(mask), cp_local=True)
