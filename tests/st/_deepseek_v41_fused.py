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
"""Single-NPU BF16 component and gradient check with the native HP attention core."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch_npu

from hyper_parallel.components.ops import ops
from hyper_rl.unified_execution.batch_invariant import verify_batch_invariant
from hyper_rl.unified_execution.models.deepseek_v41.builder import build_deepseek_v41
from hyper_rl.unified_execution.models.deepseek_v41.training import response_log_probs
from tests.support.deepseek_v41 import fused_recipe


def run(directory: Path) -> None:
    """Load a native HP state into the fused model and verify dispatch, scoring and gradients."""
    torch_npu.npu.set_device(0)
    torch.manual_seed(41)
    recipe = fused_recipe(directory)
    reference = build_deepseek_v41(**dict(recipe, fusion_backend="native"), device="npu")
    actor = build_deepseek_v41(**recipe, device="npu")
    state = reference.state_dict()
    for name, tensor in actor.state_dict().items():
        if state[name].shape != tensor.shape or state[name].dtype != tensor.dtype:
            raise AssertionError(f"Checkpoint contract changed for {name}")
    actor.load_state_dict(state, strict=True)
    tokens = torch.randint(4, 64, (129,), device="npu")
    with torch.no_grad():
        old = response_log_probs(actor.eval(), tokens, 124)
    current = response_log_probs(actor.train(), tokens, 124)
    if not torch.isfinite(current).all() or not torch.equal(old.cpu().view(torch.int32),
                                                          current.detach().cpu().view(torch.int32)):
        raise AssertionError("Training and evaluation scores differ")
    (-current.mean()).backward()
    layer = actor.model.layers[2]
    for parameter in (layer.mlp.gate.weight, layer.mlp.experts.gate_up_proj, layer.attn_hc.fn,
                      layer.ffn_hc.fn, layer.self_attn.q_b_proj.weight):
        if parameter.grad is None or not torch.isfinite(parameter.grad).all() or not parameter.grad.norm() > 0:
            raise AssertionError("Expected a finite nonzero gradient")
    selected = {name: backend for name, _, backend in ops.used_backends()}
    print("Selected operators", selected)
    if selected.get("moe_router") != "megagate" or selected.get("deepseek_sparse_attention") != "native":
        raise AssertionError("Unexpected router or attention backend")
    if ("swiglu", "clamped_fp32", "native") not in ops.used_backends():
        raise AssertionError("Expected HP native clamped SwiGLU for BF16 MegaMoE Push parity")
    # The fused torch_npu path can round to the adjacent BF16 value 5.9375 here.
    width = layer.mlp.experts.config.intermediate_size
    gate = torch.full((1, width), 5.9375, dtype=torch.bfloat16, device="npu")
    activated = layer.mlp.experts.apply_activation(gate, torch.ones_like(gate), gate.dtype)
    if activated.dtype != gate.dtype or not torch.equal(activated, torch.full_like(gate, 5.90625)):
        raise AssertionError("Unexpected SwiGLU rounding before FC2")
    for family in ("rms_norm", "grouped_matmul", "moe_token_permute", "moe_token_unpermute"):
        if selected.get(family) != "torch_npu":
            raise AssertionError(f"Missing torch_npu backend for {family}")
    print("Numerics", verify_batch_invariant({}))
    print("PASS DS4.1 fused BF16 native attention")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        run(Path(tmp))
