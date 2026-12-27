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
"""Two-Die check of independent vLLM sampling against a single full HP training forward."""
from pathlib import Path
import tempfile
import time

from ds41_vrun import configure_epoch_memory, initialize


def probe() -> None:
    configure_epoch_memory()
    rank, device, expected, world, _, _ = initialize(epoch=True)
    import torch
    import torch.distributed as dist
    from ds41_hp_probe import fixture
    from ds41_vengine import Engine
    from tests.support.deepseek_v41 import fused_recipe

    if world.size() != 2:
        raise ValueError("This probe needs exactly two development Dies")

    def factory() -> torch.nn.Module:
        return fixture(device, expected, world, compact=True, grpo=True)

    def sample(prompt: list[int], count: int) -> tuple:
        dist.barrier(group=world)
        started = time.monotonic()
        ids, raw = engine.generate(prompt, count, 333 + rank)
        torch.npu.synchronize()
        return ids, raw, time.monotonic() - started

    with tempfile.TemporaryDirectory() as tmp:
        config = fused_recipe(Path(tmp), capacity=384)["config"]
        config.update(v41_compress_ratios=[0, 0, 2, 1], v41_kv_source_layer_ids=[2, 3],
                      v41_index_source_layer_ids=[2, 3])
        actor = factory()
        engine = Engine(config, 384, factory, actor, rank, strict256=True)
        prompt = [0] + [4 + i % 32 for i in range(127 - rank)]
        # Check the same initial tokens with and without prefix reuse, including a second prefill.
        sample(prompt, 4)
        engine.llm.apply_model(lambda m: m.prefix_experts.enable(False))
        sample(prompt, 4)
        ref, baseline, slow = sample(prompt, 16)
        engine.llm.apply_model(lambda m: m.prefix_experts.enable(True))
        ids, raw, fast = sample(prompt, 16)
        if ids != ref or not torch.equal(raw.view(torch.int32), baseline.view(torch.int32)):
            raise RuntimeError("Strict prefix optimization changed a sampled action or log probability")
        print(f"STRICT rank={rank} baseline16_s={slow:.4f} cached16_s={fast:.4f}", flush=True)
        for version in (0, 1):
            if version:
                prompt = [0] + list(range(4, 38 + rank))
            ids, raw, seconds = sample(prompt, 256)
            engine.release()
            # Deliberately score even the part after a sampled EOS for the length stress test.
            tokens = torch.full((1, 384), 2, dtype=torch.long, device=device)
            tokens[0, :len(prompt)+len(ids)] = torch.tensor(prompt + ids, device=device)
            start = len(prompt) - 1
            logits = actor(input_ids=tokens, use_cache=False, logits_to_keep=slice(start, start + 256)).logits
            lp = logits[0].float().log_softmax(-1).gather(1, torch.tensor(ids, device=device)[:, None]).flatten()
            saved = lp.detach().cpu()
            bad = saved.view(torch.int32) != raw.view(torch.int32)
            print(f"STRICT rank={rank} version={version} tokens=256 bitdiff={int(bad.sum())} "
                  f"max={float((saved-raw).abs().max())} rollout_s={seconds:.4f}", flush=True)
            if bad.any() or not torch.isfinite(saved).all():
                raise RuntimeError(f"Strict rescore mismatch positions {bad.nonzero().flatten()[:10]}")
            if not version:
                (-lp.mean()).backward()
                with torch.no_grad():
                    grad = actor.lm_head.weight.grad.float()
                    dist.all_reduce(grad, group=world)
                    actor.lm_head.weight.add_(grad.to(actor.lm_head.weight.dtype), alpha=-0.01)
                actor.zero_grad(set_to_none=True)
                engine.publish(actor, 1)
        dist.barrier(group=world)
        if rank == 0:
            print("PASS STRICT independent EP2 raw LogP, 256 actions before and after publication", flush=True)


if __name__ == "__main__":
    probe()
