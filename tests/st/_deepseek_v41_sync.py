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
"""Audit real SyncTrainer microbatches on colocated or disjoint TP1 DS4.1 GRPO."""

import os
from unittest.mock import patch

import torch

from hyper_rl.cli import main
from hyper_rl.workers.adapters.context_parallel import gather_cp_log_probs
from hyper_rl.workers.actor import Actor


def run() -> None:
    """Check the actual loss inputs without changing the Trainer's computation."""
    loss = Actor._micro_batch_loss

    def checked(actor, experience, current, old, start, end):
        mask = experience.loss_action_mask[start:end].bool()
        sampled = experience.rollout_log_probs[start:end][mask].detach().cpu()
        recomputed = experience.old_log_probs[start:end][mask].detach().cpu()
        cp = getattr(actor.actor_model, "unified_cp_mesh", None)
        # The loss owns a contiguous slice, possibly containing only padding.
        # Gather only detached scores for this audit and leave the actual loss local.
        scores = current.detach()
        if cp is not None:
            scores = gather_cp_log_probs(scores, cp)[:, :mask.size(1)]
        training = scores[mask].cpu()
        if not current.requires_grad or not sampled.numel():
            raise AssertionError("Expected a nonempty differentiable action batch")
        for values in (sampled, recomputed, training):
            if values.dtype != torch.float32 or not values.isfinite().all():
                raise AssertionError("Expected finite raw FP32 action scores")
        different = (sampled.view(torch.int32) != training.view(torch.int32)) | (
            sampled.view(torch.int32) != recomputed.view(torch.int32)
        )
        if cp is None or cp.get_local_rank() == 0:
            print(f"AUDIT rank={os.environ['RANK']} v={experience.worker_policy_version} "
                  f"n={sampled.numel()} mismatch={int(different.sum())}", flush=True)
        if different.any():
            raise AssertionError("DS4.1 sampling, old policy and training scores differ")
        return loss(actor, experience, current, old, start, end)

    with patch.object(Actor, "_micro_batch_loss", checked):
        main()


if __name__ == "__main__":
    run()
