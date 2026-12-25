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
"""Optional synchronous GRPO acceptance checks. Only the consistency runner installs these hooks."""

from typing import Any

import torch
import torch.distributed as dist


def validate_audit_recipe(config: dict) -> None:
    """Require one independent old-policy score and one parameter update per sampled version."""
    train, rollout = config["train"], config["rollout"]
    if (config.get("consistency", {}).get("mode") != "batch_invariant" or config["algorithm"]["name"] != "grpo"
            or train.get("old_log_prob_source") != "actor" or not rollout.get("collect_log_probs", True)
            or rollout["vllm"].get("logprobs_mode") != "raw_logprobs"):
        raise ValueError("Action audit requires batch-invariant GRPO with raw rollout scores "
                         "and old_log_prob_source=actor")
    if (train["policy_update_epochs"] != 1 or train.get("checkpoint", {}).get("load_path")
            or train["response_mini_batch_size"] != train["prompt_batch_size"] * rollout["num_return_sequences"]):
        raise ValueError("Action audit requires a fresh run and one optimizer update per rollout")


def action_counts(sampled: torch.Tensor, old: torch.Tensor, current: torch.Tensor,
                  mask: torch.Tensor) -> torch.Tensor:
    """Count valid actions and bit mismatches on this loss shard. Empty CP shards are allowed."""
    scores = (sampled, old, current)
    if not current.requires_grad or any(x.shape != mask.shape or x.dtype != torch.float32 for x in scores):
        raise ValueError("Expected aligned FP32 action scores with a differentiable training forward")
    valid = mask.bool()
    rollout, anchor, train = (x.detach().contiguous() for x in scores)
    bits = rollout.view(torch.int32)
    # Equal bit patterns imply equal finiteness. Reject even three equal NaNs or infinities.
    different = (~torch.isfinite(rollout) | (bits != anchor.view(torch.int32)) | (bits != train.view(torch.int32)))
    return torch.stack((valid.sum(), (valid & different).sum()))


def install_action_audit(trainer: Any, checks: list[dict]) -> None:
    """Inspect the actual loss inputs and reduce only counters before the optimizer mutates weights."""
    actor = trainer.actor
    loss, step = actor._micro_batch_loss, actor._optimizer_step
    counts = torch.zeros(4, dtype=torch.int64, device=trainer.device)
    tp = trainer.parallel_dims.tp_size

    def checked_loss(experience, current, old, start, end):
        mask = actor._local_targets(experience.loss_action_mask[start:end])
        sampled = actor._local_targets(experience.rollout_log_probs[start:end])
        counts[:2].add_(action_counts(sampled, old, current, mask))
        if experience.worker_policy_version != trainer.state.global_step:
            counts[2].add_(1)
        return loss(experience, current, old, start, end)

    def checked_step():
        # DP groups own different requests, CP ranks own disjoint action ranges.
        # TP copies each check the same scores. Only divide the reported token count.
        check = checks[-1]
        if dist.get_rank() == 0:
            counts[3] = int(check["log_probs_valid_tokens"])
        dist.all_reduce(counts)
        tokens, mismatches, stale, expected = counts.tolist()
        actions, remainder = divmod(tokens, tp)
        if not actions or remainder or actions != expected or mismatches or stale:
            raise RuntimeError(f"FP32 action audit failed: actions={actions}, expected={expected}, "
                               f"mismatches={mismatches}, stale={stale}")
        if "audited_actions" in check:
            raise RuntimeError("Multiple optimizer updates for one sampled version")
        check.update(audited_actions=actions, bit_mismatches=0, sampled_version=trainer.state.global_step)
        counts.zero_()
        return step()

    actor._micro_batch_loss = checked_loss
    actor._optimizer_step = checked_step
