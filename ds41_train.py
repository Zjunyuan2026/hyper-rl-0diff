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
"""Two on-policy GRPO updates with TP1, shared HP parameters and independent exact rescoring."""

import json
from pathlib import Path
import random
import sys
import time

import torch
import torch.distributed as dist

from ds41_hp_probe import start
from ds41_storage import load
from ds41_update import ShardedAdam, groups

WIDTH = 384
GROUP = 8
LIMIT = 256


def collect(value):
    result = value.new_empty(dist.get_world_size() * value.numel())
    dist.all_gather_into_tensor(result, value.contiguous().view(-1))
    return result.cpu().view(dist.get_world_size(), -1)


def miles_chat_ids(tokenizer, prompt):
    """Single user turn with add_generation_prompt=True and enable_thinking=False."""
    rendered = "<｜begin▁of▁sentence｜><｜User｜>" + prompt + "<｜Assistant｜></think>"
    ids = tokenizer.encode(rendered, add_special_tokens=False).ids
    if ids[:2] != [0, 128803] or ids[-2:] != [128804, 128822]:
        raise ValueError("Unexpected Miles chat control tokens")
    return ids


def dataset(root, *, count=128, chat=False):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    from hyper_rl.algorithm.reward import extract_answer

    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    table = pq.read_table(root / "train.parquet", columns=["question", "answer"]).to_pydict()
    order = list(range(len(table["question"])))
    random.Random(41).shuffle(order)
    entries = []
    for row in order:
        problem = table["question"][row].strip()
        truth = extract_answer(table["answer"][row])
        if truth is None:
            continue
        prompt = problem + '\nSolve step by step. End with "#### NUMBER" on its own line.'
        if chat:
            ids = miles_chat_ids(tokenizer, prompt)
        else:
            ids = [0] + tokenizer.encode("<｜User｜>" + prompt + "<｜Assistant｜>", add_special_tokens=False).ids
        if 1 < len(ids) <= WIDTH - LIMIT:
            entries.append((row, ids, truth))
        if len(entries) == count:
            break
    if len(entries) < count:
        raise ValueError("Insufficient eligible training examples")
    return tokenizer, entries


def status(event, **values):
    if dist.get_rank() == 0:
        print("FLASH", event, json.dumps(values, allow_nan=False), flush=True)


def one(model, tokens, position, device):
    out = model(input_ids=tokens[None].to(device), use_cache=False, logits_to_keep=slice(position, position + 1))
    return out.logits[0, 0].float().cpu().contiguous()


@torch.no_grad()
def rollout(model, tokens, length, seed, device, tokenizer):
    """Use only prefix tokens. Right padding keeps EP and the attention kernel shapes fixed."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    model.eval()
    saved, response = [], []
    started = time.monotonic()
    active = True
    for offset in range(LIMIT):
        row = min(length + offset - 1, WIDTH - 2)
        logits = one(model, tokens, row, device)
        if active:
            action = torch.multinomial(logits.softmax(-1), 1, generator=rng).item()
            saved.append(logits.log_softmax(-1)[action])
            response.append(action)
            tokens[row + 1] = action
            if action == 1:
                active = False
        if offset in (0, 1, 3) or (offset + 1) % 8 == 0:
            live = torch.tensor([int(active)], dtype=torch.int32, device=device)
            dist.all_reduce(live)
            elapsed = time.monotonic() - started
            status("sampling", token=offset + 1, active=live.item(), seconds=round(elapsed, 1),
                   seconds_per_token=round(elapsed / (offset + 1), 3))
            if not live.item():
                break
    return torch.stack(saved), tokenizer.decode(response, skip_special_tokens=True)


def train_forward(model, tokens, length, count, device):
    """Teacher-force actual sampled actions in one fresh differentiable forward."""
    model.train()
    rows = slice(length - 1, length + count - 1)
    out = model(input_ids=tokens[None].to(device), use_cache=False, logits_to_keep=rows)
    logits = out.logits[0].float().cpu().contiguous()
    selected = tokens[length:length + count, None]
    return logits.log_softmax(-1).gather(1, selected).flatten()


class PinnedSpill:
    """Reuse bounded host slabs across fully synchronized, non-overlapping training steps."""

    def __init__(self, capacity: int = 4 << 30, block: int = 64 << 20):
        if block <= 0 or capacity < block or capacity % block or block % 512:
            raise ValueError("Invalid pinned slab size or capacity")
        self.block = block
        self.capacity = capacity
        self.slabs = []
        self.reset()

    def reset(self) -> None:
        """Start a new forward only after all prior backward copies have completed."""
        self.index = 0
        self.used = 0
        self.bytes = 0

    def save(self, tensor: torch.Tensor) -> torch.Tensor:
        """Queue contiguous copies on the producer stream, keeping overflow on the blocking path."""
        size = tensor.numel() * tensor.element_size()
        if not tensor.is_contiguous() or size > self.block:
            return tensor.cpu()
        if self.used + size > self.block:
            self.index += 1
            self.used = 0
        if self.index >= self.capacity // self.block:
            return tensor.cpu()
        if self.index == len(self.slabs):
            self.slabs.append(torch.empty(self.block, dtype=torch.uint8, device="cpu", pin_memory=True))
        chunk = self.slabs[self.index][self.used:self.used + size]
        self.used += (size + 511) // 512 * 512
        self.bytes += size
        return chunk.view(tensor.dtype).view(tensor.shape).copy_(tensor, non_blocking=True)


def offload(model, device, *, stats=None, pool=None):
    """Keep model storage resident and spill large saved activations during the training pass."""
    resident = {p.untyped_storage().data_ptr() for p in model.parameters()}

    def pack(x):
        if x.device.type != device.type or x.numel() < 65536 or x.untyped_storage().data_ptr() in resident:
            return False, x.detach()
        started = time.monotonic()
        saved = x.detach().cpu() if pool is None else pool.save(x.detach())
        if stats is not None:
            stats["pack_s"] = stats.get("pack_s", 0.0) + time.monotonic() - started
            stats["bytes"] += saved.numel() * saved.element_size()
        return True, saved

    def unpack(item):
        spilled, x = item
        return x.to(device) if spilled else x

    return torch.autograd.graph.saved_tensors_hooks(pack, unpack)


def compare(reference, actual, device):
    a, b = reference.contiguous(), actual.detach().contiguous()
    mismatch = a.view(torch.int32) != b.view(torch.int32)
    invalid = ~(torch.isfinite(a) & torch.isfinite(b))
    stats = torch.tensor([len(a), mismatch.sum().item(), invalid.sum().item()], dtype=torch.int32, device=device)
    dist.all_reduce(stats)
    count, diff, nonfinite = stats.tolist()
    if diff or nonfinite:
        if (mismatch | invalid).any():
            pos = (mismatch | invalid).nonzero()[0].item()
            print("First difference", dist.get_rank(), pos, a[pos].item(), b[pos].item(), flush=True)
        raise RuntimeError(f"0diff failed {diff}/{count} nonfinite={nonfinite}")
    status("0diff", tokens=count, bitdiff=diff, nonfinite=nonfinite)
    return count


def loop(model, optimizer, device, meta, output):
    from hyper_rl.algorithm.reward import extract_answer

    rank = dist.get_rank()
    tokenizer, entries = dataset(meta)
    reports = []
    for trial in range(4):
        if optimizer.version == 2:
            break
        version = optimizer.version
        row, prompt, truth = entries[trial * 32 + rank // GROUP]
        tokens = torch.full((WIDTH,), 2, dtype=torch.long)
        tokens[:len(prompt)] = torch.tensor(prompt)
        status("rollout", version=version, trial=trial, prompts=32, group=GROUP, max_tokens=LIMIT)
        saved, answer = rollout(model, tokens, len(prompt), 82000 + 256 * trial + rank, device, tokenizer)
        reward = float(extract_answer(answer) == truth)
        results = collect(torch.tensor([row, reward, len(saved)], dtype=torch.int32, device=device))
        rows = results[:, 0].reshape(-1, GROUP)
        if (rows != rows[:, :1]).any() or len(torch.unique(rows)) != 32:
            raise RuntimeError("Inconsistent GSM8K prompt assignment")
        rewards = results[:, 1].float().view(-1, GROUP)
        mean = rewards.mean(1, keepdim=True)
        std = rewards.std(1, keepdim=True)
        mixed = (std > 0).sum().item()
        status("rewards", correct=int(rewards.sum()), mixed_groups=mixed)
        if not mixed:
            status("retry", reason="no within-group reward variation")
            continue
        advantage = ((rewards - mean) / (std + 1e-6)).flatten()[rank].item()
        torch.npu.empty_cache()
        with offload(model, device):
            current = train_forward(model, tokens, len(prompt), len(saved), device)
            total = compare(saved, current, device)
            if total != results[:, 2].sum().item():
                raise RuntimeError("Action accounting mismatch")
            ratio = (current - saved).exp()
            surrogate = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
            loss = -surrogate.sum() * (dist.get_world_size() / total)
            if not loss.requires_grad or not torch.isfinite(loss):
                raise RuntimeError("Invalid policy loss")
            status("backward", version=version, tokens=total)
            loss.backward()
        audit = dict(version=version, row=row, prompt_length=len(prompt), tokens=tokens[:len(prompt)+len(saved)].tolist(),
                     sampled=saved.tolist(), rescored=current.detach().tolist(), reward=reward, advantage=advantage)
        (output / f"step-{version + 1}-rank-{rank}.json").write_text(json.dumps(audit), encoding="utf-8")
        del loss, current, surrogate, ratio
        status("optimizer", version=version, peak_gib=round(torch.npu.max_memory_allocated() / 2**30, 2))
        update = optimizer.step()
        dist.barrier()
        model.eval()
        with torch.no_grad():
            logits = one(model, tokens, len(prompt) - 1, device)
            updated = logits.log_softmax(-1)[tokens[len(prompt)]]
            flags = torch.tensor([int(updated != saved[0]), int(not torch.isfinite(updated))],
                                 dtype=torch.int32, device=device)
            dist.all_reduce(flags)
            if flags[0].item() == 0 or flags[1].item():
                raise RuntimeError("Updated policy was not visible in the inference path")
        report = dict(**update, changed_first_action=flags[0].item(), correct=int(rewards.sum()),
                      mixed_groups=mixed, tokens=total, bitdiff=0)
        reports.append(report)
        status("step_complete", **report)
        if not rank:
            (output / "steps.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    if len(reports) != 2 or optimizer.version != 2:
        raise RuntimeError("Did not complete two nonzero GSM8K updates")
    dist.barrier()
    (output / f"rank-{rank}.ok").touch()
    status("PASS", steps=2, world_size=dist.get_world_size(), policy="shared HP", bitdiff=0)


def main():
    config = Path(sys.argv[1])
    spec = json.loads(config.read_text(encoding="utf-8"))
    device, expected = start()
    if dist.get_world_size() != 256:
        raise ValueError("Expected 16 nodes of 16 ranks")
    ep, replicas = groups()
    meta = Path(spec["metadata"])
    status("loading", ep=128, replicas=2)
    model = load(Path(spec["model"]), meta, Path(spec["stage"]), ep, device, expected)
    dist.barrier()
    status("loaded", allocated_gib=round(torch.npu.memory_allocated() / 2**30, 2))
    loop(model, ShardedAdam(model, replicas), device, meta, config.parent)


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
