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
"""Native Ascend V4.1 paged decoder with explicit TP1 expert exchange and host row access."""
from copy import copy
from functools import wraps
import gc
import json
from pathlib import Path
import tempfile

if __name__ == "__main__":
    import os
    import sys
    from ds41_vrun import configure_native_opp
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = os.environ["LOCAL_RANK"]
    compare_opp = "--compare-opp" in sys.argv[2:]
    configure_native_opp(isolate=compare_opp and os.environ["LOCAL_RANK"] == "1",
                         moe_graph="--moe-graph" in sys.argv[2:])

import torch
from torch import nn
from torch.nn import functional as F

from ds41_vengine import Engine


class DecodeGraph:
    """Fixed-size shared expert and gate, scoped to one layer and one weight version."""

    def __init__(self, stream, pool, verify=False):
        self.stream = stream
        self.pool = pool
        self.verify = verify
        self.graph = None
        self.inputs = self.outputs = None
        self.replays = 0

    def run(self, project, hidden, router):
        if torch.is_grad_enabled():
            raise RuntimeError("Decode graphs are inference only")
        first = self.graph is None
        if first:
            self.inputs = (hidden.clone(), router.clone())
            self.graph = torch.npu.NPUGraph()
            torch.npu.current_stream().synchronize()
            with torch.npu.stream(self.stream):
                expected = project(*self.inputs)
                self.stream.synchronize()
                # Reuse the capture stream without emptying the allocator cache at every layer.
                self.graph.capture_begin(pool=self.pool)
                try:
                    self.outputs = project(*self.inputs)
                finally:
                    self.graph.capture_end()
        else:
            for buf, x in zip(self.inputs, (hidden, router)):
                if buf.shape != x.shape or buf.dtype != x.dtype or buf.device != x.device:
                    raise RuntimeError("Native decode graph input changed")
                buf.copy_(x)
        if not first and self.verify:
            expected = project(hidden, router)
        self.graph.replay()
        self.replays += 1
        if (first or self.verify) and not all(torch.equal(a, b) for a, b in zip(self.outputs, expected, strict=True)):
            raise RuntimeError("Native MoE graph differs from eager projection")
        return self.outputs

    def clear(self):
        if self.graph is not None:
            self.graph.reset()
        self.graph = self.inputs = self.outputs = None
        self.replays = 0


class LocalExperts(nn.Module):
    """Only the routed experts are sharded outside vLLM's singleton default group."""

    is_internal_router = True

    def __init__(self, group, *, compact_ep=False, **options):
        super().__init__()
        self.group = group
        self.compact_ep = compact_ep
        if (options["num_experts"], options["top_k"], options["scoring_func"]) != (384, 6, "sqrtsoftplus"):
            raise ValueError("Unexpected Flash routing policy")
        if options["shared_experts"] is None or options["hash_indices_table"] is not None:
            raise ValueError("Expected separate shared experts and score routing")
        self.limit = options["swiglu_limit"]
        self.scale = options["routed_scaling_factor"]
        # Avoid registering the native gate and shared MLP twice.
        self.refs = (options["gate"], options["shared_experts"])
        self.decode_graph = None
        self.decode_rows = 1
        self.chunk_warmup = False
        self.gate_up_proj = nn.Parameter(torch.empty(3, 4608, 5120, dtype=torch.bfloat16), requires_grad=False)
        self.down_proj = nn.Parameter(torch.empty(3, 5120, 2304, dtype=torch.bfloat16), requires_grad=False)

    def compute(self, x: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        out = []
        for i, part in enumerate(x.split(counts.tolist())):
            gate, up = F.linear(part, self.gate_up_proj[i]).chunk(2, -1)
            value = F.silu(gate.clamp(max=self.limit)) * up.clamp(-self.limit, self.limit)
            out.append(F.linear(value, self.down_proj[i]))
        return torch.cat(out)

    def project(self, hidden_states, router_logits):
        gate, shared = self.refs
        shared_out = shared(hidden_states)
        score = F.softplus(F.linear(router_logits.float(), gate.weight.float())).sqrt()
        ids = (score + gate.e_score_correction_bias).topk(6, dim=-1).indices
        w = score.gather(1, ids)
        w = w / w.sum(-1, keepdim=True)
        return shared_out, ids, w

    def forward(self, hidden_states, router_logits, input_ids=None):
        from ds41_experts import compact_route, route

        if self.decode_graph is not None and hidden_states.size(0) == self.decode_rows:
            shared_out, ids, w = self.decode_graph.run(self.project, hidden_states, router_logits)
            if self.group is None:
                return shared_out.clone()
        elif self.group is None:
            return self.refs[1](hidden_states)
        else:
            shared_out, ids, w = self.project(hidden_states, router_logits)
        if self.chunk_warmup and hidden_states.size(0) > 128:
            y = _warmup_slots(hidden_states, ids, self.group, self.compute)
        elif self.compact_ep:
            y = compact_route(hidden_states, ids, 3, self.group, self.compute, native=True)
        else:
            y = route(hidden_states, ids, 3, self.group, self.compute)
        return (shared_out.float() + self.scale * (y.float() * w[..., None]).sum(1)).to(hidden_states.dtype)


def _warmup_slots(hidden, ids, group, compute):
    """Bound incoming EP traffic for identical dummy tokens on all peers during engine startup."""
    from ds41_experts import compact_route

    return torch.cat([compact_route(x, indices, 3, group, compute, native=True)
                      for x, indices in zip(hidden.split(128), ids.split(128), strict=True)])


def _finish_warmup(model):
    # Real prefill lengths differ across ranks. They must all issue exactly one exchange per layer.
    layers = [m for m in model.modules() if isinstance(m, LocalExperts)]
    if len(layers) != 40 or not all(m.chunk_warmup for m in layers):
        raise RuntimeError("Expected 40 warmup-only EP adapters")
    for layer in layers:
        layer.chunk_warmup = False
    return len(layers)


def _enable_graphs(model):
    layers = [m for m in model.modules() if isinstance(m, LocalExperts)]
    if len(layers) != 40 or any(m.decode_graph is not None for m in layers):
        raise RuntimeError("Expected 40 native MoE layers without active graphs")
    stream = torch.npu.Stream()
    # Layers capture and replay in decoder order, with one synchronous batch at a time.
    # One pool avoids a separate expandable address reservation for every layer.
    pool = torch.npu.graph_pool_handle()
    for layer in layers:
        layer.decode_graph = DecodeGraph(stream, pool, verify=layer.group is None)
    return model._flash_version


def _graph_stats(model):
    graphs = [m.decode_graph for m in model.modules() if isinstance(m, LocalExperts)]
    if len(graphs) != 40 or any(g is None or not g.replays for g in graphs):
        raise RuntimeError("Incomplete native MoE graph replay")
    return dict(version=model._flash_version, layers=len(graphs), min_replays=min(g.replays for g in graphs),
                allocated_gib=torch.npu.memory_allocated() / 2**30, reserved_gib=torch.npu.memory_reserved() / 2**30)


class Rows:
    """One active request per worker. Keep the three preceding ids across paged decode."""

    def __init__(self, meta, stage):
        import numpy as np
        from ds41_storage import FrozenRows

        assets = json.loads((meta / "engram_released.json").read_bytes())
        self.ids = []
        self.table = {}
        self.mapping = np.asarray(assets["token_map"], dtype=np.int64)
        self.pad = assets["pad_token_id"]
        for i, layer in enumerate(assets["layer_ids"]):
            primes = np.array(assets["primes"][i], dtype=np.int64).reshape(3, 8)
            offsets = (primes.cumsum().reshape(3, 8) - primes)
            mult = np.array(assets["multipliers"][i], dtype=np.int64)
            reader = FrozenRows(stage, f"layers.{layer}.engram.embed.weight", int(primes.sum())) if stage else None
            self.table[layer] = (primes, offsets, mult, reader)

    def prepare(self, input_ids, positions, *args, **kwargs):
        n = input_ids.numel()
        device = input_ids.device
        start = int(positions.flatten()[0])
        if start == 0:
            self.ids = []
        tokens = self.ids[:start] + input_ids.flatten().tolist()
        self.ids = tokens
        return self._lookup(self._history(tokens, n), device)

    def _history(self, tokens, n):
        import numpy as np

        recent = self.mapping[[self.pad] * 3 + tokens[-n-3:]]
        return np.stack([recent[-n-k:len(recent)-k] for k in range(4)], -1)

    def _lookup(self, history, device):
        import numpy as np

        n = len(history)
        result = {}
        for layer, (primes, offsets, mult, reader) in self.table.items():
            if reader is None:
                result[layer] = torch.zeros(n, 6144, device=device, dtype=torch.bfloat16)
            else:
                hashes = np.bitwise_xor.accumulate(history * mult, axis=1)[:, 1:, None]
                rows = (hashes % primes + offsets).reshape(n, 24)
                result[layer] = reader(torch.from_numpy(rows)).reshape(n, 6144).to(device)
        return result, torch.ones(n, device=device, dtype=torch.bool)


def sources(actor: nn.Module) -> dict:
    """Map dense projections and merge shared MLP gate/up for TP1."""
    from hyper_rl.workers.engine.model import ModelRegistration, resolve_vllm_model

    config = ModelRegistration("deepseek_v41", "deepseek_v41", "", "", "DeepseekV41ForCausalLM",
                               "deepseek_v41", "deepseek_v41", False)
    mapping = resolve_vllm_model(config, "native")
    state = actor.state_dict()
    result = {}
    for name, val in state.items():
        key = mapping.actor_weight_name(name)
        if name.endswith(".shared_experts.up_proj.weight"):
            continue
        if name.endswith(".shared_experts.gate_proj.weight"):
            key = key.replace(".gate_proj.", ".gate_up_proj.")
            val = (val, state[name.replace(".gate_proj.", ".up_proj.")])
        if key.endswith(".mlp.gate.bias"):
            key = key[:-4] + "e_score_correction_bias"
        if key in result:
            raise RuntimeError("Duplicate native target " + key)
        result[key] = val
    if len(state) != 964 or len(result) != 924:
        raise RuntimeError(f"Incomplete native coverage {len(state)} {len(result)}")
    return result


def native_layout(key, value, target):
    """vLLM packs the TP1 output projection once, after initial load."""
    if key.endswith(".self_attn.wo_a.weight") and target.ndim == 3:
        groups, inputs, outputs = target.shape
        if tuple(value.shape) == (groups * outputs, inputs):
            return value.view(groups, outputs, inputs).transpose(1, 2)
    return value


@torch.no_grad()
def transfer(model: nn.Module, actor: nn.Module, version: int) -> int:
    """Republish into the original native parameters and check every copied slice."""
    if any(isinstance(m, LocalExperts) and m.decode_graph is not None for m in model.modules()):
        raise RuntimeError("Release captured MoE graphs before publishing")
    dest = dict(model.named_parameters())
    src = sources(actor)
    expected = {key.removesuffix("_fp32") for key in dest}
    if expected != set(src):
        raise RuntimeError(f"Native schema: extra={sorted(expected-set(src))[:7]} missing={sorted(set(src)-expected)[:7]}")
    for key, param in dest.items():
        value = src[key.removesuffix("_fp32")]
        if not param.numel():
            dtype, wanted = model._flash_shapes[key]
            param.data = torch.empty(wanted, dtype=dtype, device=param.device)
        chunks = value if isinstance(value, tuple) else (native_layout(key, value, param),)
        shape = (sum(x.size(0) for x in chunks), *chunks[0].shape[1:]) if len(chunks) > 1 else chunks[0].shape
        if tuple(param.shape) != tuple(shape):
            raise RuntimeError(f"Native shape {key}: {param.shape} vs {shape}")
        for x, y in zip(chunks, param.chunk(len(chunks), dim=0) if len(chunks) > 1 else (param,)):
            if x.data_ptr() == y.data_ptr():
                raise RuntimeError("Aliased training weight " + key)
            y.copy_(x)
            for a, b in zip(x.reshape(-1).split(8388608), y.reshape(-1).split(8388608)):
                if not torch.equal(a.to(b.dtype), b):
                    raise RuntimeError("Publication mismatch " + key)
    model._flash_version = version
    return 964


@torch.no_grad()
def release_weights(model: nn.Module) -> int:
    for module in model.modules():
        if isinstance(module, LocalExperts) and module.decode_graph is not None:
            module.decode_graph.clear()
            module.decode_graph = None
    model._flash_shapes = {}
    for name, param in model.named_parameters():
        model._flash_shapes[name] = (param.dtype, param.shape)
        param.data = param.new_empty(0)
    return model._flash_version


def preserve_cache_pages(builder, *, log=False):
    """Keep a kernel tile size from shrinking the page used by the V4.1 slot mapping."""
    original = builder.__init__
    if getattr(original, "_flash_pages", False):
        return
    seen = set()

    @wraps(original)
    def init(self, kv_cache_spec, layer_names, vllm_config, *args, **kwargs):
        if getattr(kv_cache_spec, "model_version", None) == "deepseek_v41":
            page = kv_cache_spec.block_size
            tile = vllm_config.cache_config.block_size
            if log and (page, tile) not in seen:
                seen.add((page, tile))
                print("FLASH cache_pages", json.dumps(dict(spec=page, configured=tile, effective=max(page, tile))),
                      flush=True)
            if page > tile:
                # Do not mutate the shared engine or a spec used by other cache groups.
                vllm_config = copy(vllm_config)
                vllm_config.cache_config = copy(vllm_config.cache_config)
                vllm_config.cache_config.block_size = page
        original(self, kv_cache_spec, layer_names, vllm_config, *args, **kwargs)

    init._flash_pages = True
    builder.__init__ = init


class LayerTrace:
    """Compare the final prompt position and the first decode position on rank zero."""

    def __init__(self):
        self.handles = []
        self.values = {}
        self.prefix = 0

    def attach(self, model, *, native):
        def capture(key, index):
            def hook(module, args, output):
                if not self.prefix or len(args) <= index:
                    return
                x = args[index]
                y = output[0] if isinstance(output, tuple) else output
                if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
                    return
                x = x.detach().reshape(-1, x.shape[-1])
                y = y.detach().reshape(-1, y.shape[-1])
                if x.shape != y.shape:
                    return
                for pos in (0, 1):
                    offset = self.prefix - 1 + pos
                    if native:
                        if len(x) != (1 if pos else self.prefix) or (native, key, pos) in self.values:
                            continue
                        offset = len(x) - 1
                    if offset < len(x):
                        self.values[native, key, pos] = (x[offset].clone(), y[offset].clone())
            return hook

        for i, layer in enumerate(model.model.layers):
            for name in ("self_attn", "mlp"):
                index = int(native and name == "self_attn")
                self.handles.append(getattr(layer, name).register_forward_hook(capture((i, name), index)))

    def start(self, prefix):
        self.values.clear()
        self.prefix = prefix

    def finish(self, actions):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        for pos in range(min(actions, 2)):
            keys = sorted(key for native, key, p in self.values if native and p == pos and
                          (False, key, p) in self.values)
            if not keys:
                print("FLASH trace_unavailable", pos, flush=True)
                continue
            def vectors(native):
                return torch.stack([v for key in keys for v in self.values[native, key, pos]]).float().cpu()
            scores = F.cosine_similarity(vectors(True), vectors(False)).view(-1, 2).tolist()
            for k in range(0, len(keys), 8):
                data = {f"{i}.{name}": [round(n, 6) for n in pair]
                        for (i, name), pair in zip(keys[k:k+8], scores[k:k+8])}
                print("FLASH layer_cos", json.dumps(dict(position=pos, input_output=data)), flush=True)
        self.values.clear()
        self.prefix = 0


def install(meta, stage, group, actor, *, progress=False, full=False, trace=None, rows=None):
    """Use the vendor decoder and attention unchanged, with shard-aware loading and lookup."""
    from vllm import ModelRegistry
    from vllm.plugins import load_general_plugins
    load_general_plugins()
    from vllm_ascend.models.deepseek_v41 import model as native

    if full:
        from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder
        preserve_cache_pages(AscendDSAV41MetadataBuilder, log=progress)

    if rows is None:
        rows = Rows(meta, stage)
    compact_ep = actor.model.layers[0].mlp.experts.compact_ep
    native.FusedMoEFactory = lambda **options: LocalExperts(group, compact_ep=compact_ep, **options)
    # Suppress private multi-hundred-GiB table allocation. The gate remains a native AscendEngram.
    native._engram_enabled_for_runtime = lambda *args: False
    cls = native.AscendDeepseekV41LLMForCausalLM

    prefill = 0

    def with_rows(module, args, kwargs):
        nonlocal prefill
        ids, positions = args[:2]
        lookup, mask = rows.prepare(ids, positions)
        if progress:
            if ids.numel() > 1:
                prefill = len(rows.ids)
            elif prefill and (len(rows.ids) - prefill) % 32 == 0:
                print("FLASH decode", json.dumps(dict(rank=0, generated=len(rows.ids) - prefill)), flush=True)
        kwargs.update(engram_lookups=lookup, engram_mask=mask, engram_pending=None)
        return args, kwargs

    def load_weights(model, weights):
        if [key for key, _ in weights] != ["manifest"] or len(model.model.layers) != 40:
            raise RuntimeError("Invalid native bootstrap")
        with torch.device(next(model.parameters()).device):
            for i in (1, 14):
                model.model.layers[i].engram = native.AscendEngram(model.config, None, f"model.layers.{i}.engram")
        model.model.register_forward_pre_hook(with_rows, with_kwargs=True)
        for module in model.modules():
            if isinstance(module, LocalExperts):
                module.decode_rows = getattr(rows, "width", 1)
                module.chunk_warmup = module.decode_rows == 4 and group is not None and compact_ep
        if trace is not None:
            trace.attach(model, native=True)
        transfer(model, actor, 0)
        print("Native tensors initialized", type(model).__name__, len(list(model.parameters())), flush=True)
        return set(dict(model.named_parameters()))

    cls.load_weights = load_weights
    ModelRegistry.register_model("DeepseekV41ForCausalLM", cls)
    return cls


def native_config(flat: dict) -> dict:
    """Feed the vendor config constructor its text fields before Transformers normalizes RoPE."""
    text = dict(flat)
    root = {k: text.pop(k) for k in ("model_type", "architectures", "dtype", "transformers_version",
                                     "bos_token_id", "eos_token_id", "pad_token_id", "image_token_id") if k in text}
    if (text["num_hidden_layers"], text["n_routed_experts"], text["engram_layer_ids"]) != (40, 384, [1, 14]):
        raise ValueError("Expected the full Miles text model")
    text.setdefault("num_hash_layers", 0)
    text.setdefault("expert_dtype", "bf16")
    return dict(root, text_config=text, vision_config={})


class NativeEngine(Engine):
    def __init__(self, meta, stage, group, actor, rank, *, capacity=256, moe_graph=False, probe_rows=None):
        from safetensors.torch import save_file
        from vllm import LLM
        from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

        self.tmp = tempfile.TemporaryDirectory()
        folder = Path(self.tmp.name)
        cfg = native_config(json.loads((meta / "config.json").read_bytes()))
        # The v5 tokenizer may round-trip the flattened config before setting the instance attributes.
        DeepseekV41Config.max_position_embeddings = cfg["text_config"]["max_position_embeddings"]
        (folder / "config.json").write_text(json.dumps(cfg))
        for name in ("tokenizer.json", "tokenizer_config.json"):
            (folder / name).symlink_to((meta / name).resolve())
        save_file({"manifest": torch.tensor([0])}, str(folder / "model.safetensors"), metadata={"format": "pt"})
        batch = 1 if probe_rows is None else probe_rows.width
        if probe_rows is not None:
            if batch != 4 or capacity != 512 or (stage is None) != (group is None):
                raise ValueError("Expected four synchronized requests and a 512-token context")
            if group is not None and (group.size() != 128 or not all(v[3] is not None for v in probe_rows.table.values())):
                raise ValueError("Full four-request validation requires EP128 and both frozen Engram tables")
        self.trace = LayerTrace() if batch == 1 and capacity > 256 and (rank == 0 or stage is None) else None
        cls = install(meta, stage, group, actor, progress=self.trace is not None, full=capacity > 256,
                      trace=self.trace, rows=probe_rows)
        cache_mib = 640 if batch == 4 else (160 if stage is None and capacity > 256 else 512)
        self.llm = LLM(model=str(folder), tokenizer=str(folder), skip_tokenizer_init=False,
                       dtype="bfloat16", enforce_eager=True, language_model_only=True,
                       max_model_len=capacity, tensor_parallel_size=1, max_num_seqs=batch, block_size=128,
                       max_num_batched_tokens=capacity if batch == 1 else 1024,
                       enable_prefix_caching=False, enable_chunked_prefill=False,
                       additional_config={"weight_nz_mode": 0},
                       gpu_memory_utilization=0.48, kv_cache_memory_bytes=cache_mib * 1024**2,
                       async_scheduling=False, seed=4800 + rank, logprobs_mode="raw_logprobs")
        if batch == 4 and group is not None and actor.model.layers[0].mlp.experts.compact_ep:
            if self.llm.apply_model(_finish_warmup) != [40]:
                raise RuntimeError("Failed to restore single-exchange routing before rollout")
            if rank == 0:
                print("FLASH batch4_warmup chunks=128 layers=40 runtime_chunking=off", flush=True)
        name = self.llm.apply_model(lambda m: type(m).__name__)
        if name != [cls.__name__]:
            raise RuntimeError(f"Wrong native implementation {name}")
        self.implementation = name[0]
        self.version = 0
        self.moe_graph = moe_graph
        self._prepare_decode()

    def _prepare_decode(self):
        self._last_replays = 0
        if self.moe_graph and self.llm.apply_model(_enable_graphs) != [self.version]:
            raise RuntimeError("Wrong version for native MoE capture")

    def graph_stats(self):
        stats, = self.llm.apply_model(_graph_stats)
        if stats["version"] != self.version:
            raise RuntimeError("Stale native MoE graph version")
        stats["batch_replays"] = stats["min_replays"] - self._last_replays
        self._last_replays = stats["min_replays"]
        return stats

    def release(self):
        torch.npu.synchronize()
        if self.llm.apply_model(release_weights) != [self.version]:
            raise RuntimeError("Native release failed")
        gc.collect()
        torch.npu.empty_cache()
        self._released = True

    def restore_unchanged(self, actor: nn.Module) -> int:
        """Reload the same policy after a verified no-op batch without advancing its version."""
        if not getattr(self, "_released", False):
            raise RuntimeError("Same-version reload requires released inference weights")
        if self.llm.apply_model(lambda m: transfer(m, actor, self.version)) != [964]:
            raise RuntimeError("Invalid native policy restoration")
        self._released = False
        self._prepare_decode()
        return 964

    def publish(self, actor, version):
        if version != self.version + 1 or self.llm.apply_model(lambda m: transfer(m, actor, version)) != [964]:
            raise RuntimeError("Invalid native publication")
        self.version = version
        self._released = False
        self._prepare_decode()
        return 964


def _separate_pages(model: nn.Module, *, compact: bool, all_layers: bool) -> int:
    """Probe only. Give each selected owner empty private pages before a fresh request."""
    suffixes = (".swa_cache_layer", ".long_kv_cache", ".state_cache") if all_layers else (".long_kv_cache",)
    count = 0
    for name, module in model.named_modules():
        if not f".{name}".endswith(suffixes):
            continue
        cache = module.kv_cache
        old = cache[0]
        if compact or old.is_contiguous():
            new = old.new_zeros(old.shape)
        else:
            backing = old.new_zeros((old.shape[0], old.stride(0)))
            new = backing.as_strided(old.shape, old.stride())
        module.bind_kv_cache(new)
        if module.kv_cache[0].data_ptr() != new.data_ptr():
            raise RuntimeError(f"Failed to bind a private cache for {name}")
        count += 1
    return count


_PREFIXES = (75, 76, 129)
_TRACE_LAYERS = (0, 1, 2, 3, 8, 14, 20, 21, 39)


def _compare_positions(engine: NativeEngine, mode: str) -> dict:
    """Compare one native incremental token with the identical token in a fresh prefill."""
    trace = engine.trace
    pairs = {}
    for n in _PREFIXES:
        prompt = [0] + list(range(100, 99 + n))
        trace.start(n)
        ids, _ = engine.generate(prompt, 2, 41)
        decode = {key: values for (_, key, pos), values in trace.values.items() if pos == 1}
        trace.start(n + 1)
        engine.generate(prompt + ids[:1], 1, 41)
        out = {}
        for i in _TRACE_LAYERS:
            key = (i, "self_attn")
            prefill = trace.values[True, key, 0]
            out[i] = [round(F.cosine_similarity(x.float().cpu(), y.float().cpu(), dim=0).item(), 6)
                      for x, y in zip(decode[key], prefill)]
        print("NATIVE PAGE COMPARE", mode, n, json.dumps(out), flush=True)
        pairs[n + 1] = out
    return pairs


def compare_pages(engine: NativeEngine, rank: int) -> None:
    """Compare shared and private cache planes, with and without padding between pages."""

    def geometry(model):
        views = {}
        for name, module in model.named_modules():
            if not name.endswith((".swa_cache_layer", ".long_kv_cache", ".state_cache")):
                continue
            cache = getattr(module, "kv_cache", None)
            if isinstance(cache, (tuple, list)) and cache and isinstance(cache[0], torch.Tensor):
                x = cache[0]
                views[name] = (x.data_ptr(), tuple(x.shape), tuple(x.stride()))
        return views

    views, = engine.llm.apply_model(geometry)
    first = {}
    for name, (addr, shape, stride) in views.items():
        first[addr] = name
        if ".layers.2." in name:
            print("NATIVE VIEW", name, shape, stride, flush=True)
    print("NATIVE VIEWS", len(views), len(first), flush=True)
    _compare_positions(engine, f"shared-{rank}")
    compact = bool(rank % 2)
    for all_layers in (False, True):
        mode = ("all" if all_layers else "long") + ("-compact" if compact else "-strided")
        torch.npu.synchronize()
        count, = engine.llm.apply_model(lambda m: _separate_pages(m, compact=compact, all_layers=all_layers))
        print("NATIVE PRIVATE", mode, count, flush=True)
        _compare_positions(engine, mode)


def _causal_indices(tokens: int, length: int, ratio: int, topk: int, device: torch.device) -> torch.Tensor:
    """Enumerate visible compressed keys for a single short request."""
    if length // ratio > topk or not 0 < tokens <= length:
        raise ValueError("Expected one short sequence with full top-k coverage")
    columns = torch.arange(topk, device=device, dtype=torch.int32)
    ends = torch.arange(length - tokens + 1, length + 1, device=device, dtype=torch.int32)
    return torch.where(columns[None] < (ends[:, None] // ratio), columns[None], -1)


def _read_pages(cache: torch.Tensor, table: torch.Tensor, length: int, start: int = 0) -> torch.Tensor:
    """Read only the visible logical rows of one request, skipping evicted SWA pages."""
    if not 0 <= start < length:
        raise ValueError(f"Invalid cache range [{start}, {length})")
    page_size = cache.shape[1]
    first, offset = divmod(start, page_size)
    end = (length + page_size - 1) // page_size
    pages = table[0, first:end].cpu().tolist()
    if len(pages) != end - first or not all(0 <= page < cache.shape[0] for page in pages):
        raise ValueError(f"Bad page table {pages} for {length} rows")
    rows = torch.cat([cache[p].detach().cpu() for p in pages])
    return rows[offset:offset + length - start].reshape(length - start, -1).float()


def _device_rows(cache, table, start, end):
    """Gather a short unpadded range on device, including non-contiguous cache planes."""
    if not 0 <= start < end or cache.ndim != 4 or cache.shape[2] != 1:
        raise ValueError("Invalid single-head cache interval")
    slots = torch.arange(start, end, dtype=torch.long, device=cache.device)
    pages = table[0].index_select(0, slots // cache.shape[1]).long()
    if not ((pages >= 0) & (pages < len(cache))).all().item():
        raise ValueError("Invalid page in active cache interval")
    return cache[pages, slots % cache.shape[1], 0, :]


def _single_query(q, raw, compressed, sink, scale):
    """Probe the last token without the fused single-query kernel."""
    if q.ndim != 3 or q.shape[0] != 1 or q.shape[1] != sink.numel():
        raise ValueError("Expected one TND query and one sink per head")
    keys = torch.cat((raw, compressed)).float()
    scores = q[0].float() @ keys.T * scale
    weights = torch.cat((scores, sink.float().reshape(-1, 1)), dim=1).softmax(dim=1)
    return (weights[:, :-1].contiguous() @ keys).to(q.dtype).unsqueeze(0)


def _validate_decode(reports: dict, pairs: dict) -> None:
    """Reject incomplete traces, missing compressed keys and divergent native decode."""
    for prefix in _PREFIXES:
        length = prefix + 1
        report = reports.get(length, {})
        scores = report.get("op_vs_ref", [])
        if (report.get("coverage") != [True, True] or len(scores) != 2
                or not all(0.999 <= score <= 1.0001 for score in scores)):
            raise RuntimeError(f"Native CSA comparison failed at length={length}: {report}")
        for layer in _TRACE_LAYERS:
            pair = pairs.get(length, {}).get(layer, [])
            if len(pair) != 2 or not all(0.99 <= score <= 1.0001 for score in pair):
                raise RuntimeError(f"Decode/prefill mismatch at length={length} layer={layer}: {pair}")


def _compare_attention(engine: NativeEngine, rank: int, compare_opp: bool, *, validate=False) -> None:
    """Use the same native attention op with vendor selection and exhaustive short-context selection."""
    from unittest.mock import patch
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl

    original = AscendDSAV41Impl._forward_attention
    decode = {}
    reports = {}
    mode = ("isolated" if rank else "combined") if compare_opp else ("all-keys" if rank else "vendor")
    if validate:
        mode = f"native-{rank}"

    def run(impl, attn, q, metadata, compressed_indices, *, source_cache=None):
        ratio = impl.role.compress_ratio
        if not ratio:
            return original(impl, attn, q, metadata, compressed_indices, source_cache=source_cache)
        length = int(metadata.swa.seq_lens[0])
        ids = compressed_indices
        if mode == "all-keys":
            ids = _causal_indices(q.shape[0], length, ratio, impl.topology.index_topk, q.device)
        out = original(impl, attn, q, metadata, ids, source_cache=source_cache)
        if ".layers.2." not in impl.prefix:
            return out
        start = max(0, length - attn.window_size)
        raw = _read_pages(attn.dsa_attn.swa_cache_layer.kv_cache[0], metadata.swa.block_table, length, start)
        cmp = _read_pages(attn.long_kv_cache.kv_cache[0], metadata.attention.block_table, length // ratio)
        query = q[-1].reshape(-1, raw.shape[-1]).float().cpu()
        native = out[-1].reshape_as(query).float().cpu()
        keys = torch.cat((raw, cmp))
        scores = query @ keys.T * attn.softmax_scale
        scores = torch.cat((scores, attn.attn_sink.detach().float().cpu().reshape(-1, 1)), 1)
        reference = scores.softmax(-1)[:, :-1] @ keys
        vectors = dict(query=query, raw=raw, compressed=cmp, output=native, reference=reference)
        selected = ids[-1].reshape(-1).cpu().tolist()
        coverage = sorted(x for x in selected if x >= 0) == list(range(len(cmp)))

        def cos(x, y):
            return round(F.cosine_similarity(x.flatten().double(), y.flatten().double(), dim=0).item(), 6)

        quality = cos(native, reference)
        if len(q) == 1:
            decode[length] = (vectors, coverage, quality)
        elif length in decode:
            first, covers, before = decode.pop(length)
            report = {name: cos(value, first[name]) for name, value in vectors.items()}
            report.update(coverage=[covers, coverage], op_vs_ref=[before, quality])
            reports[length] = report
            print("NATIVE ATTENTION", mode, length, json.dumps(report), flush=True)
        return out

    with patch.object(AscendDSAV41Impl, "_forward_attention", run):
        pairs = _compare_positions(engine, mode)
    if validate:
        _validate_decode(reports, pairs)
        print(f"PASS native decode rank={rank}", flush=True)
        return

    def explicit(impl, attn, q, metadata, compressed_indices, *, source_cache=None):
        ratio = impl.role.compress_ratio
        if not ratio or len(q) != 1:
            return original(impl, attn, q, metadata, compressed_indices, source_cache=source_cache)
        length = int(metadata.swa.seq_lens[0])
        if metadata.swa.num_reqs != 1 or ratio not in (1, 2) or length // ratio > impl.topology.index_topk:
            raise ValueError("Probe requires a single request with complete compressed history")
        if source_cache is None:
            from vllm.forward_context import get_forward_context
            source_cache = get_forward_context().no_compile_layers[impl.long_kv_source_prefix].kv_cache[0]
        raw = _device_rows(attn.dsa_attn.swa_cache_layer.kv_cache[0], metadata.swa.block_table,
                           max(0, length - attn.window_size), length)
        cmp = _device_rows(source_cache, metadata.attention.block_table, 0, length // ratio)
        return _single_query(q, raw, cmp, attn.attn_sink, attn.softmax_scale)

    if mode in ("combined", "all-keys"):
        with patch.object(AscendDSAV41Impl, "_forward_attention", explicit):
            _compare_positions(engine, "explicit-decode")


def _check_continuous(attention, device, heads, ratio):
    """Exercise HP's forward and gradient bindings on the same two-bank marker."""
    size = 384
    count = size // ratio if ratio else 0
    q = torch.zeros(1, heads, size, 512, device=device, dtype=torch.bfloat16)
    raw = q.new_zeros(1, 1, size, 512)
    raw[..., 0] = 1
    sink = torch.zeros(heads, device=device, dtype=torch.float32)
    inputs = [q, raw, sink]
    cmp = ids = None
    if ratio:
        cmp = q.new_zeros(1, count, 512)
        cmp[..., 1] = 1
        inputs.append(cmp)
        ids = _causal_indices(size, size, ratio, count, device).unsqueeze(0)
    for t in inputs:
        t.requires_grad_(True)
    out = attention(q, raw, cmp, ids, sink, 512**-0.5, ratio, 128, 0, ((0, size, 0, count, 0),))
    expected = torch.tensor([128, count], dtype=torch.float32) / (129 + count)
    torch.testing.assert_close(out[0, -1, :, :2].detach().float().cpu(), expected.expand(heads, 2),
                               atol=0.004, rtol=0.)
    out[0, -1, :, 0].float().sum().backward()
    for t in inputs:
        if t.grad is None or not torch.isfinite(t.grad).all().item() or not t.grad.abs().max().item():
            raise RuntimeError(f"Invalid continuous attention gradient for {tuple(t.shape)} ratio={ratio}")


def check_attention_branches(meta: Path, device: torch.device, rank: int) -> None:
    """Check visibility of the two independent KV banks before using a full checkpoint."""
    from hyper_rl.unified_execution.ops.attention.paged_sparse_mla import PagedSparseMLA

    config = json.loads((meta / "config.json").read_bytes())
    heads = config["num_attention_heads"]
    ratios = sorted(set(config["compress_ratios"][:40]) - {0})
    if ratios != [1, 2]:
        raise ValueError(f"Unexpected Miles compression ratios {ratios}")
    for ratio in ratios:
        PagedSparseMLA(device, heads, (ratio,))
        print(f"PASS native KV visibility rank={rank} heads={heads} ratio={ratio}", flush=True)


def synthetic_actor(meta: Path, device: torch.device) -> nn.Module:
    """Allocate one synthetic EP128 shard for native decoder development probes."""
    from ds41_model import skeleton
    from ds41_experts import shard_experts

    class TestGroup:
        def size(self):
            return 128

    from unittest.mock import patch
    actor = skeleton(meta, meta / "engram_released.json")
    for layer in actor.model.layers:
        if hasattr(layer, "engram"):
            del layer.engram.embed
    with patch("torch.distributed.get_world_size", return_value=128):
        shard_experts(actor, TestGroup())
    actor.to_empty(device=device)
    return actor


def probe(meta: Path, pages=False, attention=False, compare_opp=False, branches=False, validate=False,
          moe_graph=False) -> None:
    """Exercise native layout on a single Die. Synthetic values never enter the real job."""
    from ds41_vrun import initialize
    import os
    rank, device, *_ = initialize(inference_probe=compare_opp and os.environ["LOCAL_RANK"] == "1")
    if moe_graph and not validate:
        raise ValueError("Use --check-native to test decode graphs")
    if validate and (pages or attention or compare_opp):
        raise ValueError("Native verification requires the unmodified combined environment")
    if branches or validate:
        check_attention_branches(meta, device, rank)
        if not compare_opp:
            from hyper_parallel.components.ops.impl.dsa._sparse_flash_mla import sparse_flash_mla
            heads = json.loads((meta / "config.json").read_bytes())["num_attention_heads"]
            for ratio in (0, 1, 2):
                _check_continuous(sparse_flash_mla, device, heads, ratio)
                print(f"PASS HP attention gradient rank={rank} heads={heads} ratio={ratio}", flush=True)
        if not validate:
            return
    actor = synthetic_actor(meta, device)
    with torch.no_grad():
        torch.manual_seed(41)
        for p in actor.parameters():
            p.zero_()
        if pages or attention or compare_opp or validate:
            for name, param in actor.named_parameters():
                if "norm" in name and name.endswith(".weight"):
                    param.fill_(1)
                elif "embed_tokens.weight" in name or (".self_attn." in name and param.ndim == 2):
                    param.normal_(0, 0.01)
                elif moe_graph and name.endswith(".mlp.gate.weight"):
                    param.normal_(0, 0.01)
            engine = NativeEngine(meta, None, None, actor, rank, capacity=384, moe_graph=moe_graph)
            if attention or compare_opp or validate:
                _compare_attention(engine, rank, compare_opp, validate=validate)
            else:
                compare_pages(engine, rank)
            if moe_graph:
                print("NATIVE GRAPH", rank, engine.graph_stats(), flush=True)
                engine.release()
                for name, param in actor.named_parameters():
                    if name.endswith(".mlp.gate.weight"):
                        param.neg_()
                engine.publish(actor, 1)
                engine.generate([0, 42, 101], 4, 42)
                stats = engine.graph_stats()
                print("NATIVE GRAPH", rank, stats, flush=True)
                if stats["min_replays"] < 2:
                    raise RuntimeError("Expected multiple replays after publishing")
            engine.release()
            if moe_graph:
                print(f"PASS native MoE graph rank={rank}", flush=True)
            return
        # Distinguish a group-wise transpose from a reshape even with synthetic weights.
        projection = actor.model.layers[0].self_attn.o_a_proj.weight
        projection[1025, 7] = 1
    engine = NativeEngine(meta, None, None, actor, rank)
    def marker(model):
        weight = model.model.layers[0].self_attn.wo_a.weight
        return weight[1, 7, 1].item()

    if engine.llm.apply_model(marker) != [1.0]:
        raise RuntimeError("Unexpected native wo_a packing")
    ids, lp = engine.generate([0, 99, 233, 45, 123], 2, 41)
    print("NATIVE LAYOUT ONLY", ids, lp, flush=True)
    engine.release()
    with torch.no_grad():
        projection[1025, 7] = 2
    engine.publish(actor, 1)
    if engine.llm.apply_model(marker) != [2.0]:
        raise RuntimeError("Stale native wo_a after publication")
    engine.generate([0, 42, 101], 2, 42)
    print("PASS native layout only", flush=True)


if __name__ == "__main__":
    probe(Path(sys.argv[1]), pages="--compare-pages" in sys.argv[2:],
          attention="--compare-attention" in sys.argv[2:], compare_opp=compare_opp,
          branches="--check-branches" in sys.argv[2:], validate="--check-native" in sys.argv[2:],
          moe_graph="--moe-graph" in sys.argv[2:])
