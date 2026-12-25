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
"""Multi-node adaptations for the Hyper-RL runtime.

The upstream runtime assumes that every trainer rank runs on one host:
- `config.validate` requires rollout devices to equal the global trainer world;
- `trainer.build` rejects a local world that differs from the global world;
- every node's local rank 0 would launch a loopback vLLM server.

These patches keep the shared-endpoint contract while allowing trainer ranks on
additional nodes: one vLLM server runs on the coordinator host (or an external
cluster service is addressed directly), other nodes reach it through the
loopback relay (tcp_proxy), and the launcher-provided startup barrier aligns all
ranks before gloo builds its mesh. Install once per process, before importing
the trainer runtime (`hyper_rl.launcher.multinode_entry` does this).
"""
from __future__ import annotations

import collections
import dataclasses
import json
import logging
import os
import tempfile
import time
from functools import cache
from importlib import import_module
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from hyper_rl.config import validate as validation
from hyper_rl.config.validate import _validate_moe_parallelism, _validate_router_replay, model_parallel_size
from hyper_rl.rollout import topology as topology_module
from hyper_rl.rollout.topology import _device_ids
from hyper_rl.trainer import build as build_module
from hyper_rl.trainer.build import _TrainerBuilder


def _local_world_size(global_world: int) -> int:
    return int(os.environ.get("LOCAL_WORLD_SIZE", str(global_world)))


def _startup_barrier(key: str, timeout_s: int = 1800) -> None:
    """Wait until every torchrun worker reached Python before gloo builds its mesh.

    Gloo's full mesh gives connection-refused peers only a few quick retries, so
    one rank that is still importing while the rest call init_process_group
    wedges the whole job. The barrier uses the shared work filesystem (one file
    per rank) provided by the launcher, so it needs no extra port.
    """
    try:
        if dist.is_initialized():
            return
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        token = os.environ["HX_BARRIER_TOKEN"]
        # Shared-filesystem rendezvous: HX_BARRIER_DIR wins, then the run
        # directory exported by the launcher, then a local temp directory.
        base = os.environ.get("HX_BARRIER_DIR") or os.path.join(
            os.environ.get("HYPER_RL_FAILURE_DIR", tempfile.gettempdir()), ".barrier"
        )
        directory = Path(base) / token
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{key}_rank{rank}").touch()
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if len(list(directory.glob(f"{key}_rank*"))) >= world:
                return
            time.sleep(0.5)
        raise RuntimeError(
            "Trainer ranks did not reach the startup barrier: "
            f"seen={len(list(directory.glob(f'{key}_rank*')))}, world={world}, dir={directory}"
        )
    except KeyError:
        # Single-process tools without torchrun/launcher env keep the legacy path.
        return


@cache
def install() -> None:
    """Install the runtime adapters once per trainer process."""
    _install_validation()
    _install_topology()
    if os.environ.get("HX_MULTINODE") == "1":
        _install_ipc()
    _install_model_defaults()
    _install_host_optimizer()
    _install_publication()
    _install_startup_barrier()


def _replace_hook(owner, name, replacement):
    """Check the runtime hook exists before replacing it and return its original implementation."""
    original = getattr(owner, name)
    if not callable(original):
        raise TypeError(f"Expected a callable runtime hook: {owner}.{name}")
    setattr(owner, name, replacement)
    return original


def _install_validation():
    """Set the supported rollout modes and validate local device ownership."""

    def validate_colocated(vllm, fsdp, trainer_world_size, rollout_dp, rollout_tp):
        local_world = _local_world_size(trainer_world_size)
        if trainer_world_size <= 1:
            raise ValueError("Colocated rollout requires a multi-rank Trainer topology")
        if not bool(fsdp.get("reshard_after_forward", True)):
            raise ValueError(
                "Colocated rollout requires train.fsdp_config.reshard_after_forward=true"
            )
        if "visible_devices" in vllm:
            raise ValueError(
                "Colocated rollout derives its physical NPUs from the Trainer; "
                "remove rollout.vllm.visible_devices"
            )
        rollout_devices = rollout_dp * model_parallel_size(vllm)
        if rollout_devices > local_world or local_world % rollout_devices:
            raise ValueError(
                "Colocated rollout devices must divide each node's local Trainer world: "
                f"data_parallel_size={rollout_dp}, tensor_parallel_size={rollout_tp}, "
                f"rollout_devices={rollout_devices}, local_world_size={local_world}, "
                f"trainer_world_size={trainer_world_size}"
            )
        if trainer_world_size % local_world:
            raise ValueError(
                "Trainer world must be a multiple of the per-node local world: "
                f"world_size={trainer_world_size}, local_world_size={local_world}"
            )

    _replace_hook(validation, "_validate_colocated_vllm", validate_colocated)

    def validate_model_scope(config, model):
        if model.family in ("deepseek_v41", "deepseek_v4"):
            # The upstream MoE branch only accepts colocated rollouts, which
            # cannot span hosts. Disjoint rollouts (external server NPUs on
            # global rank 0's host) keep the same GRPO/EP boundaries.
            _validate_router_replay(config, model)
            train = validation.required_mapping(config, "train")
            rollout = validation.required_mapping(config, "rollout")
            vllm = validation.optional_mapping(rollout, "vllm")
            if (
                rollout.get("engine") != "vllm"
                or vllm.get("deployment", "colocated") not in ("colocated", "disjoint", "cluster")
                or vllm.get("model_implementation", "native") not in ("native", "unified")
            ):
                raise ValueError(
                    "DeepSeek-V4(.1) requires vLLM native rollout (colocated, disjoint or cluster)"
                )
            if validation.required_mapping(config, "algorithm").get("name") != "grpo":
                raise ValueError("DeepSeek-V4(.1) currently supports GRPO only")
            for name in ("enable_expert_parallel", "enable_eplb"):
                if not isinstance(vllm.get(name, False), bool):
                    raise ValueError(f"rollout.vllm.{name} must be a boolean")
            if vllm.get("enable_eplb", False):
                raise ValueError("DeepSeek-V4(.1) does not support enable_eplb")
            _validate_moe_parallelism(train, model)
            return None
        return original_model_scope(config, model)

    original_model_scope = _replace_hook(validation, "_validate_model_scope", validate_model_scope)
    # resolve.py imports the validator directly; rebind its module-level name.
    try:
        resolve_module = import_module("hyper_rl.config.resolve")

        if hasattr(resolve_module, "_validate_model_scope"):
            _replace_hook(resolve_module, "_validate_model_scope", validate_model_scope)
    except (ImportError, AttributeError):
        pass

    def validate_shared(metadata, deployment, world_size, expected_devices):
        # The upstream signature includes global size, but device counts are local.
        del world_size
        if not metadata:
            raise ValueError("Shared rollout metadata is empty")
        if deployment == "cluster":
            # Externally launched multi-node service: only the endpoint is shared.
            endpoints = {(host, port) for _, host, port, _ in metadata}
            if len(endpoints) != 1:
                raise ValueError(
                    f"Cluster rollout requires the same endpoint on every rank: endpoints={endpoints!r}"
                )
            return
        for rank, (local_world, _, _, devices) in enumerate(metadata):
            colocated = deployment == "colocated"
            count = local_world if colocated else expected_devices
            device_ids = [device.strip() for device in str(devices).split(",")]
            if all(device_ids) and len(set(device_ids)) == len(device_ids) == int(count):
                continue
            if colocated:
                raise ValueError(
                    "Colocated rollout requires one unique visible NPU per local Trainer rank: "
                    f"rank={rank}, local_world_size={local_world}, devices={devices!r}"
                )
            raise ValueError(
                "Disjoint rollout requires DP x PCP x TP unique devices on every rank: "
                f"rank={rank}, devices={devices!r}, expected={expected_devices}"
            )
        endpoints = {(host, port) for _, host, port, _ in metadata}
        if len(endpoints) != 1:
            raise ValueError(
                f"Shared rollout requires the same endpoint on every rank: endpoints={endpoints!r}"
            )
        mappings = {devices for _, _, _, devices in metadata}
        if len(mappings) != 1:
            raise ValueError(
                f"Shared rollout requires the same full physical NPU set on every rank: mappings={mappings!r}"
            )

    _replace_hook(build_module, "_validate_shared_vllm_metadata", validate_shared)


def _install_topology():
    """Resolve trainer and rollout devices independently on each host."""
    original_topology = topology_module.resolve_vllm_rollout_topology

    def visible_rollout_devices(config, environment, deployment, parallel_sizes, trainer_world_size):
        """Allow a colocated rollout to use a prefix of each node's trainer NPUs."""
        data_parallel_size, _ = parallel_sizes
        rollout_count = data_parallel_size * topology_module.model_parallel_size(config)
        if deployment != "colocated":
            return original_visible(
                config, environment, deployment, parallel_sizes, trainer_world_size
            )
        if "visible_devices" in config:
            raise ValueError(
                "Colocated rollout derives its physical NPUs from the Trainer; "
                "remove rollout.vllm.visible_devices"
            )
        training_devices = _device_ids(
            environment.get(
                "ASCEND_RT_VISIBLE_DEVICES",
                ",".join(str(rank) for rank in range(trainer_world_size)),
            ),
            "ASCEND_RT_VISIBLE_DEVICES",
        )
        if len(training_devices) != trainer_world_size:
            raise ValueError(
                "Colocated rollout requires one visible NPU per trainer rank: "
                f"world_size={trainer_world_size}, devices={training_devices}"
            )
        if rollout_count > trainer_world_size or trainer_world_size % rollout_count:
            raise ValueError(
                "Colocated rollout devices must divide the Trainer world: "
                f"rollout_devices={rollout_count}, world_size={trainer_world_size}"
            )
        return training_devices[:rollout_count]

    original_visible = _replace_hook(topology_module, "_visible_rollout_devices", visible_rollout_devices)

    def resolve_topology(config, environment):
        resolved = original_topology(config, environment)
        if str(config.get("deployment", "disjoint")) == "cluster":
            # The external service is owned by its launcher, never by a Trainer rank.
            return dataclasses.replace(resolved, server_owner=False)
        # Only the global coordinator launches/owns the single loopback server.
        owner = int(environment.get("RANK", os.environ.get("RANK", "0"))) == 0
        return dataclasses.replace(resolved, server_owner=owner)

    topology_module.resolve_vllm_rollout_topology = resolve_topology
    try:
        vllm_module = import_module("hyper_rl.rollout.vllm")

        vllm_module.resolve_vllm_rollout_topology = resolve_topology
    except (ImportError, AttributeError):
        pass


def _install_ipc():
    """Restrict IPC ownership to the rollout host and isolate its server."""
    # IPC publication assumes every trainer rank shares a device with one rollout
    # worker. Here only the rollout host's ranks do, so scope device ownership and
    # handle export to that host while every rank still joins the weight broadcast.
    ipc_module = import_module("hyper_rl.weight_sync.ipc")

    def device_order(physical_device_ids: list[Any]) -> tuple[Any, ...]:
        """Order the owner host devices by their visible IDs."""
        visible = tuple(
            value.strip()
            for value in os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
            if value.strip()
        )
        owner_prefix = str(physical_device_ids[0]).rsplit("-", maxsplit=1)[0]
        owner_ids = [
            value for value in physical_device_ids
            if str(value).rsplit("-", maxsplit=1)[0] == owner_prefix
        ]
        by_id = {str(value).rsplit("-", maxsplit=1)[-1]: value for value in owner_ids}
        if (
            not visible
            or set(visible) != set(by_id)
            or len(by_id) != len(owner_ids)
            or len(by_id) != len(visible)
        ):
            raise RuntimeError(
                "IPC devices differ from ASCEND_RT_VISIBLE_DEVICES: "
                f"{visible}, {physical_device_ids}"
            )
        return tuple(by_id[value] for value in visible)

    class TransportHooks(ipc_module.IPCWeightTransport):
        """Methods bound to the runtime implementation during installation."""

        _context: ipc_module.IPCContext | None

        def prepare(self, client: Any, destination_tp_size: int) -> ipc_module.IPCContext:
            """Resolve IPC ownership across all trainer ranks."""
            if destination_tp_size != self._tensor_parallel_size:
                raise ValueError("IPC destination size differs from rollout TP")
            endpoint = ipc_module.shared_endpoint(client)
            if self._context is not None:
                if endpoint != self._context.endpoint:
                    raise RuntimeError("IPC rollout endpoint changed after transport initialization")
                return self._context
            # Load the Ascend extension only when the IPC transport is first used.
            engine = import_module("vllm_ascend.distributed.weight_transfer.npu_ipc_engine")
            device_id = engine.npu_generate_uuid()
            physical_ids = [None] * ipc_module.dist.get_world_size()
            ipc_module.dist.all_gather_object(physical_ids, device_id)
            ordered = device_order(physical_ids)
            worker_count = self._data_parallel_size * self._tensor_parallel_size
            workers = ipc_module.resolve_physical_worker_topology(
                ordered[:worker_count],
                data_parallel_size=self._data_parallel_size,
                tensor_parallel_size=self._tensor_parallel_size,
            )
            local_worker = next(
                (worker for worker in workers if worker.physical_device_id == device_id), None
            )
            self._context = ipc_module.IPCContext(endpoint, device_id, local_worker, workers)
            return self._context

    _replace_hook(ipc_module.IPCWeightTransport, "_device_order", staticmethod(device_order))
    ipc_module.IPCWeightTransport.prepare = TransportHooks.prepare

    # Trainer and rollout processes share the rollout host. Give the vLLM
    # server its own host-socket range so its HCCL setups cannot collide
    # with the trainer's process groups.
    try:
        vllm_module = import_module("hyper_rl.rollout.vllm")

        engine_class = vllm_module.VLLMGenerationEngine
        client_class = vllm_module.VLLMHTTPClient

        class ServerHooks(engine_class):
            """Methods bound to the runtime implementation during installation."""

            def server_command(self, host: str, port: int) -> list[str]:
                """Apply launcher overrides to the server command."""
                command = original_command(self, host, port)
                # Upstream only disables FRACTAL_NZ for colocated rollout; direct
                # weight publication needs it disabled for disjoint deployment too.
                index = None
                for position, value in enumerate(command):
                    if value == "--additional-config":
                        index = position + 1
                if index is not None:
                    try:
                        additional = json.loads(command[index])
                    except ValueError:
                        additional = {}
                    additional.setdefault("weight_nz_mode", 0)
                    command[index] = json.dumps(additional)
                else:
                    command.extend(("--additional-config", json.dumps({"weight_nz_mode": 0})))
                # Crop checkpoints without Engram layers must not pass
                # --engram-config: vLLM rejects it for an empty n-gram layer set.
                try:
                    rollout_config = Path(self._rollout_dir) / "config.json"
                    if rollout_config.is_file():
                        model_config = json.loads(rollout_config.read_text(encoding="utf-8"))
                        text_config = model_config.get("text_config", {})
                        engram_layers = model_config.get(
                            "engram_layer_ids", text_config.get("engram_layer_ids", [])
                        )
                        if not engram_layers:
                            while "--engram-config" in command:
                                position = command.index("--engram-config")
                                del command[position:position + 2]
                except (OSError, ValueError, TypeError, AttributeError):
                    pass
                return command

            def server_environment(self, visible_devices: str) -> dict[str, str]:
                """Reserve a separate socket range for the server."""
                environment = original_environment(self, visible_devices)
                environment["HCCL_HOST_SOCKET_PORT_RANGE"] = os.environ.get(
                    "HX_SERVER_HOST_SOCKET_PORT_RANGE", "62000-63999"
                )
                return environment

            # Keep the vLLM server output in its own file: it otherwise lands in
            # the multi-GB node0.log together with 128 trainer ranks.

            def launch_client(self, visible_devices: str, host: str, port: int) -> Any:
                """Capture server output separately when a run directory is available."""
                run_dir = os.environ.get("HYPER_RL_FAILURE_DIR")
                if not run_dir:
                    return original_launch_client(self, visible_devices, host, port)
                log_path = Path(run_dir) / "vllm_server.log"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    connection = vllm_module.socket.create_connection((host, port), timeout=0.2)
                except OSError:
                    pass
                else:
                    connection.close()
                    raise RuntimeError(
                        f"Configured vLLM endpoint is already in use before launch: {host}:{port}"
                    )
                with open(log_path, "ab", buffering=0) as server_log:
                    process = vllm_module.subprocess.Popen(  # pylint: disable=R1732
                        self._server_command(host, port),
                        env=self._server_environment(visible_devices),
                        shell=False,
                        start_new_session=True,
                        stdout=server_log,
                        stderr=vllm_module.subprocess.STDOUT,
                    )
                client = client_class(
                    process,
                    f"http://{host}:{port}",
                    self._model.name,
                    request_timeout=float(self._config.get("request_timeout", 600)),
                    router_capture_spec=self._router_capture_spec,
                )
                try:
                    client.wait_ready(float(self._config.get("startup_timeout", 300)))
                    self._verify_worker_numerical_policies(client)
                except Exception:
                    client.close()
                    raise
                return client

        original_environment = _replace_hook(
            engine_class, "_server_environment", ServerHooks.server_environment
        )
        original_command = _replace_hook(engine_class, "_server_command", ServerHooks.server_command)
        original_launch_client = _replace_hook(engine_class, "_launch_client", ServerHooks.launch_client)
    except (ImportError, AttributeError):
        pass


def _install_model_defaults():
    """Forward model initialization and freezing options to HyperParallel."""
    # Host Engram requires an explicit model_init_dtype in the build context,
    # but hyper_rl's model target never passes one. Default it to float32, which
    # the external Host state requires together with fp32 main parameters.
    # HX_FREEZE_PATTERNS (JSON list of FQN globs) additionally forwards a
    # freeze_config to the builder so hyper_parallel freezes matching subtrees
    # before planning/FSDP (used by the full-weight frozen-expert smoke).
    try:
        auto_model = import_module("hyper_parallel.models").HyperAutoModelForCausalLM

        freeze_patterns = json.loads(os.environ.get("HX_FREEZE_PATTERNS", "[]"))

        def _make_default_init(original_init):
            def _patched(cls, *args, **kwargs):
                kwargs.setdefault("model_init_dtype", os.environ.get("HX_MODEL_INIT_DTYPE", "float32"))
                if freeze_patterns:
                    kwargs.setdefault("freeze_config", list(freeze_patterns))
                return original_init(cls, *args, **kwargs)
            return _patched

        for name in ("from_pretrained", "from_config"):
            for owner in auto_model.__mro__:
                if name in owner.__dict__:
                    original = owner.__dict__[name].__func__
                    setattr(owner, name, classmethod(_make_default_init(original)))
                    break
    except (ImportError, AttributeError, ValueError):
        pass


def _install_host_optimizer():
    """Route host-backed parameters through the external optimizer."""
    # --- Host Engram (engram_storage_backend=host) integration -------------
    # hyper_rl builds a dense AdamW over every model parameter and never calls
    # the external Host state hooks. Mirror hyper_parallel's own trainer:
    #   * optimizer = external.build_optimizer(excluded host params + SparseAdam)
    #   * step = prepare dense grads -> joint sparse/dense clip -> step
    #   * residency check tolerates CPU-resident Host table parameters.
    # Only activates when the model actually carries external Host state.
    try:
        get_external_state = import_module("hyper_parallel.models.external_state").get_model_external_state
        optim = import_module("hyper_parallel.components.optim.mixed_precision_optimizer")
        float16_optimizer = optim.Float16OptimizerWithFloat16Params
        mixed_optimizer = optim.MixedPrecisionOptimizer
        skip_dispatch = import_module("hyper_parallel").SkipDTensorDispatch
        opt_module = import_module("hyper_rl.workers.engine.optimizer")
        res_module = import_module("hyper_rl.workers.engine.residency")

        host_mode = {"active": False}

        def _external_of(obj):
            """Resolve external Host state; hyper_rl passes workers, not models, to optimizer_step."""
            candidates = [obj]
            for attr in ("actor_model", "critic_model", "model"):
                candidate = getattr(obj, attr, None)
                if candidate is not None and candidate is not obj:
                    candidates.append(candidate)
            for candidate in candidates:
                state = get_external_state(candidate)
                if state is not None:
                    return state
            for candidate in candidates:
                try:
                    for module in candidate.modules():
                        state = getattr(module, "_hp_external_state", None)
                        if state is not None:
                            return state
                except (AttributeError, TypeError, RuntimeError):
                    pass
            return None

        original_build = opt_module.build_role_optimizer

        def _build_role_optimizer(runtime_config, model):
            external = _external_of(model)
            if external is None:
                return original_build(runtime_config, model)
            host_mode["active"] = True

            def wrap_dense(dense_raw):
                if getattr(runtime_config.optimizer, "fp32_main_params", False):
                    return float16_optimizer(dense_raw, model)
                return dense_raw

            optimizer = external.build_optimizer(runtime_config.optimizer, wrap_dense=wrap_dense)
            lr_scheduler = None
            if runtime_config.lr_scheduler is not None:
                lr_scheduler = runtime_config.lr_scheduler.build(
                    optimizer=optimizer,
                    train_iters=runtime_config.training.train_iters,
                ).get_lr_scheduler()
            return optimizer, lr_scheduler

        opt_module.build_role_optimizer = _build_role_optimizer
        build_module.build_role_optimizer = _build_role_optimizer

        original_step = opt_module.optimizer_step

        def _optimizer_step(model, optimizer, max_grad_norm):
            external = _external_of(model)
            if external is not None:
                host_mode["active"] = True
            if external is None:
                return original_step(model, optimizer, max_grad_norm)
            dense = getattr(optimizer, "dense", optimizer)
            if isinstance(dense, mixed_optimizer):
                dense.prepare_grads()
            # Joint sparse+dense norm and clipping; dense grads are already
            # token-normalized by hyper_rl's token-mean loss, so divisor=1.
            try:
                preparation = external.prepare_optimizer_step(
                    max_norm=max_grad_norm, gradient_divisor=1.0,
                )
            except RuntimeError as error:
                if "Non-finite" not in str(error):
                    raise
                # A numerically poisoned batch must not kill a long run. The
                # guard is collective-consistent (stage_check/all_reduce), so
                # every rank skips this optimizer step, drops all pending
                # gradients and returns to ACCUMULATING for the next batch.
                logging.getLogger("multinode_patch").warning(
                    "optimizer step skipped (non-finite gradients): %s", error,
                )
                try:
                    optimizer.zero_grad(set_to_none=True)
                except (AttributeError, TypeError, RuntimeError):
                    try:
                        dense.zero_grad(set_to_none=True)
                    except (AttributeError, TypeError, RuntimeError):
                        pass
                return 0.0
            with skip_dispatch():
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            norm = preparation.global_norm
            return float(norm.item()) if hasattr(norm, "item") else float(norm)

        opt_module.optimizer_step = _optimizer_step
        try:
            actor_module = import_module("hyper_rl.workers.actor")
            critic_module = import_module("hyper_rl.workers.critic")
            actor_module.optimizer_step = _optimizer_step
            critic_module.optimizer_step = _optimizer_step
        except (ImportError, AttributeError):
            pass

        original_validate = res_module.TrainingResidency.validate_optimizer_device_residency

        def _validate_optimizer_device_residency(optimizer, device):
            try:
                return original_validate(optimizer, device)
            except RuntimeError as exc:
                if host_mode["active"] and "on cpu" in str(exc):
                    return None
                raise

        res_module.TrainingResidency.validate_optimizer_device_residency = staticmethod(
            _validate_optimizer_device_residency)
    except (ImportError, AttributeError):
        pass


def _install_publication():
    """Install the publication hooks for asynchronous and synchronous trainers."""
    # Optional: skip the post-update weight publication on the final step.
    # For max_steps=1 runs nothing consumes the new weights, and on node0 the
    # publication gather (18GB fused expert params) cannot fit next to the
    # awake vLLM weights. Enabled only via HX_SKIP_FINAL_PUBLISH=1.
    if os.environ.get("HX_SKIP_FINAL_PUBLISH") == "1":
        try:

            colocate = import_module("hyper_rl.trainer.colocate_async")

            log = logging.getLogger("multinode_patch")

            def _publish_policy_and_resume(self):
                if self.state.global_step >= self.state.max_steps:
                    log.warning(
                        "HX_SKIP_FINAL_PUBLISH: skipping final-step weight publication "
                        "(step=%s max_steps=%s)", self.state.global_step, self.state.max_steps)
                    return None
                return original_publish_and_resume(self)

            original_publish_and_resume = _replace_hook(
                colocate.ColocateAsyncTrainer, "_publish_policy_and_resume", _publish_policy_and_resume
            )
        except (ImportError, AttributeError):
            pass

    # SyncTrainer path (what this project's GRPO runs actually use): log NPU
    # memory right before the publication push, and optionally skip it on the
    # final step (HX_SKIP_FINAL_PUBLISH=1; with max_steps reached nothing
    # consumes the new weights).
    def _dump_npu_memory_snapshot(npu) -> None:
        """Log the largest active allocations so publication ballast is visible."""

        logger = logging.getLogger("multinode_patch")
        try:
            segs = npu.memory_snapshot()
        except (AttributeError, RuntimeError, OSError) as exc:
            logger.warning("memory_snapshot unavailable: %s", exc)
            return
        shapes = collections.Counter()
        for seg in segs:
            for blk in seg.get("blocks", []):
                if "active" not in str(blk.get("state", "")):
                    continue
                size = int(blk.get("requested_size") or blk.get("size") or 0)
                if size <= 0:
                    continue
                shapes[round(size / 2**20, 1)] += size  # MiB-rounded bucket
        if not shapes:
            logger.warning("memory_snapshot: no active blocks reported")
            return
        rows = sorted(shapes.items(), key=lambda kv: kv[1], reverse=True)[:15]
        summary = ", ".join(f"~{mib:.0f}MiB(x{int(total/2**20/mib) if mib else 0})"
                            for mib, total in rows)
        logger.warning("memory_snapshot active top blocks: %s", summary)

    try:

        sync_module = import_module("hyper_rl.trainer.sync")

        log = logging.getLogger("multinode_patch")
        skip_final_sync = os.environ.get("HX_SKIP_FINAL_PUBLISH") == "1"

        def _train_step(self, *args, **kwargs):
            publication = self.publication
            original_publish = publication.publish
            max_steps = getattr(getattr(self, "state", None), "max_steps", None)

            def publish(next_step):
                try:
                    npu = torch.npu  # pylint: disable=no-member
                    log.warning(
                        "pre-publication NPU memory: allocated=%.2fGiB reserved=%.2fGiB "
                        "step=%s max_steps=%s",
                        npu.memory_allocated() / 2**30, npu.memory_reserved() / 2**30,
                        next_step, max_steps,
                    )
                    if os.environ.get("HX_MEM_SNAPSHOT") == "1":
                        _dump_npu_memory_snapshot(npu)
                except (AttributeError, RuntimeError, OSError, TypeError, ValueError):
                    pass
                if skip_final_sync and max_steps is not None and next_step >= max_steps:
                    log.warning(
                        "HX_SKIP_FINAL_PUBLISH: skipping final-step weight publication (step=%s)",
                        next_step)
                    return None
                return original_publish(next_step)

            publication.publish = publish
            try:
                return original_train_step(self, *args, **kwargs)
            finally:
                publication.publish = original_publish

        original_train_step = _replace_hook(sync_module.SyncTrainer, "_train_step", _train_step)
    except (ImportError, AttributeError):
        pass


def _install_startup_barrier():
    """Wait for all ranks before distributed runtime initialization."""
    # The barrier must run right before initialize_distributed, after every
    # rank finished its (variable-latency) imports and device setup.
    try:

        def _setup_runtime(builder):
            _startup_barrier("hyperrl_setup_barrier")
            return original_setup_runtime(builder)

        original_setup_runtime = _replace_hook(_TrainerBuilder, "_setup_runtime", _setup_runtime)
    except (AttributeError, KeyError):
        pass
