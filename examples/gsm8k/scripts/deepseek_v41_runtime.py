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
"""Build a disposable runtime for V4.1 without editing the image or checkpoints."""
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import sys

import yaml

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from examples.gsm8k.scripts import deepseek_v41_compat
from hyper_rl.config.deepseek_v41 import checkpoint_text, validate_deepseek_v41_parallel
from hyper_rl.config.loader import load_config
from hyper_rl.config.parallel import trainer_world_size


def _view(source: Path, target: Path, *files: str) -> list[Path]:
    """Copy editable files first, then link unchanged siblings and subtrees."""
    if target.is_relative_to(source):
        raise ValueError(f"Choose a log directory outside {source}")
    target.mkdir()
    for name in files:
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target / name)
    for directory, _, _ in list(os.walk(target)):
        parent = Path(directory)
        for item in (source / parent.relative_to(target)).iterdir():
            link = parent / item.name
            if item.name != "__pycache__" and not link.exists():
                link.symlink_to(item, target_is_directory=item.is_dir())
    return [target / name for name in files]


def _prepare_models(root: Path, hf: Path, rollout: Path, *, crop: bool) -> None:
    """Use Hyper-Parallel's released or already-scaled Engram layout."""
    spec = checkpoint_text(rollout)
    assets = Path(os.environ.get("ENGRAM_ASSETS") or hf / "engram_assets.json").resolve()
    if not assets.is_file() and not os.environ.get("ENGRAM_ASSETS"):
        prepare_assets = importlib.import_module(
            "hyper_parallel.models.deepseek_v41.engram_assets"
        ).prepare_deepseek_v41_assets

        assets = root / "engram_assets.json"
        options = {"released": True}
        if crop:
            options = {
                "parameter_divisor": 1, "bucket_base": spec["v41_engram_bucket_base"],
                "table_pad_multiple": spec["v41_engram_table_pad_multiple"],
            }
        prepare_assets(rollout, assets, **options)
    metadata = json.loads(assets.read_text(encoding="utf-8"))
    for role, path in (("hf", hf), ("rollout", rollout)):
        config_path, = _view(path, root / role, "config.json")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        text = config.get("text_config", config)
        for key in ("layer_ids", "num_embeddings", "num_heads", "head_dim"):
            field = "engram_n_heads" if key == "num_heads" else "engram_" + key
            expected = text.get("v41_" + field, text.get(field))
            if expected is not None and metadata.get(key) != expected:
                raise ValueError(f"Engram {field} does not match {path}")
        text["v41_engram_assets_path"] = str(assets)
        config_path.write_text(json.dumps(config))


def _plugin_metadata(dest: Path, repo: Path) -> None:
    """Expose the checkout's declared vLLM entry point through this process's PYTHONPATH."""
    project = tomllib.loads((repo / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    hook = project["entry-points"]["vllm.general_plugins"]["hyper_rl"]
    existing = importlib.metadata.entry_points().select(group="vllm.general_plugins", name="hyper_rl")
    if existing:
        if len(existing) != 1 or next(iter(existing)).value != hook:
            raise RuntimeError("Conflicting installed hyper_rl vLLM plugin")
        return
    version = project["version"]
    metadata = dest / f"hyper_rl-{version}.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(f"Metadata-Version: 2.1\nName: hyper_rl\nVersion: {version}\n")
    (metadata / "entry_points.txt").write_text(f"[vllm.general_plugins]\nhyper_rl = {hook}\n")


def _configure_training(cfg: dict, hf: Path, text: dict) -> None:
    """Derive the expert mesh and vocabulary plan from the training checkpoint."""
    train = cfg["train"]
    train["response_mini_batch_size"] = train["prompt_batch_size"] * cfg["rollout"]["num_return_sequences"]
    mesh = train["accelerator"]
    world = trainer_world_size(train)
    experts = text["n_routed_experts"]
    default_ep = math.gcd(world, experts) if mesh["tp_size"] > 1 else 1
    ep = int(os.environ.get("EP") or default_ep)
    mesh["ep_size"] = ep
    train["fsdp_config"]["edp_shard_size"] = int(os.environ.get("EDP_SHARD") or (world // ep if ep > 1 else 1))
    validate_deepseek_v41_parallel(cfg, str(hf), environment=os.environ)
    # Let Hyper-Parallel shard aligned vocabularies and gather logits (loss_parallel=false).
    if mesh["tp_size"] > 1 and text["vocab_size"] % mesh["tp_size"] == 0:
        plan = train["plan_overrides"]
        plan[:] = [rule for rule in plan if rule["match"] not in ("model.embed_tokens", "lm_head")]


def prepare(work: Path, cfg: dict) -> None:
    """Resolve the launch configuration once for preflight and all ranks."""
    model, vllm = cfg["model"], cfg["rollout"]["vllm"]
    hf = Path(os.environ.get("HF_MODEL") or model["weights_path"]).resolve()
    rollout = Path(os.environ.get("VLLM_MODEL") or vllm["model_path"]).resolve()
    vllm["model_path"] = str(rollout)
    cfg["data"]["train_path"] = os.environ.get("TRAIN_DATA") or cfg["data"]["train_path"]
    for path in (hf, rollout):
        if not (path / "tokenizer.json").is_file() or not any(path.glob("*.safetensors")):
            raise ValueError(f"Expected tokenizer and safetensors in {path}")
    if not Path(cfg["data"]["train_path"]).is_file():
        raise FileNotFoundError(cfg["data"]["train_path"])
    text = checkpoint_text(hf)
    _configure_training(cfg, hf, text)
    mesh = cfg["train"]["accelerator"]
    mode = text.get("v41_model_mode", "full")
    if mode not in ("validation_crop", "full"):
        raise ValueError(f"Unknown v41_model_mode={mode}")
    crop = mode == "validation_crop"
    runtime = os.environ.get("DEEPSEEK_V41_RUNTIME") or ("compat" if crop else "native")
    if runtime not in ("native", "compat"):
        raise ValueError("DEEPSEEK_V41_RUNTIME must be native or compat")
    print(f"[DeepSeek V4.1] model={mode} layers={text['num_hidden_layers']} experts={text['n_routed_experts']} "
          f"ep={mesh['ep_size']} edp_shard_size={cfg['train']['fsdp_config']['edp_shard_size']} runtime={runtime}")
    _plugin_metadata(work, Path(__file__).resolve().parents[3])
    if runtime == "compat":
        deepseek_v41_compat.stage_compat(work, _view)
    _prepare_models(work, hf, rollout, crop=crop)
    model.update(weights_path=str(work / "hf"), tokenizer_path=str(work / "hf"))
    vllm["model_path"] = str(work / "rollout")
    (work / "launch.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]).resolve(), load_config(sys.argv[2], sys.argv[3:]))
    print("[DeepSeek V4.1] model and runtime preflight passed")
