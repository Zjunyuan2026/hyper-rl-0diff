# Standalone HyperRL setup

The original HyperRL extraction is recorded in [UPSTREAM.json](../UPSTREAM.json).
The runtime uses HyperParallel `5d16466e` from a local build of the upstream commit.
Dense Qwen3, Qwen3-MoE and DS4.1 use the same HP interfaces.
Hyper core remains an external Python package dependency. Its pinned wheel is included in
`.artifacts/`, so both Git checkouts and downloaded repository archives contain the Hyper
package required by the example launchers. Provenance is recorded in `UPSTREAM.json`;
[the wheel manifest](../.artifacts/manifest.json) records its version, platform and SHA256.

Use the prepared consistency image with Python 3.12 on Linux aarch64.
The bundled Hyper wheel contains a native extension and requires this Python version and architecture.
From the repository root:

```bash
python -m pip install --no-index --find-links .artifacts -r requirements.txt
python scripts/train_rl.py --help
python scripts/train_rl.py CONFIG.yaml
```

Select a YAML recipe from `examples/` and provide its model, data and hardware resources.
The prepared runtime supplies Torch/NPU/vLLM and other dependencies. Check it with `python -m pip check`.
HyperRL runs directly from source without a root editable installation.

For vLLM training, existing launchers call `bash docker/install_runtime.sh`.
This installs the pinned Hyper wheel and installs a temporary copy of the RL plugin package,
so vLLM subprocesses can discover `vllm.general_plugins`. Package metadata is built in temporary storage.
Keep the checkout on `PYTHONPATH` in container launchers to select its RL implementation.

The checkout ships the pinned HP wheel, OmegaConf and its ANTLR runtime in `.artifacts/`.
The [manifest](../.artifacts/manifest.json) records the hashes. Other local
artifacts, `.validation/`, checkpoints and test results remain ignored. Users do not need
to rebuild Hyper or obtain this wheel separately. Models, datasets and the third-party
runtime dependencies documented by each example must still be prepared.

To update Hyper later, obtain a matching wheel and update `.artifacts/manifest.json`,
`.gitignore`, `requirements.txt`, `pyproject.toml` and `uv.lock` together. Rerun import,
entrypoint and CPU checks before device acceptance.
These standard package requirements can later be managed with uv without changing RL imports.
