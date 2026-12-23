# 门禁与 CI 集成说明

## 1. 环境架构与依赖管理

门禁沿用 `hyper-parallel` 的统一接入方式：**根目录单一 `pyproject.toml` + `uv.lock` 管理环境，门禁平台按阶段 `uv sync --locked` 后直接调用 `pytest`（ST 通过 `@arg_mark` marker 筛选），不再维护额外的包装启动脚本。**

执行节点负责在作业启动前加载昇腾驱动、CANN、算子包和 NNAL/ATB。已验证基线为 CANN `9.2.1` / `9.3.0.beta.2`；平台升级 CANN 后需重新验证依赖与设备运行时兼容性。

所有 Python 依赖统一由仓库根目录 [pyproject.toml](../pyproject.toml) 与 [uv.lock](../uv.lock) 管理（默认使用华为云 PyPI 镜像，辅以 PyTorch CPU 源与华为云 Ascend 源），通过 `--group` 区分不同阶段的环境：

| 环境用途 | 建议虚拟环境 | `uv sync` 参数 | 说明 |
| --- | --- | --- | --- |
| 轻量测试（全量 UT，节点加载 CANN） | `.venv-cpu` | `--frozen --group test` | 使用仓库自带的 HyperParallel wheel。CPU 门禁无需另外准备三个 NPU 专用制品 |
| 8 卡 NPU 测试（全部 ST L0/L1） | `.venv-npu` | `--locked --group gate-npu` | 需在 `.artifacts/` 额外放入 3 个托管 wheel，`--locked` 同时校验其完整性 |
| 门禁调度工具（按需叠加） | 按需 | `--group smoke-test` | 包含 `dev` 组与门禁调度依赖，与 `gate-npu` 零冲突共存 |

三个需要提前放入待测 checkout 根目录 `.artifacts/` 的托管 wheel（后续迁入制品库后替换为固定 URL）：

- `vllm-0.30.0+empty-cp312-cp312-linux_aarch64.whl`
- `arctic_inference-0.1.1-cp312-cp312-linux_aarch64.whl`
- `flash_attn_npu-0.5.0+hpbi1-cp312-cp312-linux_aarch64.whl`

## 2. 首次部署

以服务账号在待测 checkout 根目录执行（Linux ARM64）：

```bash
set -e
uname -m
npu-smi info
python3 -m pip install --user uv==0.13.13
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.12

# 预同步全量 UT 环境（节点加载 CANN，无需 .artifacts/ 下的 3 个 wheel；门禁侧勿先执行 uv lock）
UV_PROJECT_ENVIRONMENT=.venv-cpu uv sync --frozen --python 3.12 --group test

# 预同步 8 卡全量环境（需先在 .artifacts/ 备齐 3 个托管 wheel）
UV_PROJECT_ENVIRONMENT=.venv-npu uv sync --locked --python 3.12 --group gate-npu
```

> **老旧系统可选步骤（`GLIBCXX_3.4.29`）**：`flash_attn_npu` 依赖 `GLIBCXX_3.4.29`。如果执行机系统 `/usr/lib64/libstdc++.so.6` 版本偏旧，可执行一次 `bash .jenkins/install-cxx.sh` 安装用户态 C++ 运行库，并在作业前将 `$HOME/.local/share/hyper-rl-gate-cxx/lib` 前置到 `LD_LIBRARY_PATH`。若节点系统库已包含 `GLIBCXX_3.4.29`，可忽略此步。

## 3. 门禁触发与测试命令

ST 通用运行默认值（`HYPER_PARALLEL_PLATFORM=torch`、`OMP_NUM_THREADS=2`、`RL_ST_BACKEND=host`、`RL_ST_TIMEOUT=3600`、`RL_ST_HCCL_BASE_PORT=62000` 及环回 `no_proxy`）均已内置在 [tests/st/conftest.py](../tests/st/conftest.py) 中，调用方只需按阶段执行 `uv sync` + `pytest`。

### UT 阶段（0 张 NPU，节点加载 CANN，无需额外环境变量）

```bash
mkdir -p reports
export UV_PROJECT_ENVIRONMENT=.venv-cpu
uv sync --frozen --python 3.12 --group test
uv run --no-sync python -m pytest tests/ut -q --junitxml=reports/ut.xml
```

### 8 卡 Ascend NPU 阶段（仅需指定模型、数据与设备）

平台需提供完整的 48 层 128 专家 `Qwen3-30B-A3B` 权重目录（含全部 safetensors 分片与 `model.safetensors.index.json`）及 GSM8K parquet 数据（`train.parquet`、`test.parquet`，含 `prompt` 与 `extra_info` 列）。

```bash
mkdir -p reports
export UV_PROJECT_ENVIRONMENT=.venv-npu
uv sync --locked --python 3.12 --group gate-npu

export RL_ST_MODEL=/models/Qwen3-30B-A3B
export RL_ST_DATA=/data/gsm8k
export RL_ST_DEVICES=0,1,2,3,4,5,6,7

# Ascend ST Level 0（异步 Gloo GRPO + 8 卡原生 GRPO）
uv run --no-sync python -m pytest tests/st -m "platform_ascend910b and level0" -q --junitxml=reports/st-grpo.xml

# Ascend ST Level 1（统一执行训推一致性，版本构建与新节点验收必跑）
uv run --no-sync python -m pytest tests/st -m "platform_ascend910b and level1" -q --junitxml=reports/st-consistency.xml
```

可选覆写变量（一般使用默认值即可）：

- `RL_ST_HCCL_BASE_PORT`：训练端 HCCL 起始端口（默认 `62000`，占用 `62000–62099`；推理端占用 `62600–62799`）
- `RL_ST_RESULT_ROOT`：结果与日志落盘目录（默认 `$PWD/output`）
- `RL_ST_TIMEOUT`：单阶段超时时间秒数（默认 `3600`）

## 4. 选测策略与验收口径

| 阶段 | pytest 选择表达式 | 触发范围 | 验收标准 |
| --- | --- | --- | --- |
| UT | `tests/ut` | 所有 PR | 全量单测通过，零失败、零错误 |
| Ascend ST Level 0 | `tests/st -m "platform_ascend910b and level0"` | 常规 PR / 新节点验收 / 依赖与训练发布改动 | 包含 2 条用例：① 2 rank Gloo 异步 GRPO（验证参数更新、权重发布顺序与断点恢复）；② 8 卡共置完整 `Qwen3-30B-A3B` 原生 GRPO（训练 FSDP4/TP2/EP4，推理 DP4/TP2，eager + 同步调度 + 一级休眠）跑两步，要求有效 token > 0、指标有限、优化器执行、策略版本递增、full-gather 发布成功 |
| Ascend ST Level 1 | `tests/st -m "platform_ascend910b and level1"` | 版本构建 / 新节点首次验收 / 模型与算子或训推一致性改动 | 8 卡共置统一执行（推理 EP8 + 二级休眠）跑两步；每次更新前要求有效 token > 0、指标有限、rollout 与 actor replay 的采样 token logprob 最大绝对差值为 0 |

### Jenkins 归档与判定要求

- 并发作业须使用独立工作区与独占的 8 张 NPU。
- 记录平台加载的 CANN 版本、NPU 进程实际加载的 `libascendcl.so` 路径、受测 Git SHA、制品版本、设备/驱动/模型/数据信息，并归档 `reports/*.xml`、生成的配方 YAML 及 `RL_ST_RESULT_ROOT` 下的全部结果。
- 作业必须透传 `pytest` 退出码：UT 成功且被选中的每个 ST 报告均须**恰好包含 1 个通过用例，零失败、零错误、零跳过**；缺报告或用例被跳过均视为未通过。

## 5. 日常维护与发布前检查

- **变更依赖时**：修改根目录 [pyproject.toml](../pyproject.toml)，运行 `uv lock --python 3.12`，分别验证 `.venv-cpu` 与 `.venv-npu` 同步与测试通过后，将 `pyproject.toml` 与 `uv.lock` 一并提交。
- **发布前检查**：依次执行 `python .agent/scripts/check_agents_catalog.py`、pre-commit 检查（pylint / lizard / markdownlint）以及 `bash build.sh`。
