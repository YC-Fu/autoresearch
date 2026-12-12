# AutoResearch

AutoResearch 运行可复现的自动化研究实验。引擎通过并发代理（`--agents`）向大模型请求候选程序，通过并发评估器（`--evaluators`）在隔离子进程中执行交叉验证，并内置研究规划与瓶颈会诊层（Planning / Advisor），将完整轨迹、规划记录与成本写入 SQLite。任务档案与模型档案完全解耦，所有核心运行参数均由命令行显式指定，缺项直接报错退出。

| 任务 | 目标 | 验证指标 |
| --- | --- | --- |
| `pkdd15_taxi` | [ECML/PKDD 15: Taxi Trip Time Prediction (II)](tasks/pkdd15_taxi/program.md) | RMSLE，越低越好 |
| `prudential_life` | [Prudential Life Insurance Assessment](tasks/prudential_life/program.md) | QWK，越高越好 |

## 配置结构

- `configs/tasks/<task>.yaml`：每个赛题 1 个独立文件，仅包含 5 个任务固有字段（`prepared_dir`、`sample_dir`、`timeout_s`、`stage1_margin`、`sampling_temperature`）。
- `configs/models/<model>.yaml`：每个模型 1 个独立文件，仅保存 `provider`、端点环境变量名、`model_id`、`reasoning_effort`、超时和 `max_tokens`（如 `qwen4_35b_a3b.yaml`、`deepseek_v4_flash.yaml`、`claude_opus_5_5.yaml`）。

换任务、换模型、改并发/轮数或跑消融，均直接通过命令行正交组合；完整配置会自动冻结进 `runs/<exp_id>/manifest.json`。

## 命令行参数

### 必填运行参数

| 参数 | 说明 |
| --- | --- |
| `--task` | 任务名（加载 `configs/tasks/<task>.yaml`） |
| `--exp-id` | 实验目录名（输出至 `runs/<exp-id>`） |
| `--flash-model` | 基础执行模型名（`configs/models/` 下文件名或 YAML 路径） |
| `--islands` | 并行演化岛屿数 |
| `--agents` | 并发提议的 LLM Agent 数量 |
| `--evaluators` | 并发执行交叉验证的评估进程数量 |
| `--max-evaluations` | 实验总评估预算轮数 |

### 模型角色与可选参数

- `--pro-model`（可选）：强模型档案。开启规划时默认由它承担开局规划与瓶颈会诊；未提供 `--pro-model` 时，规划与编码均由 Flash 承担。
- `--pro-coding`（默认关闭）：将冷启动、弱岛重置与每累计停滞满 4 轮时的代码修改升级给 Pro 执行（需提供 `--pro-model`，且 Pro 编码总次数封顶在 `max(islands, 20% * max_evaluations)`）。
- 可选覆盖：`--reset-every`（默认 `25`，`0` 关闭弱岛重置）、`--timeout-s`（覆盖任务评估超时）、`--pro-effort` / `--flash-effort`（覆盖模型推理强度）、`--extend`（在配置冻结不变的前提下扩大 `max_evaluations` 或调整 `--agents`/`--evaluators`）。
- 核心消融：
  - `--no-memory`：移除历史记忆、跨岛可见性与档案假设；
  - `--no-feedback`：移除验证诊断与档案分数；
  - `--no-planning`：关闭开局规划、瓶颈会诊重规划、停滞引导与跨岛互补交叉（若同时传入 `--pro-model` 且未开 `--pro-coding`，启动时直接报错）。

## 快速运行

在 Linux 仓库根目录执行。需要 Python 3.11 或以上、`uv` 及 `pi` CLI。复制 `.env.example` 为 `.env` 并填写 `FLASH_LLM_BASE_URL`、`FLASH_LLM_API_KEY`、`PRO_LLM_BASE_URL` 和 `PRO_LLM_API_KEY`（系统环境变量优先）。

```bash
uv sync

# 主力组合：Pro 担任全局 Planner/Advisor，Flash 承担全部代码实现
uv run python -m autoresearch.main \
  --task prudential_life \
  --exp-id prudential-pro-plan-50 \
  --pro-model deepseek_v4_flash \
  --flash-model qwen4_35b_a3b \
  --islands 4 --agents 4 --evaluators 2 --max-evaluations 50

# 双模型编码对照：Pro 同时负责规划与关键节点编码（冷启动/重置/停滞，20% 封顶）
uv run python -m autoresearch.main \
  --task prudential_life \
  --exp-id prudential-pro-coding-50 \
  --pro-model deepseek_v4_flash \
  --flash-model qwen4_35b_a3b \
  --pro-coding \
  --islands 4 --agents 4 --evaluators 2 --max-evaluations 50

# 纯 Flash 无规划消融（无需 --pro-model）
uv run python -m autoresearch.main \
  --task prudential_life \
  --exp-id prudential-no-planning-50 \
  --flash-model qwen4_35b_a3b \
  --islands 4 --agents 4 --evaluators 2 --max-evaluations 50 \
  --no-planning

# 导出最终提交与分析图表
uv run python scripts/final_test.py runs/prudential-pro-plan-50 --ensemble
uv run python scripts/analyze.py runs/prudential-pro-plan-50 runs/prudential-no-planning-50
uv run pytest -n auto
```

`runs/<exp_id>/manifest.json` 冻结配置、任务文件和输入数据的 SHA-256。`state.db` 保存队列、规划记录（`plans`）、分数、保留决策、token 与成本。`campaign.log` 与标准错误同步输出实时进度。`plans/` 保存每次规划与会诊的提示词、响应与轨迹，`proposals/` 保存候选代码、diff 与代理轨迹，`evaluations/` 保存验证诊断和折外预测。

## 核心机制与稳定性

- **研究规划与瓶颈会诊（Planning / Advisor）**：
  - **开局规划（1 次）**：基线评估完成后，读取 `program.md`、基线代码与基线切片诊断，为各岛分配互异建模主干范式与起始假设；规划成功后多岛可直接并行冷启动。
  - **低频瓶颈重规划**：当出现弱岛重置、单岛连续停滞达 4 轮或全局连续 $2 \times \text{islands}$ 轮未创新高，且满足全局冷却 `max(8, max_evaluations // 5)` 与尾部 4 轮保护时，汇总全岛指标、`overfit_gap`、`fold_std`、代码行数与近期成败记录，输出经验提炼与下一步具体处方（50 轮全程约 3～4 次单轮无工具推理）。
- **内置内存与故障隔离**：
  - 候选评估在独立进程组中以单线程环境运行，并自动将自身 `oom_score_adj` 设为 `1000`；若候选脚本触发 OOM，内核优先终止该候选子进程，引擎记为 `evaluation_failed` 后继续运行。
  - 验证集所有折的训练文件落盘缓存后，主进程自动释放原始完整训练语料并回收内存。
  - Agent 与 Planner 均通过 `PiAgentAdapter` 统一调用，自动识别非零退出码及流式连接中断（如 `upstream stream closed`）并执行带退避重试（默认最多重试 4 次）。

在 WSL 下如果仓库位于 `/mnt/*` 挂载盘，可将 `UV_PROJECT_ENVIRONMENT` 指向 Linux 原生文件系统路径（例如 `export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/autoresearch"` 后重新 `uv sync`），能显著降低子进程 Python 导入开销。

## 接入新任务

1. 创建 `tasks/<new_task>/`。在 `program.md` 写明目标、数据模式、物理边界、可用库及候选接口，在 `baseline/solution.py` 提供基线，并可按需提供只读自检脚本 `check_solution.py`。
2. 在 `__init__.py` 导出 `metric_name`、`direction`（`minimize` 或 `maximize`）和任务钩子函数（参考 [pkdd15_taxi](tasks/pkdd15_taxi/__init__.py)）：`load_validation`、`evaluate`、`compute_residuals`、`smoke_test`、`final_test`，以及可选的 `mock_proposal`、`final_test_ensemble`。
3. 新增 `configs/tasks/<new_task>.yaml` 声明 5 个任务固有字段，即可用 `--task <new_task>` 启动完整流程。
