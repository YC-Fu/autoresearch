# AutoResearch

AutoResearch 运行可复现的模型搜索实验。引擎通过并发代理（`--agents`）向大模型请求候选程序，通过并发评估器（`--evaluators`）在隔离子进程中验证候选，并将结果与完整轨迹写入 SQLite。任务档案与模型档案完全解耦，所有实验运行参数均由命令行显式指定，缺项直接报错退出，不保留隐式默认值。

| 任务 | 目标 | 验证指标 |
| --- | --- | --- |
| `pkdd15_taxi` | [ECML/PKDD 15: Taxi Trip Time Prediction (II)](tasks/pkdd15_taxi/program.md) | RMSLE，越低越好 |
| `prudential_life` | [Prudential Life Insurance Assessment](tasks/prudential_life/program.md) | QWK，越高越好 |

## 配置结构

- `configs/tasks/<task>.yaml`：每个赛题 1 个独立文件，仅包含 5 个任务固有字段（`prepared_dir`、`sample_dir`、`timeout_s`、`stage1_margin`、`sampling_temperature`）。
- `configs/models/<model>.yaml`：每个模型 1 个独立文件，仅保存 `provider`、端点环境变量名、`model_id`、`reasoning_effort`、超时和 `max_tokens`（如 `qwen4_35b_a3b.yaml`、`deepseek_v4_flash.yaml`、`claude_opus_5_5.yaml`）。

换任务、换模型、改并发/轮数或跑消融，均直接通过命令行组合；完整配置会自动冻结进 `runs/<exp_id>/manifest.json`。

## 命令行参数

### 必填运行参数

| 参数 | 说明 |
| --- | --- |
| `--task` | 任务名（加载 `configs/tasks/<task>.yaml`） |
| `--exp-id` | 实验目录名（输出至 `runs/<exp-id>`） |
| `--flash-model` | Flash 模型名（`configs/models/` 下文件名或 YAML 路径） |
| `--pro-model` | Pro 模型名（仅 `--routing-mode flash_only` 时可省略） |
| `--routing-mode` | 路由策略：`standard`、`flash_first` 或 `flash_only` |
| `--islands` | 并行演化岛屿数 |
| `--agents` | 并发提议的 LLM Agent 数量 |
| `--evaluators` | 并发执行交叉验证的评估进程数量 |
| `--max-evaluations` | 实验总评估预算轮数 |

### 可选覆盖参数与消融开关

- 可选覆盖：`--reset-every`（默认 `25`，`0` 关闭弱岛重置）、`--timeout-s`（覆盖任务评估超时）、`--pro-effort` / `--flash-effort`（覆盖模型推理强度）、`--extend`（在配置冻结不变的前提下扩大 `max_evaluations` 或调整 `--agents`/`--evaluators`）。
- 核心消融：`--no-memory`（移除历史记忆、跨岛可见性与档案假设）、`--no-feedback`（移除验证诊断与档案分数）、`--no-planning`（移除研究规划、停滞引导与跨岛互补交叉）。

## 快速运行

在 Linux 仓库根目录执行。需要 Python 3.11 或以上、`uv` 及 `pi` CLI。复制 `.env.example` 为 `.env` 并填写 `FLASH_LLM_BASE_URL`、`FLASH_LLM_API_KEY`、`PRO_LLM_BASE_URL` 和 `PRO_LLM_API_KEY`（系统环境变量优先）。

```bash
uv sync

# Prudential 4 岛 50 轮 flash_first（Pro=DeepSeek V4 Flash, Flash=Qwen4 35B）
uv run python -m autoresearch.main \
  --task prudential_life \
  --exp-id prudential-flash-first-50 \
  --pro-model deepseek_v4_flash \
  --flash-model qwen4_35b_a3b \
  --routing-mode flash_first \
  --islands 4 --agents 4 --evaluators 2 --max-evaluations 50

# 纯 Flash 对比或消融实验（无需 --pro-model）
uv run python -m autoresearch.main \
  --task prudential_life \
  --exp-id prudential-no-memory \
  --flash-model qwen4_35b_a3b \
  --routing-mode flash_only \
  --islands 4 --agents 4 --evaluators 2 --max-evaluations 50 \
  --no-memory

# 导出最终提交与分析图表
uv run python scripts/final_test.py runs/prudential-flash-first-50 --ensemble
uv run python scripts/analyze.py runs/prudential-flash-first-50 runs/prudential-no-memory
uv run pytest -n auto
```

`runs/<exp_id>/manifest.json` 冻结配置、任务文件和输入数据的 SHA-256。`state.db` 保存队列、分数、保留决策、token 与成本。`campaign.log` 与标准错误同步输出实时进度。`proposals/` 保存候选代码、diff 与代理轨迹（`agent_meta.json`、`agent_trace.jsonl`），`evaluations/` 保存验证诊断和折外预测。

## 核心机制与稳定性

- **多岛自主分化**：开局冷启动阶段通过提案级错峰把其他岛已选思路摘要注入简报，由模型自主开辟互异建模范式；每岛维持 Top-5 活跃程序，弱岛定期从基线干净重启。
- **Pro / Flash 路由**：
  - `standard`：Pro 负责冷启动、重置、剪枝恢复、停滞与跨岛交叉，Flash 负责常规迭代；
  - `flash_first`：Flash 承担常规迭代、跨岛交叉和停滞冷却期（约 85%–90% 评估），Pro 仅负责冷启动、重置与带冷却期的低频停滞破局；
  - `flash_only`：全程使用 Flash 模型，无需配置 Pro 端点。
- **内置内存与故障隔离**：
  - 候选评估在独立进程组中以单线程环境运行，并自动将自身 `oom_score_adj` 设为 `1000`；一旦某个候选脚本触发 OOM，内核优先终止该候选子进程，引擎将其记为 `evaluation_failed` 后继续运行，不中断整场实验。
  - 验证集所有折的训练文件落盘缓存后，主进程自动释放原始完整训练语料并回收内存，避免常驻数 GB 数据。
  - Agent 调用通过 `PiAgentAdapter` 在独立进程组中执行，支持瞬态失败自动退避重试与超时清理；单次提议或契约失败同样记为失败轮次而非中止实验。

在 WSL 下如果仓库位于 `/mnt/*` 挂载盘，可将 `UV_PROJECT_ENVIRONMENT` 指向 Linux 原生文件系统路径（例如 `export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/autoresearch"` 后重新 `uv sync`），能显著降低子进程 Python 导入开销。

## 接入新任务

1. 创建 `tasks/<new_task>/`。在 `program.md` 写明目标、数据模式、物理边界、可用库及候选接口，在 `baseline/solution.py` 提供基线，并可按需提供只读自检脚本 `check_solution.py`。
2. 在 `__init__.py` 导出 `metric_name`、`direction`（`minimize` 或 `maximize`）和任务钩子函数（参考 [pkdd15_taxi](tasks/pkdd15_taxi/__init__.py)）：`load_validation`、`evaluate`、`compute_residuals`、`smoke_test`、`final_test`，以及可选的 `mock_proposal`、`final_test_ensemble`。
3. 新增 `configs/tasks/<new_task>.yaml` 声明 5 个任务固有字段，即可用 `--task <new_task>` 启动完整流程。
