# AutoResearch

AutoResearch 运行可复现的模型搜索实验。引擎通过采样器向代理请求候选程序，通过评估器验证候选，再把结果写入 SQLite。任务目录定义数据、沙箱自检、评估和最终测试，配置与命令行按“引擎默认 / 任务档案 / 模型档案”三层正交组合。

| 任务 | 目标 | 验证指标 |
| --- | --- | --- |
| `pkdd15_taxi` | [ECML/PKDD 15: Taxi Trip Time Prediction (II)](tasks/pkdd15_taxi/program.md) | RMSLE，越低越好 |
| `prudential_life` | [Prudential Life Insurance Assessment](tasks/prudential_life/program.md) | QWK，越高越好 |

## 配置结构

- `configs/default.yaml`：引擎全局默认超参（搜索参数、消融开关、默认模型名）。
- `configs/tasks/<task>.yaml`：每个赛题 1 个文件，仅保存数据路径、评估超时与指标量纲参数（`stage1_margin`、`sampling_temperature`）。
- `configs/models/<model>.yaml`：每个模型 1 个文件，仅保存端点环境变量名、`model_id`、`reasoning_effort`、超时和 `max_tokens`（如 `qwen4_35b_a3b.yaml`、`deepseek_v4_flash.yaml`、`claude_opus_5_5.yaml`）。

换任务、换模型、改并发/轮数或跑消融，均直接通过命令行组合，无需新建实验配置文件；命令行覆盖后的完整配置会自动冻结进 `runs/<exp_id>/manifest.json`。

## 快速运行

在 Linux 仓库根目录执行。需要 Python 3.11 或以上及 `uv`。

```bash
uv sync
uv run python tasks/pkdd15_taxi/prepare_data.py --synthetic
uv run python -m autoresearch.main --task pkdd15_taxi --exp-id demo
uv run python scripts/final_test.py runs/demo
uv run python scripts/final_test.py runs/demo --ensemble
uv run python scripts/analyze.py runs/demo
```

`runs/<exp_id>/manifest.json` 冻结配置、任务文件和输入数据的 SHA-256，并记录 `metric_name` 和 `direction`。`state.db` 保存队列、分数、保留决策、token 与成本。`campaign.log` 与标准错误同步记录实时运行进度（含模型档位、耗时、验证分数与岛屿重置）。`proposals/` 保存候选代码、改动与代理调用轨迹（`agent_meta.json`、`agent_trace.jsonl`），`evaluations/` 保存验证诊断和折外预测。用同一个实验 ID 和配置重跑可接续实验。同一实验由单个主进程管理。

## 搜索、多样性与并发

- **多岛自主分化种群**：默认不预设具体算法方向，开局冷启动阶段通过提案级轻量错峰把其他岛已选用的思路摘要注入简报，由 Pro 模型自主开辟互异的建模范式（也支持按需在配置中用 `island_charters` 显式指定固定方向）；候选从各岛 Top-K 活跃档案中按 `sampling_temperature` 采样父代，简报附带本岛活跃档案、其他岛主力方向与跨代持久记忆。
- **岛内 Top-K 与严格准入**：候选需严格优于父代或刷新岛内最优才记为保留（冷启动首轮破冰除外），每座岛维持最多 `island_top_k` 个活跃非种子程序；并发重置后延迟完成的强候选若优于新代最优，直接并入当前代而不丢弃。弱岛重置默认从基线干净重启并参考其他岛活跃方向，避免跨岛代码克隆。
- **跨岛融合互补**：按残差凸组合最优 OOF 增益（`complementarity_gain`）匹配跨岛伙伴，在简报中给出最优融合权重与预期误差降幅。
- **动态首折级联剪枝**：常规微调按父代首折分数收紧剪枝门槛，冷启动与结构探索按基线与父代中较宽松者留出探索空间。
- **Pro / Flash 路由模式（`search.routing_mode` / `--routing-mode`）**：
  - `standard`（默认）：Pro 模型负责冷启动、重置、剪枝后恢复、停滞与跨岛交叉，Flash 模型负责常规迭代；
  - `flash_first`（FunSearch 风格高通量探索）：Flash 模型承担常规探索、跨岛交叉和停滞冷却期（约 85%–90%+ 评估），Pro 模型仅负责冷启动、弱岛重置及带冷却期的低频停滞破局（单次 Pro 停滞破局未创新高后自动退回 Flash 冷却 `pro_cooldown` 轮，默认 4 轮）；
  - `flash_only`：全程使用 Flash 模型（等价于 `ablation.pro_model_escalation: false`，完整保留冷启动分化、停滞引导、交叉去重与首折剪枝策略，且无需配置 Pro 模型端点）。
- **命令行消融开关**：支持 `--no-memory`（隐藏历史记忆及档案假设）、`--no-feedback`（隐藏评估反馈及档案分数）、`--no-planning`（隐藏规划提示、停滞引导与跨岛互补规划）、`--no-cascade`、`--no-complementarity`、`--islands 1`。
- **并发与续跑扩展**：每座岛同一时刻最多保留 1 个在途任务，确保停滞计数和升档判断基于最新反馈。`--workers N` 会同步设置 `num_samplers=N`、`num_evaluators=N` 与匹配的 `max_pending_jobs`；已完成实验可在任务、数据和搜索策略不变时用 `--extend` 扩大 `max_evaluations` 或调整并发数；交付时支持 `--ensemble` 按各岛冠军的折外残差凸组合融合输出 `submission.csv`。

```bash
# Prudential 4 岛 50 轮 flash_first（Pro=DeepSeek V4 Flash, Flash=Qwen4 35B）
uv run python -m autoresearch.main \
  --task prudential_life \
  --pro-model deepseek_v4_flash \
  --flash-model qwen4_35b_a3b \
  --routing-mode flash_first \
  --islands 4 --workers 4 --max-evaluations 50 --reset-every 25 \
  --exp-id prudential-flash-first-50 --adapter pi

# 纯 Flash 对照或任意消融组合（无需新增 YAML）
uv run python -m autoresearch.main \
  --task prudential_life --flash-model qwen4_35b_a3b --routing-mode flash_only \
  --islands 4 --workers 4 --max-evaluations 50 --no-memory \
  --exp-id prudential-no-memory --adapter pi

uv run python scripts/analyze.py runs/prudential-flash-first-50 runs/prudential-no-memory
uv run pytest -n auto
```

在 WSL 下如果仓库位于 `/mnt/*` 挂载盘，可将 `UV_PROJECT_ENVIRONMENT` 指向 Linux 原生文件系统路径（例如 `export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/autoresearch"` 后重新 `uv sync`），能显著降低子进程 Python 导入开销并加快测试与评估。

## 配置代理

复制 `.env.example` 为 `.env`，填写 `FLASH_LLM_BASE_URL`、`FLASH_LLM_API_KEY`、`PRO_LLM_BASE_URL` 和 `PRO_LLM_API_KEY`（或在对应模型配置文件中指定自定义环境变量名）。系统环境变量优先。默认 Mock 代理无需端点。

真实执行入口是 `PiAgentAdapter.propose()`，在隔离进程组中以单线程环境调用 `pi`（通过 `max_tokens` 控制输出上限并对瞬态失败自动退避重试），超时或中断时清理整个子进程组；单次提议失败会记为失败轮次而不会中断整场实验。使用 `--adapter pi` 启动真实搜索。候选评估可通过 `execution.use_docker` 启用无网络容器执行。

## 接入新任务

1. 创建 `tasks/<new_task>/`。在 `program.md` 写明目标、数据模式、物理边界、可用库及候选接口，在 `baseline/solution.py` 提供基线，并可按需提供只读沙箱检查脚本 `check_solution.py`（自动随沙箱冻结挂载）。
2. 在 `__init__.py` 导出 `metric_name`、`direction`（`minimize` 或 `maximize`）和任务钩子函数（参考 [pkdd15_taxi](tasks/pkdd15_taxi/__init__.py)）：
   - `load_validation(prepared_dir)`、`evaluate(...)`、`compute_residuals(data, predictions)`、`smoke_test(...)`、`final_test(...)`，以及可选的 `mock_proposal(...)`、`final_test_ensemble(...)`。
3. 新增 `configs/tasks/<new_task>.yaml` 声明数据路径、超时和指标量纲参数，用 `--task <new_task>` 跑通基线、候选、最终测试与分析。
