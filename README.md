# AutoResearch

AutoResearch 运行可复现的模型搜索实验。引擎通过采样器向代理请求候选程序，通过评估器验证候选，再把结果写入 SQLite。任务目录定义数据、评估和最终测试。更换配置中的 `task` 即可切换任务。

| 任务 | 目标 | 验证指标 |
| --- | --- | --- |
| `pkdd15_taxi` | [ECML/PKDD 15: Taxi Trip Time Prediction (II)](tasks/pkdd15_taxi/program.md) | RMSLE，越低越好 |

## 快速运行

在 Linux 仓库根目录执行。需要 Python 3.11 或以上及 `uv`。

```bash
uv sync
uv run python tasks/pkdd15_taxi/prepare_data.py --synthetic
uv run python -m autoresearch.main --config configs/default.yaml --exp-id demo
uv run python scripts/final_test.py runs/demo
uv run python scripts/analyze.py runs/demo
```

`runs/<exp_id>/manifest.json` 冻结配置、任务文件和输入数据的 SHA-256，并记录 `metric_name` 和 `direction`。`state.db` 保存队列、分数、保留决策、token 与成本。`proposals/` 保存候选代码与改动，`evaluations/` 保存验证诊断和折外预测。用同一个实验 ID 和配置重跑可接续实验。同一实验由单个主进程管理。旧版实验应使用生成该实验的代码版本继续运行和导出。

## 搜索、并发与消融

候选从岛屿种群中选出父程序。首折剪枝根据基线首折与 `stage1_margin` 判断候选是否继续。完整评估返回主指标 `primary_metric`、折均值 `mean_metric` 和折间标准差 `fold_std`。保留判定按 `acceptance_alpha` 惩罚折间波动。最小化时在均值上加惩罚，最大化时从均值中扣除惩罚。已保留的候选与基线按主指标选出优胜程序。

默认配置运行一个采样器和一个评估器。`configs/parallel.yaml` 各运行两个。`max_pending_jobs` 限制准备中和排队中的提案数。`max_evaluations` 统计候选尝试，包含剪枝和失败，基线单独评估。消融配置可关闭记忆、反馈、规划、强模型升级，或将种群缩为单岛。

```bash
uv run python -m autoresearch.main --config configs/parallel.yaml --exp-id parallel
uv run python -m autoresearch.main --config configs/ablation_no_feedback.yaml --exp-id no-feedback
uv run python scripts/analyze.py runs/demo runs/parallel runs/no-feedback
```

用同一任务和准备数据对照消融配置。分析输出写入首个实验的 `analysis/`，包括简体中文 PNG 图表和 Markdown 汇总。内置字体为 [Noto Sans SC 子集](scripts/assets/OFL-NotoSansSC.txt)。可用 `--font` 提供适合任务指标名称的字体。

## 配置代理

复制 `.env.example` 为 `.env`，填写 `FAST_LLM_BASE_URL`、`FAST_LLM_API_KEY`、`STRONG_LLM_BASE_URL` 和 `STRONG_LLM_API_KEY`。系统环境变量优先。YAML 保存任务、模型 ID、推理强度、超时和执行参数，并通过变量名引用端点和密钥。默认 Mock 代理无需端点。

真实执行入口是 `PiAgentAdapter.propose()`，当前为会抛出 `NotImplementedError` 的接入点。实现时用 `build_runtime_env()` 生成子进程环境变量，在每轮沙箱中调用 `pi` 并返回 `ProposalResult`。完成后使用 `--adapter pi` 运行。候选评估可通过 `execution.use_docker` 启用任务的容器执行方式。`pkdd15_taxi` 使用 `execution.docker_image` 在无网络容器内运行候选，镜像需提供 Python、NumPy、pandas 和 scikit-learn。默认本机执行继承当前 Linux 用户权限。

## 接入新任务

1. 创建 `tasks/<new_task>/`。在 `program.md` 写明竞赛或论文目标、数据协议、指标及候选接口，并在 `baseline/solution.py` 提供基线。准备脚本负责隔离拟合数据、验证标签和最终保留集，并生成可向代理展示的沙箱样本。
2. 在 `__init__.py` 导出 `metric_name`、`direction`（`minimize` 或 `maximize`）和任务函数。可参考 [首个任务的实现](tasks/pkdd15_taxi/__init__.py)。

   - `load_validation(prepared_dir)` 加载验证数据。`evaluate(solution, data, output_dir, ...)` 测量候选，接受可选的 `parent` 诊断和 `prune_stage1(score)` 剪枝回调。完整评估返回 `status: evaluated`、`primary_metric`、`mean_metric`、`fold_std`，并写出含 `fold_metrics` 的 `diagnostics.json` 与 `oof_preds.npy`。剪枝时返回 `status: stage1_pruned`。
   - `compute_residuals(data, predictions)` 返回一维折外残差。`smoke_test(solution, sample_dir, ...)` 检查候选接口，候选失败时抛出 `CandidateError`。`final_test(solution, prepared_dir, output_dir, ...)` 接收 `raw_dir` 和 `private_dir`，负责生成最终产物并返回指标字典。三种评估入口接收超时和容器配置，冒烟测试还接收 `scratch_dir`。
   - 如需用 Mock 代理离线运行，实现 `mock_proposal(code, brief, round_id)`，返回候选源码和假设字典。

3. 将配置的 `task` 改为新目录名，指定准备数据和沙箱样本，再用少量评估跑通基线、候选、最终测试与分析。任务目录中的文件会随实验冻结，原始数据和运行产物放在任务目录之外。
