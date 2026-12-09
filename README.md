# AutoResearch

面向 [ECML/PKDD 15 Taxi Trip Time Prediction (II)](https://www.kaggle.com/competitions/pkdd-15-taxi-trip-time-prediction-ii) 的波尔图出租车行程时间模型搜索。使用官方指标 RMSLE，Private LB 第 1 名 `0.29083` 为研究目标。

`harness/` 准备历史快照，并在独立进程中评估 `workspace/solution.py`。每个快照只用当时已完成的行程训练，并用仍在途的轨迹前缀验证。折级真值由评估器读取。基线在固定随机种子下最多采样 15 万条训练行程，用轨迹前缀、时间和坐标特征训练 `HistGradientBoostingRegressor`。

采样器从岛屿种群选择父程序，生成提案并通过 SQLite 队列交给评估器。默认先评估第 0 折，超过基线第 0 折 RMSLE 加 `stage1_margin` 的提案会提前停止。完整评估报告合并样本的 RMSLE 和各折分数。保留提案使用各折平均 RMSLE 加 `acceptance_alpha × fold_std`，并与父程序比较。最终程序从保留的候选和基线中按合并样本的 RMSLE 选择。任务宪章和沙箱编辑规则见 [program.md](program.md) 和 [sandbox_agents.md](sandbox_agents.md)。

## 使用合成数据运行

在 Linux 仓库根目录执行。需要 Python 3.11 或以上及原生 Linux 的 `uv`。

```bash
uv sync
uv run python harness/prepare_data.py --synthetic
uv run python -m autoresearch.main --config configs/default.yaml --exp-id demo
uv run python scripts/final_test.py runs/demo
uv run python scripts/analyze.py runs/demo
```

默认 `1x1` 流水线有一个采样器和一个评估器，允许一个待评估提案。`configs/parallel.yaml` 启动 `2x2` 流水线。`max_evaluations` 统计候选尝试次数，含剪枝、失败和完整评估，基线单独评估。`--mock-crash-round 3` 可让第 3 个 Mock 提案在冒烟测试时抛异常。合成模式将保留集写入独立的 `private_test/`，验证分数与保留集分数只用于检查流程。

每个实验保存在 `runs/<exp_id>/`。`manifest.json` 记录配置、准备数据和评估层哈希。`state.db` 记录提案、模型档位、模拟 token 与成本、决策和事件。`proposals/` 保存代码与 diff，`evaluations/` 保存完成评估的折级分数、误差切片和 OOF 预测。用同一实验 ID 和原配置重跑可接续未完成的实验。运行期间最多允许一个主进程管理同一实验。

## 使用 Kaggle 数据

在 Kaggle 接受比赛规则并获取 CSV 文件。将完整训练轨迹放入 `data/raw/train.csv`，将可选的官方快照输入放入 `data/raw/test.csv`。下载文件如果名为 `test_public.csv`，保存时改名为 `test.csv`。训练表需保留原始九列及未截断的 `POLYLINE`。

```bash
uv run python harness/prepare_data.py --prepared-dir data/kaggle/prepared --sample-dir data/kaggle/sample
uv run python -m autoresearch.main --exp-id kaggle \
  --prepared-dir data/kaggle/prepared --sample-dir data/kaggle/sample
uv run python scripts/final_test.py runs/kaggle --private-dir private_test/kaggle
```

准备脚本使用五个不同历史周的快照。提供官方测试输入时，按每组最后观测点估计当地快照时间，再匹配星期和时刻。最终评估在人工触发后执行。指定私有保留集目录时，目录内应有 `test.pkl` 和 `targets.npy`。该路径不存在时，正式实验读取官方测试输入，校验 320 行，按原顺序写出 `final_eval/submission.csv`。只有带标签的保留集会计算最终 RMSLE。运行前用不同目录区分合成与正式数据。

## 运行消融和对比

```bash
uv run python -m autoresearch.main --config configs/parallel.yaml --exp-id parallel
uv run python -m autoresearch.main --config configs/ablation_no_feedback.yaml --exp-id no-feedback
uv run python scripts/analyze.py runs/demo runs/parallel runs/no-feedback
```

`configs/ablation_*.yaml` 分别关闭记忆、反馈、规划或强模型升级，也可将种群缩成单岛。分析产物写入首个实验的 `analysis/`，包括简体中文 PNG 和 Markdown 汇总。对比时使用同一份准备数据。字体随仓库提供，更新图表文案时可用 `--font` 指定完整的简体中文字体。字体子集来源为 Google Fonts 的 Noto Sans SC，许可证见 [OFL-NotoSansSC.txt](scripts/assets/OFL-NotoSansSC.txt)。

## 配置模型端点

将 `.env.example` 复制为 `.env` 并填写 `FAST_LLM_BASE_URL`、`FAST_LLM_API_KEY`、`STRONG_LLM_BASE_URL`、`STRONG_LLM_API_KEY`。已设置的系统环境变量优先。模型 ID、推理强度、超时及环境变量名在 `configs/default.yaml` 的 `models.fast` 和 `models.strong` 配置。Mock 模式无需端点。

`--adapter pi` 读取端点配置。接入真实执行器的入口为 `PiAgentAdapter.propose()`。实现时将 `build_runtime_env()` 的返回值传给以每轮沙箱为工作目录的 `pi` 子进程，并按 `ProposalResult` 返回 token 和成本。当前方法会显式抛出 `NotImplementedError`。

本机候选评估使用独立进程和工作目录，继承当前用户的文件权限。运行不可信候选时，可将 `execution.use_docker` 设为 `true`，并提供已安装 NumPy、pandas 和 scikit-learn 且可用 `python` 启动的 `execution.docker_image`。评估器用 `--network none` 启动容器，只挂载该次调用的候选与模型输入。
