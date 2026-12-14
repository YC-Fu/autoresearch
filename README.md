# AutoResearch v5 (Agent-Native)

面向表格竞赛的自主研究与实验引擎，采用 **Step 0 自动 EDA + 低频里程碑顾问（Milestone Advisor）+ 三层结构化记忆 + 沙箱 Fold-0 快筛 + 离线嵌套 CV Level-2 Stacking** 架构。

## 核心架构

1. **Step 0 只读 EDA（`eda_report.md`）**：基线 `P1` 评估完成后自动执行一次（0 次 LLM 调用，不消耗评估预算），生成数据形状、缺失、目标分布、高相关特征及基线高权重误差切片，以只读方式挂载给开局顾问和每个研究沙箱。
2. **低频 Milestone Advisor（`advisor.py`）**：仅在 `opening`（开局设定 3–4 条异构模型族分枝）、`milestone`（每 `max(5, max_evaluations // 5)` 轮）或全分枝停滞、以及 `confluence`（末尾 ~15% 预算特征汇流）时调用；日常迭代由 `store.claim_next_round()` 直接调度，0 顾问开销。
3. **三层结构化记忆**：
   - Layer 1：只读 `eda_report.md`。
   - Layer 2：`branch_ledger` 分枝实验账本，由冻结评估器在 5 折 CV 后自动裁定 `win` / `dead_end`（Agent 仅在 `hypothesis.json` 中客观声明 `changes`）。
   - Layer 3：`global_lessons` 跨分枝全局经验（最多 6 条，由顾问在里程碑维护）。
4. **沙箱 Fold-0 快筛（`check_solution.py`）**：单轮内可快速验证契约、1D/2D 概率输出、Fold-0 分数、训练探针 `overfit_gap`、误差切片与耗时。
5. **离线嵌套 CV Level-2 Stacking**：`prudential_life` 支持 1D 连续分数以及 2D `(N, 8)` 类别概率 / `(N, 7)` 有序累计概率；离线集成自动对比线性融合与正则化嵌套 CV Level-2 Ridge Stacking（0 LLM 轮次），择优导出。

## 环境与硬件

- 安装依赖（含 `catboost`、`optuna`、`scipy` 及 CUDA 12.8 `torch`）：
  ```bash
  uv sync
  ```
- 评估器根据并行度动态分配 CPU 线程（`evaluator_threads = min(6, max(2, (nproc - 4) // evaluators))`）并透传 WSL/Linux NVIDIA GPU 环境。

## 常用命令

```bash
# 准备合成数据
uv run python tasks/prudential_life/prepare_data.py --synthetic
uv run python tasks/pkdd15_taxi/prepare_data.py --synthetic

# 启动完整实验（Mock 或真实模型）
uv run autoresearch --task prudential_life --exp-id demo --model mock --max-evaluations 10

# 三种消融模式
uv run autoresearch --task prudential_life --exp-id ab-no-plan --model mock --no-planning --max-evaluations 10
uv run autoresearch --task prudential_life --exp-id ab-no-mem  --model mock --no-memory --max-evaluations 10
uv run autoresearch --task prudential_life --exp-id ab-no-fb   --model mock --no-feedback --max-evaluations 10

# 最终测试（单模 / 多分枝融合与 Stacking）
uv run python scripts/final_test.py runs/demo --private-dir data/prudential/private_test
uv run python scripts/final_test.py runs/demo --private-dir data/prudential/private_test --ensemble

# 导出中文分析图表
uv run python scripts/analyze.py runs/demo
```

## 测试

```bash
uv run pytest -v
```
