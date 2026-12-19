# AutoResearch

面向机器学习竞赛与可量化研究任务的自动化实验研究智能体系统。系统围绕固定评测指标自主完成“研究规划—代码修改—沙箱快筛—冻结交叉验证—分析反思—离线集成”的闭环迭代，并支持通过统一任务协议接入不同模态的竞赛任务。

## 系统架构

1. **Step 0 只读 EDA（`src/autoresearch/eda.py`）**：基线 `P1` 评估完成后自动运行一次（0 次 LLM 调用、不计入实验预算），生成包含数据规模、缺失分布、目标分布、高相关特征及基线误差切片的 `eda_report.md`，以只读方式挂载给规划顾问与各研究沙箱。
2. **低频里程碑顾问（`src/autoresearch/advisor.py`）**：仅在开局规划（`opening`）、固定间隔复盘（`milestone`）、全分枝停滞及末尾汇流阶段（`confluence`）触发，负责多范式异构分枝规划、停滞分枝淘汰与跨分枝特征汇流；日常轮次由调度器直接分配，避免高频规划开销。
3. **三层结构化记忆（`src/autoresearch/db.py`）**：
   - Layer 1：只读 `eda_report.md`。
   - Layer 2：`branch_ledger` 分枝实验账本，由冻结评估器在 5 折交叉验证后自动裁定 `win` 或 `dead_end`。
   - Layer 3：`global_lessons` 跨分枝全局经验，由里程碑顾问定期提炼与维护。
4. **隔离沙箱与快筛机制（`src/autoresearch/sandbox.py`、`agent_adapter.py`）**：每轮提案在独立工作目录中运行，智能体可调用任务自带的 `check_solution.py` 进行接口校验与 Fold-0 快速诊断（耗时、`overfit_gap`、误差切片），支持 `pi` 与 `codex` 两种 Agent Harness。
5. **冻结评测与离线嵌套 Stacking（`src/autoresearch/evaluator.py`、`stacking.py`）**：候选代码提交后交由不可篡改的固定评估器执行 5 折交叉验证；实验结束后通过 `scripts/final_test.py --ensemble` 自动在 OOF 上执行相关性去重、线性融合与正则化嵌套 CV Level-2 Ridge Stacking，择优导出最终预测结果。

## 评测隔离与完整性保障

- **代码与数据严格隔离**：智能体仅可修改沙箱内的候选 `solution.py`，无法访问私榜测试标签，也不能修改任务评测器、指标定义或历史分数记录。
- **契约哈希校验**：实验启动时在 `runs/<exp-id>/manifest.json` 中固化任务评测脚本与预处理数据的 SHA-256 哈希，续跑及终测阶段自动校验一致性。

## 目录结构

```text
configs/
  models/        # 模型配置（model_id、reasoning_effort、timeout 等）
  tasks/         # 任务配置（数据目录、主指标与优化方向、超时时间）
src/autoresearch/
  main.py        # 命令行入口与主循环编排
  advisor.py     # 里程碑规划、分枝调度与单轮提示构造
  agent_adapter.py # Pi / Codex / Mock 智能体适配器
  sampler.py     # 并发提案生产
  evaluator.py   # 冻结 5 折评测与账本裁定
  db.py          # SQLite 实验状态库与分枝记忆
  stacking.py    # 通用离线集成与嵌套 CV Stacking
  eda.py         # Step 0 自动探索性分析
  sandbox.py     # 隔离沙箱环境管理
  task.py        # 可插拔任务协议加载器
tasks/           # 各竞赛任务适配（baseline、prepare_data、evaluate、check_solution、final_test）
scripts/         # 终测导出（final_test.py）与中文分析图表生成（analyze.py）
tests/           # 核心不变量、适配器与端到端测试
```

## 已接入任务

| 任务名（`--task`） | Kaggle 赛题 | 模态与任务类型 | 官方指标 | 数据准备脚本 |
| --- | --- | --- | --- | --- |
| `pkdd15_taxi` | ECML/PKDD 15: Taxi Trip Time Prediction (II) | GPS 变长轨迹时空回归 | RMSLE（越低越好） | `tasks/pkdd15_taxi/prepare_data.py` |
| `prudential_life` | Prudential Life Insurance Assessment | 高维表格有序分类 | QWK（越高越好） | `tasks/prudential_life/prepare_data.py` |
| `amazon_employee_access` | Amazon.com - Employee Access Challenge | 高基数稀疏类别二分类 | ROC-AUC（越高越好） | `tasks/amazon_employee_access/prepare_data.py` |

## 环境配置

1. 安装 Python 依赖（Python `>=3.11`，含 `lightgbm`、`xgboost`、`catboost`、`optuna`、`scipy` 及 CUDA 12.8 `torch`）：
   ```bash
   uv sync
   ```
2. 复制环境变量模板并填写模型 API 地址与密钥：
   ```bash
   cp .env.example .env
   ```
3. 评估器会根据并发数自动分配 CPU 线程数，并透传本机 NVIDIA GPU 环境。

## 快速开始

### 1. 准备数据

使用真实 Kaggle 数据（先将竞赛原始文件放至对应 `data/<task>/raw/` 目录）或生成合成数据用于本地验证：

```bash
# 合成数据快速验证
uv run python tasks/pkdd15_taxi/prepare_data.py --synthetic
uv run python tasks/prudential_life/prepare_data.py --synthetic
uv run python tasks/amazon_employee_access/prepare_data.py --synthetic

# 真实竞赛数据预处理示例
uv run python tasks/pkdd15_taxi/prepare_data.py --raw-dir data/pkdd15_taxi/raw
uv run python tasks/prudential_life/prepare_data.py --raw-dir data/prudential/raw
uv run python tasks/amazon_employee_access/prepare_data.py --raw-dir data/amazon_employee_access/raw
```

### 2. 运行自动化研究实验

```bash
# Mock 端到端烟测
uv run python -m autoresearch.main \
  --task pkdd15_taxi \
  --exp-id demo-mock \
  --model mock \
  --agents 2 \
  --evaluators 2 \
  --max-evaluations 10

# 真实模型正式实验（默认 pi harness）
uv run python -m autoresearch.main \
  --task pkdd15_taxi \
  --exp-id taxi-gpt62-m-30 \
  --model gpt62_sol_high \
  --effort medium \
  --agents 2 \
  --evaluators 2 \
  --max-evaluations 30

# 可选参数：切换 Codex harness 或指定 service tier（如 priority）
uv run python -m autoresearch.main \
  --task pkdd15_taxi \
  --exp-id taxi-gpt62-codex-30 \
  --model gpt62_sol_high \
  --effort medium \
  --harness codex \
  --service-tier priority \
  --agents 2 \
  --evaluators 2 \
  --max-evaluations 30
```

### 3. 消融实验开关

```bash
# 关闭里程碑规划与异构分枝调度
uv run python -m autoresearch.main --task pkdd15_taxi --exp-id ab-no-plan --model gpt62_sol_high --effort medium --agents 2 --evaluators 2 --max-evaluations 30 --no-planning

# 关闭分枝账本与跨分枝全局记忆
uv run python -m autoresearch.main --task pkdd15_taxi --exp-id ab-no-mem  --model gpt62_sol_high --effort medium --agents 2 --evaluators 2 --max-evaluations 30 --no-memory

# 关闭细粒度诊断反馈（仅保留单一总分）
uv run python -m autoresearch.main --task pkdd15_taxi --exp-id ab-no-fb   --model gpt62_sol_high --effort medium --agents 2 --evaluators 2 --max-evaluations 30 --no-feedback
```

### 4. 终测提交与分析图表

```bash
# 导出单模最优或离线多分支集成的最终测试预测（生成 runs/<exp-id>/final_eval/submission.csv 与 metrics.json）
uv run python scripts/final_test.py runs/taxi-gpt62-m-30
uv run python scripts/final_test.py runs/taxi-gpt62-m-30 --ensemble

# 导出实验汇总表与中文迭代轨迹图表（输出至 runs/<exp-id>/analysis/）
uv run python scripts/analyze.py runs/taxi-gpt62-m-30
```

## 测试

```bash
uv run pytest -v
```
