# 任务宪章

目标竞赛为 Prudential Life Insurance Assessment（Kaggle，2016），根据人寿保险申请人的产品信息、体检指标、雇佣与投保历史、家族与病史特征预测风险等级 `Response`（有序整数 `1`–`8`）。官方指标为 **Quadratic Weighted Kappa（`QWK`）**，越高越好（`maximize`）。Kaggle Private LB 第 1 名为 `0.67938`，第 10 名为 `0.67754`，可作为长期参考目标。

## 数据模式与领域特征

训练集共 59,381 行，官方测试集共 19,765 行，输入包含 `Id` 与 126 个特征列：

- `Product_Info_1`–`Product_Info_7`：产品属性。其中 **`Product_Info_2` 是唯一的字符串类别列**（19 个取值：`A1`–`A8`、`B1`–`B2`、`C1`–`C4`、`D1`–`D4`、`E1`，首字母代表大类、数字代表细分）。
- `Ins_Age`、`Ht`、`Wt`、`BMI`：归一化后的申请人年龄、身高、体重和体质指数，与承保风险强相关，且存在显著非线性交互（如 `BMI * Ins_Age`、`Wt / Ht`）。
- `Employment_Info_1`–`6`、`InsuredInfo_1`–`7`、`Insurance_History_1`–`5, 7`–`9`（无 `Insurance_History_6`）、`Family_Hist_1`–`5`：雇佣、被保人、历史保单和家族史特征。
- `Medical_History_1`–`41`：病史特征，混合离散编码、有序/连续计数与高缺失列（例如 `Medical_History_1/10/15/24/32` 缺失率较高）。
- `Medical_Keyword_1`–`48`：48 个 0/1 二值医学关键词标记，总命中数及关键组合与风险高度相关。
- **缺失模式**：共 13 列含缺失值（`Employment_Info_1/4/6`、`Insurance_History_5`、`Family_Hist_2/3/4/5`、`Medical_History_1/10/15/24/32`）。缺失本身包含承保流程信号（缺失总数、分组缺失模式通常有效）。
- **目标分布（`Response`）**：仅训练表包含，取值为 `1..8` 整数，类别高度不均衡（`8` 约占 32.8%，`6` 约占 18.9%，而 `3` 仅约 1.7%、`4` 仅约 2.4%）。

正式提交含 19,765 行，列为 `Id,Response`（`1..8` 整数）。

## 候选程序接口与评估语义

在 `workspace/solution.py` 实现以下接口：

```python
def fit_and_predict(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    ...
```

训练表含 `Response`，验证表与可选测试表只含输入字段。`test_df` 为 `None` 时 `test_preds` 必须为 `None`。支持三种合法返回格式（按输入行顺序）：

1. **一维连续风险分数 `(N,)`**：接近 `[1, 8]` 的连续回归分数或期望值（不要在 `fit_and_predict()` 内提前取整）。
2. **二维 8 类概率 `(N, 8)`**：每行对应 `Response=1..8` 的类别概率（行和为 1），评估器自动计算期望值 $\hat{y} = \sum_{k=1}^8 k \cdot p_k$ 并保留完整概率矩阵供离线 Level-2 Ridge Stacking 使用。
3. **二维 7 阈值有序累计概率 `(N, 7)`**：每列对应 $P(Y > k),\, k=1..7$，评估器自动计算期望值 $\hat{y} = 1 + \sum_{k=1}^7 P(Y > k)$ 并保留完整概率矩阵供离线 Level-2 Ridge Stacking 使用。

评估器计分规则：
- **外部嵌套 CV 阈值优化与离线 Level-2 Stacking 由评估器统一完成**：评估器收集 5 折折外预测后，对每一折仅用其余 4 折无泄漏拟合 7 个最优 QWK 切分阈值并在该折计分；多分支融合时会自动对比线性融合与正则化嵌套 CV Level-2 Ridge Stacking（同时利用 1D 连续分数与 2D 概率输出）。
- 遵守防泄漏硬底线：只从 `train_df` 拟合编码器、缩放器、模型与任何内部阈值，禁止访问验证/测试标签、使用 `Id` 推断标签、跨折共享拟合状态，或用最终测试结果调参。

## 运行环境与沙箱自检

- 可用核心库：`numpy`、`pandas`、`scipy`、`scikit-learn`、`lightgbm`、`xgboost`、`catboost`、`optuna`、`torch`（CUDA 可用）。
- 多核与 GPU：评估器根据并行度动态分配 CPU 线程（可通过 `int(os.environ.get("AUTORESEARCH_NUM_THREADS", "4"))` 读取并传给 `n_jobs`/`thread_count`），并透传本机 NVIDIA GPU。使用 PyTorch 或 GPU 加速时注意控制显存占用与 batch size，训练结束后及时释放显存。
- 正式评估执行 **分层 5 折交叉验证（Stratified 5-Fold CV）**，每折约 47,505 行训练、11,876 行验证，默认硬超时 600 秒。
- 沙箱提供只读的 `check_solution.py`：写完 `workspace/solution.py` 与 `workspace/hypothesis.json` 后运行 `python check_solution.py`（每轮最多 2–3 次快筛），它会校验接口、1D/2D 输出格式、`hypothesis.json` 结构，并在隔离的 Fold-0 开发切片上输出 QWK、`overfit_gap`、高权重误差切片与耗时，帮助及早筛掉弱改动或超时风险。

## 本地准备与最终测试

- 合成数据：`uv run python tasks/prudential_life/prepare_data.py --synthetic`
- 正式数据：将 Kaggle 官方 `train.csv` 和 `test.csv` 放入 `data/prudential/raw/`，运行 `uv run python tasks/prudential_life/prepare_data.py`
- 最终测试：`uv run python scripts/final_test.py runs/<exp_id>`（或加 `--ensemble` 导出多分支融合/Stacking 提交）
