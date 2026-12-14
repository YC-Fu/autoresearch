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

训练表含 `Response`，验证表与可选测试表只含输入字段。按输入行顺序返回一维有限数值 NumPy 数组 `(val_preds, test_preds)`，`test_df` 为 `None` 时 `test_preds` 必须为 `None`。

评估器计分规则：
- **必须输出连续风险潜分数（不要在 `fit_and_predict()` 内提前取整或离散化为整数 `1..8`）**：推荐返回接近 `[1, 8]` 尺度的连续回归预测或有序期望值 $\sum_{k=1}^8 k \cdot p_k$。保留连续输出能为多分支连续融合（Blending/Ensembling）保留排序与置信度信息。
- **外部嵌套 CV 阈值优化由评估器统一完成**：评估器收集 5 折连续折外预测后，对每一折仅用其余 4 折拟合 7 个最优 QWK 切分阈值并在该折无泄漏计分（取外部嵌套 CV 阈值与默认四舍五入中的较高者）；最终单模导出与多分支融合也会统一在 5 折 CV Bagging 连续分数（或加权融合后的连续分数）上应用无泄漏 OOF 阈值映射得到整数 `1..8`。因此候选脚本应将算力集中在更强的特征表示、损失函数、正则化与异构模型族上，无需在脚本内部手写 7 阈值坐标上升或离散化。
- 跨分支互补性与残差基于连续预测计算；注意单纯依赖 MSE 回归时关注尾部样本排序与异常值鲁棒性（如 Huber / L1 / Tweedie / 有序累计二分类期望 / Soft-QWK 连续目标），同时控制 `overfit_gap`（评估目标函数会对过高的训练-验证过拟合差值施加惩罚）。

遵守竞赛规则与防泄漏原则：只从 `train_df` 拟合编码器、模型与阈值（包含任何内部 K-fold 阈值校准），禁止访问验证/测试标签、使用 `Id` 推断标签、跨折共享拟合状态，或用最终测试结果调参。

## 运行环境与沙箱自检

- 可用核心库：`numpy`、`pandas`、`scipy`（含 `scipy.optimize`）、`scikit-learn`、`lightgbm`、`xgboost`。
- 正式评估在单线程环境（`OMP_NUM_THREADS=1`）下执行 **分层 5 折交叉验证（Stratified 5-Fold CV）**：每折约 47,505 行训练、11,876 行验证，总限时默认 300 秒（单折平均约 60 秒）。请根据单核预算合理控制树模型数量与内部阈值校准开销。
- 沙箱提供只读的 `check_solution.py`：写完 `workspace/solution.py` 与 `workspace/hypothesis.json` 后运行 `python check_solution.py`，它会校验接口、`test_df=None`、`hypothesis.json` 格式，并在 4,000 行训练 / 1,000 行验证的本地开发切片（`data_sample/dev_*`）上输出 dev QWK、RMSE、分组切片与类别分布，帮助及早发现编码错误、常数退化或超时风险。不要自行编写完整 CV 或扫参脚本。

## 本地准备与最终测试

- 合成数据：`uv run python tasks/prudential_life/prepare_data.py --synthetic`
- 正式数据：将 Kaggle 官方 `train.csv` 和 `test.csv` 放入 `data/prudential/raw/`，运行 `uv run python tasks/prudential_life/prepare_data.py`
- 最终测试：`uv run python scripts/final_test.py runs/<exp_id>`（或加 `--ensemble` 导出多分支融合提交）
