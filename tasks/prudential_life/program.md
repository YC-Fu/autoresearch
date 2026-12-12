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
- 计算 `QWK` 时，评估器对预测值执行 `np.clip(np.rint(preds), 1, 8).astype(int)` 离散化；因此候选程序既可以直接输出离散整数 `1..8`，也可以输出连续分数（或经训练集内部折外验证学得的自定义阈值映射后的离散/连续值）。
- 跨岛互补性与多岛集成残差按 `np.clip(preds, 1.0, 8.0) - y_true` 计算；注意直接用 MSE 回归并默认 `1.5..7.5` 四舍五入会严重收缩预测分布、压扁稀有类（如 `3`、`4`）并拉低 QWK，而在 `train_df` 内部通过折外预测拟合非均匀阈值、有序分类（cumulative binary / ordinal expectations）或 QWK 近似目标函数通常带来大幅提升。

遵守竞赛规则与防泄漏原则：只从 `train_df` 拟合编码器、模型与阈值（包含任何内部 K-fold 阈值校准），禁止访问验证/测试标签、使用 `Id` 推断标签、跨折共享拟合状态，或用最终测试结果调参。

## 运行环境与沙箱自检

- 可用核心库：`numpy`、`pandas`、`scipy`（含 `scipy.optimize`）、`scikit-learn`、`lightgbm`、`xgboost`。
- 正式评估在单线程环境（`OMP_NUM_THREADS=1`）下执行 **分层 5 折交叉验证（Stratified 5-Fold CV）**：每折约 47,505 行训练、11,876 行验证，总限时默认 300 秒（单折平均约 60 秒）。请根据单核预算合理控制树模型数量与内部阈值校准开销。
- 沙箱提供只读的 `check_solution.py`：写完 `workspace/solution.py` 与 `workspace/hypothesis.json` 后运行 `python check_solution.py`，它会校验接口、`test_df=None`、`hypothesis.json` 格式，并在 4,000 行训练 / 1,000 行验证的本地开发切片（`data_sample/dev_*`）上输出 dev QWK、RMSE、分组切片与类别分布，帮助及早发现编码错误、常数退化或超时风险。不要自行编写完整 CV 或扫参脚本。

## 本地准备与最终测试

- 合成数据：`uv run python tasks/prudential_life/prepare_data.py --synthetic`
- 正式数据：将 Kaggle 官方 `train.csv` 和 `test.csv` 放入 `data/prudential/raw/`，运行 `uv run python tasks/prudential_life/prepare_data.py`
- 最终测试：`uv run python scripts/final_test.py runs/<exp_id>`（或加 `--ensemble` 导出多岛融合提交）
