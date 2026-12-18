# 任务宪章

目标竞赛为 Amazon.com - Employee Access Challenge（Kaggle，2013），根据员工角色层级、直属经理与目标资源编号预测权限申请是否获批 `ACTION`（二分类：`1` 表示批准，`0` 表示拒绝）。官方指标为 **ROC-AUC**（`ROC_AUC`），越高越好（`maximize`）。

## 数据模式与领域特征

训练集共 32,769 行，官方测试集共 58,921 行，**无缺失值**。输入包含 9 个匿名整数类别列（**均为无序离散 ID，数值大小本身没有连续含义**）：

- `RESOURCE`：目标资源 ID（训练 7,518 个唯一值，测试 4,971 个，测试集未见值占比 `0%`）。
- `MGR_ID`：直属经理 ID（训练 4,243 个，测试 4,689 个，测试集未见值占 `2.76%` 行）。
- `ROLE_ROLLUP_1`、`ROLE_ROLLUP_2`：角色组织层级汇总编码（128 / 177 个唯一值）。
- `ROLE_DEPTNAME`：所属部门编码（449 个唯一值）。
- `ROLE_TITLE`、`ROLE_CODE`：角色头衔与角色代码（在训练集中 **严格一一对应**，各 343 个唯一值；测试集各 351 个）。
- `ROLE_FAMILY_DESC`：角色族细粒度描述编码（训练 2,358 个，测试 2,749 个，测试集未见值占 `2.12%` 行）。
- `ROLE_FAMILY`：角色大类编码（67 个唯一值）。
- **目标分布（`ACTION`）**：仅训练表包含，严重不均衡——正类 `1` 占 **94.21%**（30,872 行），负类 `0` 仅占 **5.79%**（1,897 行）。

正式提交含 58,921 行，列为 `Id,Action`（`Action` 为预测的批准概率或连续排序分数）。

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

训练表含 `ACTION` 与 9 个特征列；验证表与可选测试表只含 9 个特征列（不含 `id`）。`test_df` 为 `None` 时 `test_preds` 必须为 `None`。返回按输入行顺序排列的一维有限浮点 NumPy 数组 `(N,)`，表示 `P(ACTION=1)` 概率或单调一致的连续排序分数（推荐返回 `[0, 1]` 校准概率，便于二层 logit Stacking）。

评估器计分规则：
- 正式评估执行 **分层 5 折交叉验证（Stratified 5-Fold CV）**，汇总 5 折折外预测后计算全局 `ROC_AUC`，同时记录各折均值/标准差与 `overfit_gap`。
- 多分支融合由评估器统一完成，自动对比线性单纯形融合与正则化嵌套 CV Level-2 Ridge Stacking（对 `[0, 1]` 概率同时构建 `p` 与 `logit(p)` 元特征）。
- 遵守防泄漏硬底线：任何目标编码（Target Encoding / Leave-One-Out / K-Fold）、词频/计数统计、奇异值分解或模型拟合都只能在 `train_df` 内完成，禁止读取或泄露 `val_df` / `test_df` 标签，禁止跨折共享拟合状态。注意 `MGR_ID` 与 `ROLE_FAMILY_DESC` 在验证/测试集存在未见类别，编码器必须稳健处理未知值。

## 运行环境与沙箱自检

- 可用核心库：`numpy`、`pandas`、`scipy`、`scikit-learn`、`lightgbm`、`xgboost`、`catboost`、`optuna`、`torch`（CUDA 可用）。
- 多核与 GPU：评估器根据并行度动态分配 CPU 线程（可通过 `int(os.environ.get("AUTORESEARCH_NUM_THREADS", "4"))` 读取并传给 `n_jobs`/`thread_count`），并透传本机 NVIDIA GPU。
- 默认硬超时 300 秒（软超时 150 秒）。该数据集规模较小，高效方案（如稀疏高阶交互 + 线性模型、CatBoost 原生类别组合、Target Encoding + GBDT、Embedding MLP/FM）通常在数秒至数十秒内完成 5 折 CV。
- 沙箱提供只读的 `check_solution.py`：写完 `workspace/solution.py` 与 `workspace/hypothesis.json` 后运行 `python check_solution.py`（每轮最多 2–3 次快筛），它会校验接口、输出格式、`hypothesis.json` 结构，并在隔离的开发切片（folds 1..3 → fold 4）上输出 `ROC_AUC`、未见 `MGR_ID` 与长尾频率切片表现及耗时。

## 本地准备与最终测试

- 合成数据：`uv run python tasks/amazon_employee_access/prepare_data.py --synthetic`
- 正式数据：将 Kaggle 官方 `train.csv` 和 `test.csv` 放入 `data/amazon/raw/`，运行 `uv run python tasks/amazon_employee_access/prepare_data.py`
- 最终测试：`uv run python scripts/final_test.py runs/<exp_id>`（或加 `--ensemble` 导出多分支融合/Stacking 提交）
