# 任务宪章

目标竞赛为 ECML/PKDD 15: Taxi Trip Time Prediction (II)，使用葡萄牙波尔图的出租车 GPS 轨迹。官方指标为 `RMSLE = sqrt(mean((log1p(y_pred) - log1p(y_true))**2))`，越低越好。Private LB 第 1 名 `0.52528` 是长期参考目标；本地五折验证分数与榜单分数对应不同历史样本。

## 数据模式与物理边界

原始字段为 `TRIP_ID, CALL_TYPE, ORIGIN_CALL, ORIGIN_STAND, TAXI_ID, TIMESTAMP, DAY_TYPE, MISSING_DATA, POLYLINE`：

- `CALL_TYPE`：叫车方式，严格对应来源字段：
  - `'A'`：中心电话叫车，对应 `ORIGIN_CALL`（客户电话 ID，可空），`ORIGIN_STAND` 为空；
  - `'B'`：出租车站点上车，对应 `ORIGIN_STAND`（波尔图 63 个站点 ID，1–63），`ORIGIN_CALL` 为空；
  - `'C'`：路边扬招，`ORIGIN_CALL` 与 `ORIGIN_STAND` 均为空。
- `POLYLINE`：`np.ndarray`，形状 `(L, 2)`，坐标顺序为 **`[longitude, latitude]`**（WGS84，波尔图市中心约 `(-8.6108, 41.1496)`），每 15 秒采样一个点。
- `TIMESTAMP`：行程出发的 Unix 秒级时间戳（UTC），当地时区为 `Europe/Lisbon`（含夏令时）。
- `TRAVEL_TIME`：仅训练表包含，完整行程耗时 `TRAVEL_TIME = (len(POLYLINE) - 1) * 15` 秒。
- **快照物理机制**：验证与测试样本均在固定时刻对正在行驶中的出租车截断，只包含当时可见的轨迹前缀。物理上必有 `TRAVEL_TIME >= elapsed_time`，其中 `elapsed_time = max(0, len(POLYLINE) - 1) * 15`。此外，在固定时刻截获的在途行程具有**长度偏倚（length-biased sampling）**——耗时越长的行程在快照时刻仍在途的概率越高。

正式提交含 320 行，列为 `TRIP_ID,TRAVEL_TIME`。

## 候选程序接口

在 `workspace/solution.py` 实现以下接口：

```python
def fit_and_predict(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    ...
```

训练表含 `TRAVEL_TIME`（完整历史语料约 170 万行）。验证表与可选测试表只含输入字段。按各输入表的行顺序返回一维 NumPy 数组 `(val_preds, test_preds)`，单位为秒，长度与对应输入表一致，所有值必须有限且非负。`test_df` 为 `None` 时 `test_preds` 必须为 `None`。评估器也会使用按快照长度偏倚抽样的训练前缀作为可选测试输入，测量训练拟合误差。

遵守防泄漏硬底线：只从训练表拟合模型和特征统计，只在预测阶段使用验证及测试特征。禁止访问验证或测试标签、修改评估层、利用样本标识推断标签、跨折共享拟合状态，或用最终测试结果调参。

## 运行环境与沙箱自检

- 可用核心库：`numpy`、`pandas`、`scipy`（含 `scipy.spatial.cKDTree`）、`scikit-learn`、`lightgbm`、`xgboost`、`catboost`、`optuna`、`torch`（CUDA 可用）。
- 多核与 GPU：评估器根据并行度动态分配 CPU 线程（可通过 `int(os.environ.get("AUTORESEARCH_NUM_THREADS", "4"))` 读取并传给 `n_jobs`/`thread_count`），并透传本机 NVIDIA GPU。使用 PyTorch 或 GPU 加速时注意控制显存占用与 batch size，训练结束后及时释放显存。
- 正式评估执行 **5 折多季节时间隔离验证（Purged Seasonal 5-Fold CV）**：5 折均匀分布于夏、秋、冬、晚冬与春季（每折覆盖连续 3 周内与官方 `test.csv` 同星期同时刻的 15 个快照，共 75 个快照、约 3,700 行验证样本），每折验证窗口前后各施加 14 天隔离带（embargo），使训练语料覆盖全年四季且杜绝时间泄漏。由于训练表包含验证窗口前后的非连续历史行程，模型不应依赖原始单调 `TIMESTAMP` 漂移或仅按训练集末尾做近因加权。默认硬超时 1,200 秒。多分支融合时评估器会自动对比 log 空间凸组合与正则化嵌套 CV Level-2 Ridge Stacking。
- 沙箱提供只读的 `check_solution.py`：写完 `workspace/solution.py` 与 `workspace/hypothesis.json` 后运行 `python check_solution.py`（每轮最多 2–3 次快筛），它会校验接口、`test_df=None`、`hypothesis.json` 格式，并在与正式 5 折完全隔离的 4 月双周开发切片上输出 RMSLE、误差切片与耗时。

## 本地准备与最终测试

- 合成数据：`uv run python tasks/pkdd15_taxi/prepare_data.py --synthetic`
- 正式数据：将 Kaggle 官方 `train.csv` 和 `test.csv` 放入 `data/raw/`，运行 `uv run python tasks/pkdd15_taxi/prepare_data.py`
- 最终测试：`uv run python scripts/final_test.py runs/<exp_id>`（或加 `--ensemble` 导出多分支融合/Stacking 提交）
