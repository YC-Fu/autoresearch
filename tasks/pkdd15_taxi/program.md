# 任务宪章

目标竞赛为 ECML/PKDD 15: Taxi Trip Time Prediction (II)，使用葡萄牙波尔图的出租车轨迹。官方指标为 `RMSLE = sqrt(mean((log1p(y_pred) - log1p(y_true))**2))`，越低越好。Private LB 第 1 名 `0.29083` 是研究目标。历史验证分数与榜单分数对应不同样本。

原始字段为 `TRIP_ID, CALL_TYPE, ORIGIN_CALL, ORIGIN_STAND, TAXI_ID, TIMESTAMP, DAY_TYPE, MISSING_DATA, POLYLINE`。GPS 以 15 秒间隔采样，完整行程的 `TRAVEL_TIME = (len(POLYLINE) - 1) * 15` 秒。验证和测试输入只包含快照时刻可见的轨迹前缀。物理上 `TRAVEL_TIME >= elapsed_time`，其中 `elapsed_time = (len(POLYLINE) - 1) * 15` 按前缀计算。正式提交含 320 行，列为 `TRIP_ID,TRAVEL_TIME`。

在 `workspace/solution.py` 实现以下接口。

```python
def fit_and_predict(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    ...
```

训练表含 `TRAVEL_TIME`。验证表与可选测试表只有可用输入字段。按各输入表的行顺序返回一维 NumPy 数组 `(val_preds, test_preds)`，单位为秒，长度与对应输入表一致，所有值必须有限且非负。`test_df` 为 `None` 时 `test_preds` 必须为 `None`。评估器也会使用训练轨迹的截断前缀作为可选测试输入，测量训练拟合误差。

遵守竞赛规则和数据使用条款。只从训练表拟合模型和特征统计，只在预测阶段使用验证及测试特征。禁止访问验证或测试标签、修改评估层、利用样本标识推断标签、跨折共享拟合状态，或用最终测试结果调参。

## 本地运行与数据

在仓库根目录运行 `uv run python tasks/pkdd15_taxi/prepare_data.py --synthetic`，可生成五折合成验证数据、沙箱样本和独立保留集。沙箱样本为 `data_sample/train.pkl` 和 `data_sample/val.pkl`。合成分数可用于验证流程。

从 [Kaggle 比赛页](https://www.kaggle.com/competitions/pkdd-15-taxi-trip-time-prediction-ii) 获取正式数据。将训练轨迹保存为 `data/raw/train.csv`，将可选的官方快照保存为 `data/raw/test.csv`。不带 `--synthetic` 运行准备脚本即可使用正式数据。脚本构造五个来自不同历史周的快照。提供官方输入时，脚本按每组的最后观测点估计当地快照时刻，并匹配星期和时刻。准备数据和沙箱样本可通过 `--prepared-dir` 和 `--sample-dir` 分开存放，运行引擎时传入相同的路径。

`uv run python scripts/final_test.py runs/<exp_id>` 评估已完成实验的优胜程序。`--private-dir` 指向独立保留集时，该目录须提供 `test.pkl` 和 `targets.npy`。没有保留集且使用正式数据时，任务读取 `--raw-dir` 下的 `test.csv`，校验 320 行并按原顺序生成 `final_eval/submission.csv`。有保留集标签时，`final_eval/metrics.json` 中的 `primary_metric` 为保留集 RMSLE。
