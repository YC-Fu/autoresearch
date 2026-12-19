# AutoResearch 实验结果与数据说明

本目录汇总了当前定型版 AutoResearch 架构下全部有效的正式实验数据、逐轮迭代轨迹、顾问决策记录、官方 Kaggle 提交凭证以及最终最佳方案代码。

## 目录结构

| 路径 | 内容与用途 |
| --- | --- |
| [glossary.md](glossary.md) | 概念与术语说明（交叉验证、折数、OOF、Bagging、线性融合、Ridge Stacking、Program 编号、消融开关、Public/Private LB 等）。 |
| [summary.md](summary.md) | 全部 12 组正式实验与 6 组参考对照（Baseline / 单模 / 10 折终测）的完整汇总表、各维度数据结论与客观边界说明。 |
| [experiments.csv](experiments.csv) | 12 组正式实验的机器可读总表（含配置、胜出/失败数、单模与集成 OOF、Public/Private LB、搜索耗时、Token 消耗、集成成员权重）。 |
| [kaggle_submissions.csv](kaggle_submissions.csv) | 全部 18 条官方 Kaggle 提交记录凭证（含 Submission Ref、折数、集成方法与官方榜单分数）。 |
| [trajectories/](trajectories/) | 12 组实验各自的逐轮迭代记录 CSV（每轮分枝、父节点、修改轴、改动摘要、假设、5 折验证分、过拟合差距、胜出/淘汰判定与 Token 开销）。 |
| [advisories/](advisories/) | 4 组代表性实验的里程碑顾问（Milestone Advisor）完整决策与全局经验 JSON。 |
| [best_solutions/](best_solutions/) | 3 个赛题最终最佳集成方案对应的全部成员 `solution.py` 代码及 `metrics.json` 权重文件。 |
