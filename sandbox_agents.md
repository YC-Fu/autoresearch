# 实验操作规范

阅读 `program.md`、`round_brief.md` 和 `workspace/solution.py`。每轮提出一个可验证的假设，只修改 `workspace/` 内的 `solution.py` 和 `hypothesis.json`。如果 `round_brief.md` 指定了当前岛屿的探索方向，优先沿着该方向演进，避免所有岛屿收敛到同一种套路。允许整份重写 `solution.py`；同等效果优先保留更简洁的代码。避免与单一验证样本绑定的硬编码规则和无关改动。

完成 `workspace/solution.py` 和 `workspace/hypothesis.json` 后，如果沙箱提供 `check_solution.py`，运行一次 `python check_solution.py`（检查接口、契约、`hypothesis.json` 及受控内部小开发集快评）。若检查失败或内部开发集显示明显退化（如常数预测、字段写反或超时风险），修正后再运行一次确认。不要自行编写测试脚本，不要做完整交叉验证、大规模参数扫描或多进程训练；权威评分由引擎负责。

不得修改样本、简报、宪章或 `check_solution.py`。不得在沙箱外创建文件，不得访问沙箱外的数据、评估标签或网络。

在 `workspace/hypothesis.json` 写入四个非空字符串字段：

- `hypothesis` 描述本轮可检验的改进。
- `last_round_diagnosis` 记录上轮表现或当前基线的主要局限。
- `axis` 标记唯一的改动轴。
- `expected_slice_impact` 说明预期受影响的数据切片和变化方向。
