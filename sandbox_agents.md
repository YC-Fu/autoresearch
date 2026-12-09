# 实验操作规范

阅读 `program.md`、`round_brief.md` 和 `workspace/solution.py`。每轮提出一个可验证的假设，只修改 `workspace/` 内的 `solution.py` 和 `hypothesis.json`。同等效果优先保留更简单的代码。避免与单一验证样本绑定的规则和无关改动。

使用 `data_sample/` 内的样本，按任务宪章约定的接口做冒烟测试。确认输出符合任务宪章。不得修改样本、简报或宪章，不得访问沙箱外的数据、评估标签或网络。

在 `workspace/hypothesis.json` 写入四个非空字符串字段。

- `hypothesis` 描述本轮可检验的改进。
- `last_round_diagnosis` 记录上轮表现或当前基线的主要局限。
- `axis` 标记唯一的改动轴。
- `expected_slice_impact` 说明预期受影响的数据切片和变化方向。
