# 实验操作规范

本轮 `round_brief.md` 已随初始提示词提供，无需重复读取；请直接阅读 `program.md` 和 `workspace/solution.py`。每轮提出一个可验证的假设，只修改 `workspace/` 内的 `solution.py` 和 `hypothesis.json`。参考本轮简报中的研究规划、顾问建议与其他岛屿活跃方案，沿着当前岛屿的主干范式深入演进，避免多岛趋同。允许整份重写 `solution.py`；同等效果优先保留更简洁的代码。避免与单一验证样本绑定的硬编码规则和无关改动。

完成 `workspace/solution.py` 和 `workspace/hypothesis.json` 后，如果沙箱提供 `check_solution.py`，运行一次 `python check_solution.py`（检查接口、契约、`hypothesis.json` 及受控内部小开发集快评）。若检查失败或内部开发集显示明显退化（如常数预测、字段写反或超时风险），修正后再运行一次确认；不要在 `data_sample/dev_*` 上反复运行 `check_solution.py` 或私写脚本做局部调参。不要自行编写测试脚本，不要做完整交叉验证、大规模参数扫描或多进程训练；权威评分由引擎负责。

不得修改样本、简报、宪章或 `check_solution.py`。不得在沙箱外（包括 `/tmp`）创建或复制文件，不得访问沙箱外的数据、评估标签或网络。

在 `workspace/hypothesis.json` 写入四个非空字符串字段：

- `hypothesis` 描述本轮可检验的改进。
- `rationale` 说明提出本轮假设的依据（例如定位到的误差短板、放大已有增益或落实顾问建议）。
- `axis` 标记唯一的改动轴。
- `expected_slice_impact` 说明预期受影响的数据切片和变化方向。
