"""Export Simplified Chinese campaign charts from the experiment ledger."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import numpy as np

from autoresearch.db import Store


FONT = Path(__file__).parent / "assets" / "NotoSansSC-Report.ttf"
COLORS = {"keep": "#158169", "revert": "#c05a46", "stage1_pruned": "#976d27",
          "failed": "#5c526f", "island_reset": "#375c96"}
LABELS = {"keep": "保留", "revert": "回退", "stage1_pruned": "首轮剪枝",
          "failed": "失败", "island_reset": "岛屿重置"}


def campaign(run: Path) -> dict:
    if not (run / "state.db").is_file():
        raise FileNotFoundError(run / "state.db")
    store = Store(run / "state.db")
    with store.connection() as conn:
        baseline = conn.execute("SELECT val_rmsle FROM programs WHERE job_id IS NULL").fetchone()[0]
        jobs = [dict(row) for row in conn.execute("SELECT * FROM jobs WHERE state='done' ORDER BY finished_order")]
        resets = [dict(row) for row in conn.execute(
            """SELECT jobs.finished_order, events.payload FROM events JOIN jobs ON jobs.id=events.job_id
            WHERE events.kind='island_reset' ORDER BY jobs.finished_order"""
        )]
    accepted = [json.loads(job["result"])["val_rmsle"] if job["accepted"] else np.inf for job in jobs]
    return {"run": run, "jobs": jobs, "resets": resets, "best": np.minimum.accumulate([baseline, *accepted])}


def figure(title: str, xlabel: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(8.4, 4.6), layout="constrained")
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dde4ed", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def save(fig, output: Path, name: str) -> None:
    fig.savefig(output / f"{name}.png", dpi=160)
    plt.close(fig)


def analyze(runs: list[Path], font: Path = FONT) -> Path:
    font_manager.fontManager.addfont(font)
    font_name = font_manager.FontProperties(fname=font).get_name()
    with plt.rc_context({"font.family": font_name, "axes.unicode_minus": False}):
        return export(runs)


def export(runs: list[Path]) -> Path:
    campaigns = [campaign(run) for run in runs]
    primary = campaigns[0]
    jobs = primary["jobs"]
    output = runs[0] / "analysis"
    output.mkdir(parents=True, exist_ok=True)

    fig, ax = figure("最佳验证误差", "已完成评估数", "验证 RMSLE")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.step(range(len(primary["best"])), primary["best"], where="post", color="#26648d", linewidth=2)
    save(fig, output, "best_rmsle")

    fig, ax = figure("岛屿演化与候选结果", "评估完成顺序", "岛屿编号")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    groups = {name: [] for name in LABELS}
    for job in jobs:
        status = job["status"]
        group = "keep" if job["accepted"] else "revert"
        if status == "stage1_pruned":
            group = status
        elif status in {"evaluation_failed", "smoke_failed"}:
            group = "failed"
        groups[group].append((job["finished_order"], job["island"] + 1))
    groups["island_reset"] = [(row["finished_order"], json.loads(row["payload"])["island"] + 1)
                              for row in primary["resets"]]
    for key, points in groups.items():
        if points:
            x, y = zip(*points, strict=True)
            ax.scatter(x, y, label=LABELS[key], color=COLORS[key], marker="x" if key == "island_reset" else "o")
    if jobs:
        ax.set_yticks(range(1, max(job["island"] for job in jobs) + 2))
        ax.legend()
    save(fig, output, "island_evolution")

    fig, ax = figure("模型档位成本", "模型档位", "成本（美元）")
    costs = [sum(job["cost_usd"] for job in jobs if job["tier"] == tier) for tier in ("fast", "strong")]
    ax.bar(["快速模型", "强模型"], costs, width=0.45, color=["#26648d", "#158169"])
    if jobs and all(job["simulated"] for job in jobs):
        ax.set_title("模型档位模拟成本")
    save(fig, output, "model_cost")

    if len(campaigns) > 1:
        fig, ax = figure("多组实验与消融对比", "已完成评估数", "最佳验证 RMSLE")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        for index, item in enumerate(campaigns, start=1):
            ax.step(range(len(item["best"])), item["best"], where="post", label=f"实验 {index}")
        ax.legend()
        save(fig, output, "ablation_comparison")

    lines = ["# 实验分析", "", "| 编号 | 实验 | 评估数 | 保留数 | 基线 RMSLE | 最佳 RMSLE | 成本（美元） |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for index, item in enumerate(campaigns, start=1):
        costs = sum(job["cost_usd"] for job in item["jobs"])
        kept = sum(job["accepted"] for job in item["jobs"])
        run_name = item["run"].name.replace("|", "\\|")
        lines.append(f"| {index} | {run_name} | {len(item['jobs'])} | {kept} | "
                     f"{item['best'][0]:.6f} | {item['best'][-1]:.6f} | {costs:.6f} |")
    if any(job["simulated"] for item in campaigns for job in item["jobs"]):
        lines.extend(["", "Mock 提案的 token 与成本为模拟值。"])
    lines.extend(["", "![最佳验证误差](best_rmsle.png)", "", "![岛屿演化与候选结果](island_evolution.png)",
                  "", "![模型档位成本](model_cost.png)"])
    if len(campaigns) > 1:
        lines.extend(["", "![多组实验与消融对比](ablation_comparison.png)"])
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--font", type=Path, default=FONT)
    args = parser.parse_args()
    print(analyze(args.runs, args.font))


if __name__ == "__main__":
    main()
