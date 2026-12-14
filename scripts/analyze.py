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

from autoresearch.db import Store, campaign_metadata
from autoresearch.manifest import read_manifest
from autoresearch.metrics import Direction


FONT = Path(__file__).parent / "assets" / "NotoSansSC-Report.ttf"
COLORS = {"keep": "#158169", "revert": "#c05a46", "stage1_pruned": "#976d27",
          "failed": "#5c526f", "island_reset": "#375c96"}
LABELS = {"keep": "保留", "revert": "回退", "stage1_pruned": "首轮剪枝",
          "failed": "失败", "island_reset": "岛屿重置"}


def campaign(run: Path) -> dict:
    if not (run / "state.db").is_file():
        raise FileNotFoundError(run / "state.db")
    manifest = read_manifest(run)
    store = Store(run / "state.db")
    with store.connection() as conn:
        metadata = campaign_metadata(conn)
        if any(manifest[key] != value for key, value in metadata.items()):
            raise ValueError(f"Campaign database metadata differ from the manifest: {run}")
        baseline = conn.execute("SELECT primary_metric FROM programs WHERE job_id IS NULL").fetchone()[0]
        jobs = [dict(row) for row in conn.execute("SELECT * FROM jobs WHERE state='done' ORDER BY finished_order")]
        resets = [dict(row) for row in conn.execute(
            """SELECT jobs.finished_order, events.payload FROM events JOIN jobs ON jobs.id=events.job_id
            WHERE events.kind IN ('island_reset', 'track_pivot') ORDER BY jobs.finished_order"""
        )]
        has_plans = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='plans'"
        ).fetchone() is not None
        plans = [dict(row) for row in conn.execute("SELECT * FROM plans ORDER BY id")] if has_plans else []
    direction = Direction(metadata["direction"])
    accepted = [json.loads(job["result"])["primary_metric"] if job["accepted"] else direction.sign * np.inf
                for job in jobs]
    accumulate = np.minimum.accumulate if direction is Direction.MINIMIZE else np.maximum.accumulate
    return {"run": run, "jobs": jobs, "plans": plans, "resets": resets, "metadata": metadata,
            "best": accumulate([baseline, *accepted])}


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
    with plt.rc_context({"font.family": [font_name, "DejaVu Sans"], "axes.unicode_minus": False}):
        return export(runs)


def export(runs: list[Path]) -> Path:
    campaigns = [campaign(run) for run in runs]
    primary = campaigns[0]
    metadata = primary["metadata"]
    if any(item["metadata"] != metadata for item in campaigns[1:]):
        raise ValueError("Compared runs must use the same task, metric and direction")
    metric_name = metadata["metric_name"]
    jobs = primary["jobs"]
    output = runs[0] / "analysis"
    output.mkdir(parents=True, exist_ok=True)

    fig, ax = figure("最佳验证分数", "已完成评估数", f"验证 {metric_name}")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.step(range(len(primary["best"])), primary["best"], where="post", color="#26648d", linewidth=2)
    save(fig, output, "best_metric")

    is_tree = bool(jobs and "branch" in jobs[0])
    if is_tree:
        branch_names: list[str] = []
        for job in jobs:
            b = str(job["branch"] or "main")
            if b not in branch_names:
                branch_names.append(b)
        branch_idx = {b: idx + 1 for idx, b in enumerate(branch_names)}
        fig, ax = figure("分枝演化与候选结果", "评估完成顺序", "分枝编号")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        groups = {name: [] for name in ("keep", "revert", "stage1_pruned", "failed")}
        for job in jobs:
            status = job["status"]
            group = "keep" if job["accepted"] else "revert"
            if status == "stage1_pruned":
                group = status
            elif status in {"evaluation_failed", "smoke_failed"}:
                group = "failed"
            groups[group].append((job["finished_order"], branch_idx[str(job["branch"] or "main")]))
        for key, points in groups.items():
            if points:
                x, y = zip(*points, strict=True)
                ax.scatter(x, y, label=LABELS[key], color=COLORS[key], marker="o")
        ax.set_yticks(range(1, len(branch_names) + 1), branch_names)
        ax.legend()
        evolution_file = "branch_evolution"
        evolution_title = "分枝演化与候选结果"
    else:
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
        groups["island_reset"] = [
            (row["finished_order"], (json.loads(row["payload"]).get("island", json.loads(row["payload"]).get("track_id", 0))) + 1)
            for row in primary["resets"]
        ]
        for key, points in groups.items():
            if points:
                x, y = zip(*points, strict=True)
                ax.scatter(x, y, label=LABELS[key], color=COLORS[key], marker="x" if key == "island_reset" else "o")
        if jobs:
            ax.set_yticks(range(1, max(job["island"] for job in jobs) + 2))
            ax.legend()
        evolution_file = "island_evolution"
        evolution_title = "岛屿演化与候选结果"
    save(fig, output, evolution_file)

    fig, ax = figure("模型档位成本", "模型档位", "成本（美元）")
    primary_plans = primary["plans"]
    seen_tiers = {job["tier"] for job in jobs if job["tier"]} | {plan["tier"] for plan in primary_plans if plan["tier"]}
    if seen_tiers & {"main", "director"}:
        tier_specs = [("main", "Main 模型", "#26648d"), ("director", "Director 模型", "#158169")]
    else:
        tier_specs = [("flash", "Flash 模型", "#26648d"), ("pro", "Pro 模型", "#158169")]
    costs = [
        sum(job["cost_usd"] for job in jobs if job["tier"] == tier)
        + sum(plan["cost_usd"] for plan in primary_plans if plan["tier"] == tier)
        for tier, _, _ in tier_specs
    ]
    ax.bar([label for _, label, _ in tier_specs], costs, width=0.45, color=[c for _, _, c in tier_specs])
    billable = [*jobs, *primary_plans]
    if billable and all(item["simulated"] for item in billable):
        ax.set_title("模型档位模拟成本")
    save(fig, output, "model_cost")

    if len(campaigns) > 1:
        fig, ax = figure("多组实验与消融对比", "已完成评估数", f"最佳验证 {metric_name}")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        for index, item in enumerate(campaigns, start=1):
            ax.step(range(len(item["best"])), item["best"], where="post", label=f"实验 {index}")
        ax.legend()
        save(fig, output, "ablation_comparison")

    direction_label = "越低越好" if Direction(metadata["direction"]) is Direction.MINIMIZE else "越高越好"
    metric_column = metric_name.replace("|", "\\|")
    lines = ["# 实验分析", "", f"任务 `{metadata['task']}` 的验证指标为 {metric_name}（{direction_label}）。", "",
             f"| 编号 | 实验 | 评估数 | 保留数 | 基线 {metric_column} | 最佳 {metric_column} | 成本（美元） |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for index, item in enumerate(campaigns, start=1):
        costs = sum(job["cost_usd"] for job in item["jobs"]) + sum(plan["cost_usd"] for plan in item["plans"])
        kept = sum(job["accepted"] for job in item["jobs"])
        run_name = item["run"].name.replace("|", "\\|")
        lines.append(f"| {index} | {run_name} | {len(item['jobs'])} | {kept} | "
                     f"{item['best'][0]:.6f} | {item['best'][-1]:.6f} | {costs:.6f} |")
    if any(item["simulated"] for camp in campaigns for item in (*camp["jobs"], *camp["plans"])):
        lines.extend(["", "Mock 提案与规划的 token 与成本为模拟值。"])
    lines.extend(["", "![最佳验证分数](best_metric.png)", "", f"![{evolution_title}]({evolution_file}.png)",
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
