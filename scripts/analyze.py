"""Export Simplified Chinese campaign charts from the v5 experiment ledger."""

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
COLORS = {
    "win": "#158169",
    "dead_end": "#c05a46",
    "stage1_pruned": "#976d27",
    "failed": "#5c526f",
}
LABELS = {
    "win": "保留",
    "dead_end": "回退",
    "stage1_pruned": "首轮剪枝",
    "failed": "失败",
}


def _job_outcome(job: dict, ledger_by_job: dict[int, dict]) -> str:
    status = str(job.get("status") or "")
    if status == "stage1_pruned":
        return "stage1_pruned"
    if status in {"evaluation_failed", "smoke_failed"}:
        return "failed"
    ledger = ledger_by_job.get(int(job["id"]))
    if ledger is not None:
        return "win" if ledger.get("outcome") == "win" else "dead_end"
    result_raw = job.get("result")
    if isinstance(result_raw, str) and result_raw:
        try:
            outcome = json.loads(result_raw).get("ledger_outcome")
            if outcome in {"win", "dead_end"}:
                return str(outcome)
        except json.JSONDecodeError:
            pass
    return "win" if job.get("accepted") else "dead_end"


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
        advisories = [dict(row) for row in conn.execute("SELECT * FROM advisories ORDER BY id")]
        has_ledger = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='branch_ledger'"
        ).fetchone() is not None
        ledger_by_job = (
            {int(r["job_id"]): dict(r) for r in conn.execute("SELECT job_id, outcome, reason FROM branch_ledger")}
            if has_ledger
            else {}
        )
        prog_archived_by_job = {
            int(r["job_id"]): bool(r["accepted"])
            for r in conn.execute("SELECT job_id, accepted FROM programs WHERE job_id IS NOT NULL")
        }
    direction = Direction(metadata["direction"])
    archived_metrics = []
    for job in jobs:
        job["plot_group"] = _job_outcome(job, ledger_by_job)
        result_obj = json.loads(job["result"]) if job.get("result") else {}
        is_archived = prog_archived_by_job.get(int(job["id"]), bool(job.get("accepted")))
        metric = result_obj.get("primary_metric") if is_archived else None
        archived_metrics.append(float(metric) if metric is not None else direction.sign * np.inf)
    accumulate = np.minimum.accumulate if direction is Direction.MINIMIZE else np.maximum.accumulate
    return {
        "run": run,
        "jobs": jobs,
        "advisories": advisories,
        "metadata": metadata,
        "best": accumulate([baseline, *archived_metrics]),
    }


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
    advisories = primary["advisories"]
    output = runs[0] / "analysis"
    output.mkdir(parents=True, exist_ok=True)

    fig, ax = figure("最佳验证分数", "已完成评估数", f"验证 {metric_name}")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.step(range(len(primary["best"])), primary["best"], where="post", color="#26648d", linewidth=2)
    save(fig, output, "best_metric")

    branch_names: list[str] = []
    for job in jobs:
        b = str(job["branch"] or "track-1")
        if b not in branch_names:
            branch_names.append(b)
    branch_idx = {b: idx + 1 for idx, b in enumerate(branch_names)}
    fig, ax = figure("分枝演化与候选结果", "评估完成顺序", "分枝编号")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    groups = {name: [] for name in ("win", "dead_end", "stage1_pruned", "failed")}
    for job in jobs:
        groups[job["plot_group"]].append((job["finished_order"], branch_idx[str(job["branch"] or "track-1")]))
    for key, points in groups.items():
        if points:
            x, y = zip(*points, strict=True)
            ax.scatter(x, y, label=LABELS[key], color=COLORS[key], marker="o")
    if branch_names:
        ax.set_yticks(range(1, len(branch_names) + 1), branch_names)
        ax.legend()
    save(fig, output, "branch_evolution")

    agent_cost = sum(float(job["cost_usd"] or 0.0) for job in jobs)
    advisor_cost = sum(float(adv["cost_usd"] or 0.0) for adv in advisories)
    agent_in = sum(int(job["input_tokens"] or 0) for job in jobs)
    agent_out = sum(int(job["output_tokens"] or 0) for job in jobs)
    advisor_in = sum(int(adv["input_tokens"] or 0) for adv in advisories)
    advisor_out = sum(int(adv["output_tokens"] or 0) for adv in advisories)
    total_tokens = agent_in + agent_out + advisor_in + advisor_out
    billable = [*jobs, *advisories]
    all_simulated = bool(billable and all(item["simulated"] for item in billable))

    if agent_cost + advisor_cost <= 1e-12 and total_tokens > 0:
        fig, ax = figure("模型档位 Token 数", "模型档位", "Token 数（k）")
        roles = ["Research Agent", "Milestone Advisor"]
        in_k = [agent_in / 1000.0, advisor_in / 1000.0]
        out_k = [agent_out / 1000.0, advisor_out / 1000.0]
        ax.bar(roles, in_k, width=0.45, label="Input Token", color="#26648d")
        ax.bar(roles, out_k, width=0.45, bottom=in_k, label="Output Token", color="#158169")
        for idx, (ik, ok) in enumerate(zip(in_k, out_k, strict=True)):
            ax.text(idx, ik + ok, f"{ik + ok:.1f}k", ha="center", va="bottom", fontsize=9)
        ax.legend()
    else:
        fig, ax = figure("模型档位成本", "模型档位", "成本（美元）")
        ax.bar(["Research Agent", "Milestone Advisor"], [agent_cost, advisor_cost], width=0.45, color=["#26648d", "#158169"])
        if all_simulated:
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
    lines = [
        "# 实验分析",
        "",
        f"任务 `{metadata['task']}` 的验证指标为 {metric_name}（{direction_label}）。",
        "",
        f"| 编号 | 实验 | 评估数 | 胜出数 | 顾问调用 | 基线 {metric_column} | 最佳 {metric_column} | Token（入/出） | 成本（美元） |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for index, item in enumerate(campaigns, start=1):
        costs = sum(float(job["cost_usd"] or 0.0) for job in item["jobs"]) + sum(
            float(adv["cost_usd"] or 0.0) for adv in item["advisories"]
        )
        in_tok = sum(int(job["input_tokens"] or 0) for job in item["jobs"]) + sum(
            int(adv["input_tokens"] or 0) for adv in item["advisories"]
        )
        out_tok = sum(int(job["output_tokens"] or 0) for job in item["jobs"]) + sum(
            int(adv["output_tokens"] or 0) for adv in item["advisories"]
        )
        wins = sum(1 for job in item["jobs"] if job["plot_group"] == "win")
        run_name = item["run"].name.replace("|", "\\|")
        sim = any(row["simulated"] for row in (*item["jobs"], *item["advisories"]))
        cost_cell = "未返回" if (costs <= 1e-12 and (in_tok + out_tok) > 0 and not sim) else f"{costs:.6f}"
        lines.append(
            f"| {index} | {run_name} | {len(item['jobs'])} | {wins} | {len(item['advisories'])} | "
            f"{item['best'][0]:.6f} | {item['best'][-1]:.6f} | {in_tok:,} / {out_tok:,} | {cost_cell} |"
        )
    if any(item["simulated"] for camp in campaigns for item in (*camp["jobs"], *camp["advisories"])):
        lines.extend(["", "Mock 提案与顾问的 token 与成本为模拟值。"])
    lines.extend([
        "",
        "![最佳验证分数](best_metric.png)",
        "",
        "![分枝演化与候选结果](branch_evolution.png)",
        "",
        "![模型档位成本](model_cost.png)",
    ])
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
