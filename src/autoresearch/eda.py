"""Step 0: Fixed read-only initialization EDA (0 LLM calls)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from autoresearch.metrics import Direction
from autoresearch.task import Task


def _slice_metric_key(entry: dict) -> str | None:
    for key, value in entry.items():
        if key in {"count", "pred_count", "exact_acc", "mean_pred", "delta_vs_parent", "mae_delta_vs_parent"}:
            continue
        if isinstance(value, (int, float)):
            return key
    return None


def _slice_direction(metric_key: str, task_direction: Direction) -> Direction:
    if metric_key in {"mae", "rmse", "rmsle", "mse", "logloss"}:
        return Direction.MINIMIZE
    return task_direction


def _rank_baseline_slices(baseline_diag: dict, direction: Direction, *, limit: int = 10) -> list[dict]:
    slices = baseline_diag.get("slices")
    overall = baseline_diag.get("primary_metric")
    if not isinstance(slices, dict):
        return []
    rows: list[dict] = []
    for group, buckets in slices.items():
        if not isinstance(buckets, dict):
            continue
        total = sum(int(b.get("count") or 0) for b in buckets.values() if isinstance(b, dict))
        for name, entry in buckets.items():
            if not isinstance(entry, dict):
                continue
            mkey = _slice_metric_key(entry)
            if mkey is None or not isinstance(entry.get(mkey), (int, float)):
                continue
            count = int(entry.get("count") or 0)
            if count <= 0:
                continue
            share = count / total if total > 0 else 0.0
            val = float(entry[mkey])
            sdir = _slice_direction(mkey, direction)
            if isinstance(overall, (int, float)) and sdir is direction and mkey != "mae":
                gap = max(0.0, sdir.sign * (val - float(overall)))
                impact = gap * share
            else:
                gap = val if sdir is Direction.MINIMIZE else max(0.0, 1.0 - val)
                impact = gap * share
            rows.append({
                "slice": f"{group}/{name}",
                "metric": mkey,
                "value": round(val, 5),
                "count": count,
                "share": round(share, 4),
                "impact": round(impact, 6),
            })
    substantial = [r for r in rows if not (r["count"] < 50 and r["share"] < 0.03)]
    selected = substantial if substantial else rows
    selected.sort(key=lambda r: (-r["impact"], -r["share"], r["slice"]))
    return selected[:limit]


def _infer_target_column(df: pd.DataFrame, data: Any) -> str | None:
    if hasattr(data, "target_column") and isinstance(data.target_column, str):
        if data.target_column in df.columns:
            return data.target_column
    folds = getattr(data, "folds", None)
    if folds and len(folds) > 0 and isinstance(folds[0][0], pd.DataFrame):
        val_cols = set(folds[0][0].columns)
        diff = [col for col in df.columns if col not in val_cols]
        if len(diff) == 1:
            return diff[0]
    for candidate in ("Response", "TRAVEL_TIME", "target", "label", "y"):
        if candidate in df.columns:
            return candidate
    return None


def _top_correlations(df: pd.DataFrame, target_col: str, *, limit: int = 15) -> list[tuple[str, float]]:
    y = pd.to_numeric(df[target_col], errors="coerce").to_numpy(dtype=np.float64)
    valid_y = np.isfinite(y)
    if valid_y.sum() < 10:
        return []
    sample_idx = np.arange(len(df))
    if len(df) > 100_000:
        rng = np.random.default_rng(42)
        sample_idx = rng.choice(len(df), size=100_000, replace=False)
    sub = df.iloc[sample_idx]
    y_sub = pd.to_numeric(sub[target_col], errors="coerce").to_numpy(dtype=np.float64)

    results: list[tuple[str, float]] = []
    for col in sub.columns:
        if col == target_col or col.lower() in {"id", "trip_id"}:
            continue
        series = sub[col]
        if not pd.api.types.is_numeric_dtype(series):
            continue
        x = series.to_numpy(dtype=np.float64)
        mask = np.isfinite(x) & np.isfinite(y_sub)
        if mask.sum() < 20:
            continue
        xm = x[mask]
        ym = y_sub[mask]
        xc = xm - xm.mean()
        yc = ym - ym.mean()
        denom = float(np.linalg.norm(xc) * np.linalg.norm(yc))
        if denom <= 1e-12:
            continue
        corr = float(np.dot(xc, yc) / denom)
        if np.isfinite(corr):
            results.append((str(col), corr))
    results.sort(key=lambda item: -abs(item[1]))
    return results[:limit]


def build_generic_eda(
    task: Task,
    data: Any,
    baseline_diag: dict,
    *,
    include_baseline_slices: bool = True,
) -> str:
    """Task-agnostic initialization EDA (0 LLM calls) using only training data and baseline diagnostics."""
    lines: list[str] = [
        f"# Initialization EDA Report — `{task.name}`",
        "",
        f"- Primary metric: `{task.metric_name}` ({task.direction.value})",
    ]
    if "primary_metric" in baseline_diag:
        lines.append(
            f"- Baseline P1 `{task.metric_name}`: `{float(baseline_diag['primary_metric']):.5f}`"
        )

    folds = getattr(data, "folds", None)
    if folds:
        fold_sizes = [len(t) for _, t in folds]
        lines.append(f"- Validation folds: `{len(folds)}` (sizes: `{fold_sizes}`, total OOF rows: `{sum(fold_sizes)}`)")

    df: pd.DataFrame | None = None
    if hasattr(data, "corpus"):
        try:
            corpus = data.corpus
            if isinstance(corpus, pd.DataFrame):
                df = corpus
        except Exception:
            df = None

    if df is not None and not df.empty:
        target_col = _infer_target_column(df, data)
        feature_cols = [c for c in df.columns if c != target_col]
        n_rows = len(df)
        n_num = sum(1 for c in feature_cols if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]))
        n_bool = sum(1 for c in feature_cols if pd.api.types.is_bool_dtype(df[c]))
        n_binary = sum(
            1 for c in feature_cols
            if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
            and df[c].nunique(dropna=True) <= 2
        )
        n_obj = len(feature_cols) - n_num - n_bool
        lines.extend([
            "",
            "## Dataset Overview",
            f"- Training rows: `{n_rows:,}` | Features: `{len(feature_cols)}` | Target: `{target_col or 'unknown'}`",
            f"- Column types: numeric=`{n_num}` (of which binary=`{n_binary}`), bool=`{n_bool}`, object/categorical=`{n_obj}`",
        ])

        # Missing value profile
        na_counts = df[feature_cols].isna().sum()
        missing = [(col, int(cnt), cnt / n_rows) for col, cnt in na_counts.items() if cnt > 0]
        missing.sort(key=lambda item: (-item[2], item[0]))
        lines.extend(["", "## Missing Values"])
        if not missing:
            lines.append("- No missing values in feature columns.")
        else:
            lines.append(f"- `{len(missing)}` column(s) contain missing values:")
            lines.append("| Column | Missing Count | Missing Rate |")
            lines.append("| --- | ---: | ---: |")
            for col, cnt, rate in missing[:25]:
                lines.append(f"| `{col}` | {cnt:,} | {rate:.2%} |")
            if len(missing) > 25:
                lines.append(f"- ... and {len(missing) - 25} more columns with missing values.")

        # Target distribution
        if target_col is not None:
            target = df[target_col]
            lines.extend(["", f"## Target Distribution (`{target_col}`)"])
            n_unique = int(target.nunique(dropna=True))
            if n_unique <= 20:
                vc = target.value_counts().sort_index()
                lines.append("| Value | Count | Share |")
                lines.append("| --- | ---: | ---: |")
                for val, cnt in vc.items():
                    lines.append(f"| `{val}` | {int(cnt):,} | {cnt / n_rows:.2%} |")
                if len(vc) >= 2 and vc.min() > 0:
                    lines.append(f"- Imbalance ratio (max/min class): `{vc.max() / vc.min():.2f}x`")
            else:
                vals = pd.to_numeric(target, errors="coerce").dropna().to_numpy(dtype=np.float64)
                qs = np.quantile(vals, [0.01, 0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
                lines.append(
                    f"- mean=`{vals.mean():.2f}`, std=`{vals.std():.2f}`, min=`{vals.min():.2f}`, max=`{vals.max():.2f}`"
                )
                lines.append(
                    "- quantiles (p01/p05/p25/p50/p75/p90/p95/p99): "
                    + " / ".join(f"{q:.1f}" for q in qs)
                )
                if (vals >= 0).all():
                    lv = np.log1p(vals)
                    lines.append(f"- `log1p({target_col})`: mean=`{lv.mean():.4f}`, std=`{lv.std():.4f}`")

            corrs = _top_correlations(df, target_col, limit=15)
            lines.extend(["", "## Top Features Correlated with Target (Linear Pearson)"])
            if corrs:
                lines.append("| Feature | Pearson r |")
                lines.append("| --- | ---: |")
                for col, r in corrs:
                    lines.append(f"| `{col}` | {r:+.4f} |")
            else:
                lines.append("- No numeric features with non-zero correlation.")
    else:
        targets = None
        if hasattr(data, "targets") and callable(data.targets):
            try:
                targets = np.asarray(data.targets(), dtype=np.float64)
            except Exception:
                targets = None
        elif isinstance(data, np.ndarray):
            targets = data.astype(np.float64)
        if targets is not None and targets.size > 0:
            lines.extend([
                "",
                "## Target Summary",
                f"- Rows: `{targets.size:,}`, mean=`{targets.mean():.4f}`, std=`{targets.std():.4f}`, "
                f"min=`{targets.min():.4f}`, max=`{targets.max():.4f}`",
            ])

    if include_baseline_slices:
        top_slices = _rank_baseline_slices(baseline_diag, task.direction, limit=10)
        if top_slices:
            lines.extend([
                "",
                "## Baseline High-Weight Error Slice Profile (P1)",
                "| Slice | Metric | Value | Count | Share | Weighted Impact |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ])
            for row in top_slices:
                lines.append(
                    f"| `{row['slice']}` | `{row['metric']}` | {row['value']:.5f} | "
                    f"{row['count']:,} | {row['share']:.2%} | {row['impact']:.5f} |"
                )
    return "\n".join(lines).strip() + "\n"


def strip_baseline_slices_section(eda_markdown: str) -> str:
    """Remove the Baseline High-Weight Error Slice Profile section for --no-feedback sandboxes."""
    marker = "## Baseline High-Weight Error Slice Profile"
    idx = eda_markdown.find(marker)
    if idx == -1:
        return eda_markdown
    rest = eda_markdown[idx + len(marker):]
    next_heading = rest.find("\n## ")
    if next_heading == -1:
        return eda_markdown[:idx].rstrip() + "\n"
    return (eda_markdown[:idx].rstrip() + "\n\n" + rest[next_heading + 1:].lstrip()).rstrip() + "\n"


def generate_eda_report(
    task: Task,
    data: Any,
    baseline_diag: dict,
    output_path: Path,
    *,
    include_baseline_slices: bool = True,
) -> str:
    """Generate and persist runs/<exp_id>/eda_report.md (0 LLM calls)."""
    base_md = build_generic_eda(task, data, baseline_diag, include_baseline_slices=include_baseline_slices)
    if task.generate_eda is not None:
        supplement = str(task.generate_eda(data, baseline_diag) or "").strip()
        if supplement:
            if supplement.startswith("# "):
                report = supplement + "\n"
            else:
                report = base_md.rstrip() + "\n\n" + supplement + "\n"
        else:
            report = base_md
    else:
        report = base_md
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".md.tmp")
    tmp.write_text(report, encoding="utf-8")
    tmp.replace(output_path)
    return report
