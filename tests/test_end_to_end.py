import json
from dataclasses import replace

import pandas as pd
import pytest
from PIL import Image

from autoresearch.config import ROOT, load_config
from autoresearch.db import Store
from autoresearch.main import run_campaign
from harness.prepare_data import elapsed_time
from scripts.analyze import analyze
from scripts.final_test import final_test


def test_mock_campaigns_and_exports(tmp_path, prepared):
    data, sample, private = prepared
    runs = []
    for preset, crashes in [("default", ()), ("parallel", (3,))]:
        config = load_config(ROOT / f"configs/{preset}.yaml", tmp_path / ".env")
        config = replace(config, search=replace(config.search, max_evaluations=3, reset_every=2, prune_every=2),
                         execution=replace(config.execution, prepared_dir=str(data), sample_dir=str(sample)))
        run = tmp_path / preset
        summary = run_campaign(config, run, crash_rounds=crashes)
        assert summary["completed"] == 3
        assert summary["winner_rmsle"] <= summary["baseline_rmsle"]
        assert run_campaign(config, run, crash_rounds=crashes) == summary
        store = Store(run / "state.db")
        with store.connection() as conn:
            jobs = list(conn.execute("SELECT * FROM jobs ORDER BY id"))
            assert all(job["state"] == "done" and job["cost_usd"] > 0 for job in jobs)
            assert {job["status"] for job in jobs} >= {"evaluated", "stage1_pruned"}
            assert conn.execute("SELECT COUNT(*) FROM events WHERE kind='claimed'").fetchone()[0] == 3
            assert conn.execute("SELECT COUNT(*) FROM events WHERE kind='island_reset'").fetchone()[0] == 1
            if crashes:
                assert jobs[-1]["status"] == "smoke_failed"
                assert "Scripted mock candidate crash" in json.loads(jobs[-1]["result"])["error"]
        assert (run / "proposals/1/proposal.diff").stat().st_size > 0
        assert not list((run / "scratch").iterdir())
        runs.append(run)

    final = final_test(runs[0], tmp_path / "raw", private)
    submission_path = runs[0] / "final_eval/submission.csv"
    submission = pd.read_csv(submission_path)
    test = pd.read_pickle(private / "test.pkl")
    assert final["rows"] == len(test) and final["rmsle"] > 0
    assert list(submission.columns) == ["TRIP_ID", "TRAVEL_TIME"]
    assert submission["TRIP_ID"].tolist() == test["TRIP_ID"].tolist()
    assert (submission["TRAVEL_TIME"] >= elapsed_time(test)).all()
    assert (runs[0] / "final_eval/metrics.json").is_file()

    output = analyze(runs)
    for name in ("best_rmsle", "island_evolution", "model_cost", "ablation_comparison"):
        path = output / f"{name}.png"
        assert path.stat().st_size > 1000
        with Image.open(path) as image:
            image.verify()
    assert "实验分析" in (output / "summary.md").read_text()

    manifest = runs[0] / "manifest.json"
    frozen = json.loads(manifest.read_text())
    frozen["harness_hashes"]["evaluate.py"] = "tampered"
    manifest.write_text(json.dumps(frozen))
    with pytest.raises(ValueError, match="integrity check failed"):
        final_test(runs[0], tmp_path / "raw", private)
