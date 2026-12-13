from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from shutil import rmtree

import numpy as np

from autoresearch.metrics import Direction


SCHEMA = """
CREATE TABLE IF NOT EXISTS campaign (
    id INTEGER PRIMARY KEY CHECK (id=1), task TEXT NOT NULL, metric_name TEXT NOT NULL,
    direction TEXT NOT NULL CHECK (direction IN ('minimize', 'maximize'))
);
CREATE TABLE IF NOT EXISTS programs (
    id INTEGER PRIMARY KEY, job_id INTEGER UNIQUE REFERENCES jobs(id),
    island INTEGER, generation INTEGER, parent_id INTEGER REFERENCES programs(id),
    solution_path TEXT NOT NULL, diagnostics_path TEXT, oof_path TEXT,
    primary_metric REAL, mean_metric REAL, fold_std REAL, objective REAL,
    accepted INTEGER NOT NULL, active INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS islands (
    id INTEGER PRIMARY KEY, generation INTEGER NOT NULL DEFAULT 0,
    seed_id INTEGER NOT NULL REFERENCES programs(id), stagnation INTEGER NOT NULL DEFAULT 0,
    last_status TEXT
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, state TEXT NOT NULL,
    island INTEGER, generation INTEGER, parent_id INTEGER REFERENCES programs(id),
    partner_id INTEGER REFERENCES programs(id), tier TEXT, reason TEXT,
    solution_path TEXT, hypothesis TEXT, smoke_error TEXT,
    input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL, simulated INTEGER,
    result TEXT, status TEXT, accepted INTEGER, finished_order INTEGER UNIQUE
);
CREATE INDEX IF NOT EXISTS job_queue ON jobs(state, id);
CREATE TABLE IF NOT EXISTS beliefs (
    job_id INTEGER PRIMARY KEY REFERENCES jobs(id), island INTEGER NOT NULL,
    generation INTEGER NOT NULL, axis TEXT NOT NULL, hypothesis TEXT NOT NULL,
    rationale TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL, accepted INTEGER NOT NULL, delta REAL
);
CREATE TABLE IF NOT EXISTS plans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trigger TEXT NOT NULL,
    at_completed INTEGER NOT NULL,
    tier TEXT NOT NULL,
    model_id TEXT NOT NULL,
    status TEXT NOT NULL,
    plan_json TEXT,
    error TEXT,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    simulated INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY, job_id INTEGER REFERENCES jobs(id), kind TEXT NOT NULL,
    payload TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


@dataclass(frozen=True)
class ComplementMatch:
    program: sqlite3.Row
    weight: float
    gain: float


def event(conn: sqlite3.Connection, kind: str, payload: dict, job_id: int | None = None) -> None:
    conn.execute("INSERT INTO events(job_id, kind, payload) VALUES (?, ?, ?)",
                 (job_id, kind, json.dumps(payload, allow_nan=False)))


class Store:
    def __init__(self, path: Path):
        self.path = path
        self.root = path.parent

    @contextmanager
    def connection(self, *, write: bool = False):
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self, *, task: str, metric_name: str, direction: Direction | str) -> None:
        expected = {"task": task, "metric_name": metric_name, "direction": Direction(direction).value}
        with self.connection() as conn:
            conn.commit()
            conn.execute("PRAGMA journal_mode=WAL").fetchone()
            conn.executescript(SCHEMA)
        with self.connection(write=True) as conn:
            conn.execute("INSERT INTO campaign VALUES (1, :task, :metric_name, :direction) ON CONFLICT DO NOTHING", expected)
            if campaign_metadata(conn) != expected:
                raise ValueError("Campaign database metadata differ from the task contract")

    def metadata(self) -> dict[str, str]:
        with self.connection() as conn:
            return campaign_metadata(conn)

    def recover(self) -> None:
        with self.connection(write=True) as conn:
            abandoned = conn.execute("DELETE FROM jobs WHERE state='preparing' RETURNING id").fetchall()
            conn.execute("UPDATE jobs SET state='pending' WHERE state='running'")
        for row in abandoned:
            proposal = self.root / "proposals" / str(row["id"])
            if proposal.exists():
                rmtree(proposal)

    def register_baseline(self, scores: dict, objective: float, islands: int) -> None:
        with self.connection(write=True) as conn:
            baseline = conn.execute(
                """INSERT INTO programs(solution_path, diagnostics_path, oof_path, primary_metric, mean_metric,
                fold_std, objective, accepted, active) VALUES (?, ?, ?, ?, ?, ?, ?, 1, 1) RETURNING id""",
                ("baseline/solution.py", "baseline/diagnostics.json", "baseline/oof_preds.npy",
                 scores["primary_metric"], scores["mean_metric"], scores["fold_std"], objective),
            ).fetchone()[0]
            conn.executemany("INSERT INTO islands(id, seed_id) VALUES (?, ?)",
                             [(island, baseline) for island in range(islands)])
            event(conn, "baseline", {"program_id": baseline, "primary_metric": scores["primary_metric"]})

    def baseline(self) -> sqlite3.Row | None:
        with self.connection() as conn:
            return conn.execute("SELECT * FROM programs WHERE job_id IS NULL").fetchone()

    def winner(self) -> sqlite3.Row:
        with self.connection() as conn:
            order = Direction(campaign_metadata(conn)["direction"]).sql_order
            row = conn.execute(
                f"SELECT * FROM programs WHERE accepted=1 ORDER BY primary_metric {order}, id LIMIT 1"
            ).fetchone()
            if row is None:
                raise ValueError("No validated program in campaign")
            return row

    def island_champions(self) -> list[sqlite3.Row]:
        with self.connection() as conn:
            order = Direction(campaign_metadata(conn)["direction"]).sql_order
            island_ids = [
                row["island"]
                for row in conn.execute(
                    "SELECT DISTINCT island FROM programs WHERE accepted=1 AND island IS NOT NULL AND oof_path IS NOT NULL ORDER BY island"
                )
            ]
            champions = []
            for island_id in island_ids:
                row = conn.execute(
                    f"""SELECT * FROM programs
                        WHERE accepted=1 AND island=? AND oof_path IS NOT NULL
                        ORDER BY primary_metric {order}, id LIMIT 1""",
                    (island_id,),
                ).fetchone()
                if row is not None:
                    champions.append(row)
            if champions:
                return champions
            return [self.winner()]

    def reserve(self, total: int, pending_limit: int, *, islands: int | None = None,
                stagger_cold_start: bool = False, max_island_lead: int = 0) -> tuple[str, int | None]:
        with self.connection(write=True) as conn:
            count, queued = conn.execute(
                "SELECT COUNT(*), COUNT(*) FILTER (WHERE state IN ('preparing', 'pending')) FROM jobs"
            ).fetchone()
            if count >= total:
                return "exhausted", None
            if queued >= pending_limit:
                return "full", None
            if islands is None:
                job = conn.execute("INSERT INTO jobs(state) VALUES ('preparing') RETURNING id").fetchone()
                return "reserved", job[0]
            island_rows = conn.execute("SELECT id, last_status FROM islands ORDER BY id").fetchall()
            inflight = {
                row["island"]: row["c"]
                for row in conn.execute(
                    """SELECT island, COUNT(*) AS c FROM jobs
                       WHERE state IN ('preparing', 'pending', 'running') AND island IS NOT NULL
                       GROUP BY island"""
                )
            }
            totals = {
                row["island"]: row["c"]
                for row in conn.execute(
                    "SELECT island, COUNT(*) AS c FROM jobs WHERE island IS NOT NULL GROUP BY island"
                )
            }
            cold_idle = [row["id"] for row in island_rows
                         if row["last_status"] is None and inflight.get(row["id"], 0) == 0]
            if cold_idle:
                if stagger_cold_start:
                    cold_preparing = conn.execute(
                        """SELECT COUNT(*) FROM jobs j JOIN islands i ON i.id = j.island
                           WHERE j.state='preparing' AND i.last_status IS NULL"""
                    ).fetchone()[0]
                    if cold_preparing > 0:
                        return "wait", None
                chosen = cold_idle[0]
            else:
                ready_idle = [row["id"] for row in island_rows
                              if row["last_status"] is not None and inflight.get(row["id"], 0) == 0]
                if not ready_idle:
                    return "wait", None
                if max_island_lead > 0 and len(island_rows) > 1:
                    min_total = min(totals.get(row["id"], 0) for row in island_rows)
                    eligible_idle = [
                        idx for idx in ready_idle
                        if totals.get(idx, 0) - min_total < max_island_lead
                    ]
                    if not eligible_idle:
                        return "wait", None
                    chosen = min(eligible_idle, key=lambda idx: (totals.get(idx, 0), idx))
                else:
                    chosen = min(ready_idle, key=lambda idx: (totals.get(idx, 0), idx))
            job = conn.execute(
                "INSERT INTO jobs(state, island) VALUES ('preparing', ?) RETURNING id", (chosen,)
            ).fetchone()
            return "reserved", job[0]

    def enqueue(self, job_id: int, route: dict, solution: str, hypothesis: dict, metadata: dict,
                smoke_error: str | None) -> None:
        with self.connection(write=True) as conn:
            updated = conn.execute(
                """UPDATE jobs SET state='pending', island=?, generation=?, parent_id=?, partner_id=?,
                tier=?, reason=?, solution_path=?, hypothesis=?, input_tokens=?, output_tokens=?,
                cost_usd=?, simulated=?, smoke_error=? WHERE id=? AND state='preparing'""",
                (route["island"], route["generation"], route["parent_id"], route["partner_id"],
                 route["tier"], route["reason"], solution, json.dumps(hypothesis), metadata["input_tokens"],
                 metadata["output_tokens"], metadata["cost_usd"], metadata["simulated"], smoke_error, job_id),
            )
            if updated.rowcount != 1:
                raise RuntimeError(f"Job {job_id} is not reserved")
            event(conn, "enqueued", route, job_id)

    def claim(self) -> sqlite3.Row | None:
        with self.connection(write=True) as conn:
            row = conn.execute(
                """UPDATE jobs SET state='running' WHERE id=(
                    SELECT id FROM jobs WHERE state='pending' ORDER BY id LIMIT 1
                ) RETURNING *"""
            ).fetchone()
            if row is not None:
                event(conn, "claimed", {}, row["id"])
            return row

    def completed(self) -> int:
        with self.connection() as conn:
            return conn.execute("SELECT count(*) FROM jobs WHERE state='done'").fetchone()[0]

    def record_plan(self, *, trigger: str, at_completed: int, tier: str, model_id: str, status: str,
                    plan: dict | None, error: str | None, input_tokens: int, output_tokens: int,
                    cost_usd: float, simulated: bool) -> int:
        plan_text = json.dumps(plan, ensure_ascii=False, allow_nan=False) if plan is not None else None
        with self.connection(write=True) as conn:
            plan_id = conn.execute(
                """INSERT INTO plans(trigger, at_completed, tier, model_id, status, plan_json, error,
                   input_tokens, output_tokens, cost_usd, simulated)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING id""",
                (trigger, at_completed, tier, model_id, status, plan_text, error,
                 input_tokens, output_tokens, cost_usd, int(simulated)),
            ).fetchone()[0]
            event(conn, "plan", {"plan_id": plan_id, "trigger": trigger, "at_completed": at_completed,
                                 "tier": tier, "status": status})
            return int(plan_id)

    def latest_plan(self, *, ok_only: bool = False) -> sqlite3.Row | None:
        with self.connection() as conn:
            if ok_only:
                return conn.execute("SELECT * FROM plans WHERE status='ok' ORDER BY id DESC LIMIT 1").fetchone()
            return conn.execute("SELECT * FROM plans ORDER BY id DESC LIMIT 1").fetchone()

    def plans(self) -> list[sqlite3.Row]:
        with self.connection() as conn:
            return conn.execute("SELECT * FROM plans ORDER BY id").fetchall()

    def has_reset_since(self, finished_order: int) -> bool:
        with self.connection() as conn:
            count = conn.execute(
                """SELECT COUNT(*) FROM events e JOIN jobs j ON j.id = e.job_id
                   WHERE e.kind='island_reset' AND j.finished_order > ?""",
                (finished_order,),
            ).fetchone()[0]
            return bool(count)

    def global_stagnation(self, direction: Direction) -> int:
        with self.connection() as conn:
            baseline = conn.execute("SELECT primary_metric FROM programs WHERE job_id IS NULL").fetchone()
            if baseline is None:
                return 0
            best = float(baseline["primary_metric"])
            rows = conn.execute(
                """SELECT j.finished_order, j.accepted, p.primary_metric
                   FROM jobs j LEFT JOIN programs p ON p.job_id = j.id
                   WHERE j.state='done' ORDER BY j.finished_order"""
            ).fetchall()
            if not rows:
                return 0
            last_improved = 0
            for row in rows:
                if row["accepted"] and row["primary_metric"] is not None:
                    metric = float(row["primary_metric"])
                    if direction.sign * metric < direction.sign * best:
                        best = metric
                        last_improved = int(row["finished_order"])
            return int(rows[-1]["finished_order"]) - last_improved

    def complementary(self, reference: sqlite3.Row, candidates: list[sqlite3.Row],
                      compute_residuals: Callable[[np.ndarray], np.ndarray], direction: Direction,
                      *, min_gain: float = 0.0) -> ComplementMatch | None:
        if not candidates or not reference["oof_path"]:
            return None

        def residuals(program: sqlite3.Row) -> np.ndarray:
            predictions = np.load(self.root / program["oof_path"], allow_pickle=False)
            residual = compute_residuals(predictions)
            if residual.ndim != 1 or not residual.size or not np.isfinite(residual).all():
                raise ValueError(f"Program {program['id']} must have a non-empty finite residual vector")
            return residual.astype(np.float64, copy=False)

        anchor = residuals(reference)
        anchor_rmse = float(np.sqrt(np.mean(anchor ** 2)))
        scored = []
        for candidate in candidates:
            if candidate["id"] == reference["id"] or not candidate["oof_path"]:
                continue
            residual = residuals(candidate)
            if residual.shape != anchor.shape:
                continue
            diff = anchor - residual
            denom = float(diff @ diff)
            if denom <= 0.0:
                continue
            weight = float(np.clip(-(residual @ diff) / denom, 0.1, 0.9))
            blend = weight * anchor + (1.0 - weight) * residual
            blend_rmse = float(np.sqrt(np.mean(blend ** 2)))
            cand_rmse = float(np.sqrt(np.mean(residual ** 2)))
            best_rmse = min(anchor_rmse, cand_rmse)
            gain = best_rmse - blend_rmse
            rel_gain = gain / best_rmse if best_rmse > 0.0 else 0.0
            if gain > 0.0 and rel_gain >= min_gain:
                scored.append((-gain, direction.sign * candidate["objective"], candidate["id"],
                               ComplementMatch(candidate, weight, gain)))
        if not scored:
            return None
        return min(scored)[3]


def campaign_metadata(conn: sqlite3.Connection) -> dict[str, str]:
    row = conn.execute("SELECT task, metric_name, direction FROM campaign WHERE id=1").fetchone()
    if row is None:
        raise ValueError("Campaign database has no task metadata")
    return dict(row)


def population(conn: sqlite3.Connection, island: sqlite3.Row, direction: Direction) -> list[sqlite3.Row]:
    return conn.execute(
        f"""SELECT * FROM programs WHERE id=? OR (island=? AND generation=? AND accepted=1 AND active=1)
        ORDER BY objective {direction.sql_order}, id""",
        (island["seed_id"], island["id"], island["generation"]),
    ).fetchall()


def trim_island_top_k(conn: sqlite3.Connection, island_id: int, generation: int,
                      top_k: int, direction: Direction) -> list[int]:
    island = conn.execute("SELECT * FROM islands WHERE id=?", (island_id,)).fetchone()
    programs = [p for p in population(conn, island, direction)
                if p["id"] != island["seed_id"] and p["generation"] == generation]
    removed = [p["id"] for p in programs[top_k:]]
    if removed:
        conn.executemany("UPDATE programs SET active=0 WHERE id=?", [(pid,) for pid in removed])
    return removed


def reset_weakest(conn: sqlite3.Connection, job_id: int, direction: Direction, *,
                  clean_restart: bool = False) -> dict | None:
    islands = conn.execute("SELECT * FROM islands ORDER BY id").fetchall()
    if len(islands) < 2:
        return None
    ranked = sorted([(population(conn, island, direction)[0], island) for island in islands],
                    key=lambda pair: (direction.sign * pair[0]["objective"], pair[1]["id"]))
    strongest, source = ranked[0]
    _, weakest = ranked[-1]
    generation = weakest["generation"] + 1
    seed_id = strongest["id"]
    did_clean_restart = False
    if clean_restart:
        baseline = conn.execute("SELECT id FROM programs WHERE job_id IS NULL").fetchone()
        if baseline is not None:
            seed_id = baseline["id"]
            did_clean_restart = True
    conn.execute(
        """UPDATE islands SET generation=generation+1, seed_id=?, stagnation=0,
        last_status='reset' WHERE id=?""",
        (seed_id, weakest["id"]),
    )
    payload = {"island": weakest["id"], "source_island": source["id"],
               "seed_id": seed_id, "donor_id": strongest["id"],
               "generation": generation, "clean_restart": did_clean_restart}
    event(conn, "island_reset", payload, job_id)
    return payload
