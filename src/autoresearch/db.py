from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
from shutil import rmtree
import sqlite3

import numpy as np

from autoresearch.metrics import Direction


SCHEMA = """
CREATE TABLE IF NOT EXISTS campaign (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    task TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    direction TEXT NOT NULL CHECK (direction IN ('minimize', 'maximize'))
);
CREATE TABLE IF NOT EXISTS programs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER UNIQUE,
    parent_id INTEGER REFERENCES programs(id),
    branch TEXT NOT NULL DEFAULT 'baseline',
    solution_path TEXT NOT NULL,
    diagnostics_path TEXT,
    oof_path TEXT,
    primary_metric REAL,
    mean_metric REAL,
    fold_std REAL,
    objective REAL,
    accepted INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    state TEXT NOT NULL,
    parent_id INTEGER REFERENCES programs(id),
    partner_id INTEGER REFERENCES programs(id),
    branch TEXT NOT NULL DEFAULT '',
    tier TEXT,
    action TEXT,
    solution_path TEXT,
    hypothesis TEXT,
    smoke_error TEXT,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    simulated INTEGER NOT NULL DEFAULT 0,
    result TEXT,
    status TEXT,
    accepted INTEGER NOT NULL DEFAULT 0,
    finished_order INTEGER
);
CREATE UNIQUE INDEX IF NOT EXISTS one_pending_order ON jobs(finished_order) WHERE finished_order IS NOT NULL;
CREATE TABLE IF NOT EXISTS beliefs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL UNIQUE REFERENCES jobs(id),
    branch TEXT NOT NULL DEFAULT '',
    axis TEXT NOT NULL,
    hypothesis TEXT NOT NULL,
    rationale TEXT NOT NULL,
    status TEXT NOT NULL,
    accepted INTEGER NOT NULL,
    delta REAL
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
CREATE TABLE IF NOT EXISTS work_orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_id INTEGER REFERENCES plans(id),
    state TEXT NOT NULL DEFAULT 'queued',
    action TEXT NOT NULL,
    branch TEXT NOT NULL,
    parent_id INTEGER REFERENCES programs(id),
    partner_id INTEGER REFERENCES programs(id),
    goal TEXT NOT NULL,
    runtime_budget_s INTEGER,
    job_id INTEGER REFERENCES jobs(id),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS work_order_queue ON work_orders(state, id);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    job_id INTEGER REFERENCES jobs(id),
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


def event(conn: sqlite3.Connection, kind: str, payload: dict, job_id: int | None = None) -> None:
    conn.execute(
        "INSERT INTO events(job_id, kind, payload) VALUES (?, ?, ?)",
        (job_id, kind, json.dumps(payload, allow_nan=False)),
    )


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape or a.size < 2:
        return 0.0
    ac = a - float(np.mean(a))
    bc = b - float(np.mean(b))
    an = float(np.linalg.norm(ac))
    bn = float(np.linalg.norm(bc))
    if an <= 1e-12 or bn <= 1e-12:
        return 1.0 if np.allclose(a, b) else 0.0
    return float(np.clip(np.dot(ac, bc) / (an * bn), -1.0, 1.0))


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
            conn.execute(
                "INSERT INTO campaign VALUES (1, :task, :metric_name, :direction) ON CONFLICT DO NOTHING",
                expected,
            )
            if campaign_metadata(conn) != expected:
                raise ValueError("Campaign database metadata differ from the task contract")

    def metadata(self) -> dict[str, str]:
        with self.connection() as conn:
            return campaign_metadata(conn)

    def recover(self) -> None:
        with self.connection(write=True) as conn:
            # Release any work orders claimed by abandoned preparing jobs before deleting those jobs.
            conn.execute(
                """UPDATE work_orders SET state='queued', job_id=NULL
                   WHERE state='claimed' AND (
                       job_id IS NULL OR job_id IN (SELECT id FROM jobs WHERE state='preparing')
                   )"""
            )
            abandoned = conn.execute("DELETE FROM jobs WHERE state='preparing' RETURNING id").fetchall()
            conn.execute("UPDATE jobs SET state='pending' WHERE state='running'")
        for row in abandoned:
            proposal = self.root / "proposals" / str(row["id"])
            if proposal.exists():
                rmtree(proposal)

    def register_baseline(self, scores: dict, objective: float) -> int:
        with self.connection(write=True) as conn:
            baseline = conn.execute(
                """INSERT INTO programs(parent_id, branch, solution_path, diagnostics_path, oof_path,
                   primary_metric, mean_metric, fold_std, objective, accepted)
                   VALUES (NULL, 'baseline', ?, ?, ?, ?, ?, ?, ?, 1) RETURNING id""",
                ("baseline/solution.py", "baseline/diagnostics.json", "baseline/oof_preds.npy",
                 scores["primary_metric"], scores["mean_metric"], scores["fold_std"], objective),
            ).fetchone()[0]
            event(conn, "baseline", {"program_id": int(baseline), "primary_metric": scores["primary_metric"]})
            return int(baseline)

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

    def program(self, program_id: int) -> sqlite3.Row | None:
        with self.connection() as conn:
            return conn.execute("SELECT * FROM programs WHERE id=?", (program_id,)).fetchone()

    def valid_programs(self) -> list[sqlite3.Row]:
        with self.connection() as conn:
            order = Direction(campaign_metadata(conn)["direction"]).sql_order
            return conn.execute(
                f"SELECT * FROM programs WHERE accepted=1 ORDER BY primary_metric {order}, id"
            ).fetchall()

    def inflight_jobs(self) -> list[sqlite3.Row]:
        with self.connection() as conn:
            return conn.execute(
                """SELECT j.id, j.state, j.branch, j.parent_id, j.partner_id, j.action,
                          w.goal AS order_goal
                   FROM jobs j
                   LEFT JOIN work_orders w ON w.job_id = j.id
                   WHERE j.state IN ('preparing', 'pending', 'running')
                   ORDER BY j.id"""
            ).fetchall()

    def job_counts(self) -> dict[str, int]:
        with self.connection() as conn:
            row = conn.execute(
                """SELECT
                       COUNT(*) AS total,
                       COUNT(*) FILTER (WHERE state='done') AS done,
                       COUNT(*) FILTER (WHERE state IN ('preparing', 'pending', 'running')) AS inflight,
                       COUNT(*) FILTER (WHERE state IN ('preparing', 'pending')) AS queued_jobs
                   FROM jobs"""
            ).fetchone()
            return {k: int(row[k]) for k in ("total", "done", "inflight", "queued_jobs")}

    def branch_champions(self, *, include_baseline: bool = False) -> list[sqlite3.Row]:
        """Best accepted program per branch ordered by primary_metric."""
        with self.connection() as conn:
            order = Direction(campaign_metadata(conn)["direction"]).sql_order
            where = "WHERE accepted=1"
            if not include_baseline:
                where += " AND job_id IS NOT NULL"
            rows = conn.execute(
                f"SELECT * FROM programs {where} ORDER BY primary_metric {order}, id"
            ).fetchall()
        seen: set[str] = set()
        champions: list[sqlite3.Row] = []
        for row in rows:
            branch = str(row["branch"] or f"p{row['id']}")
            if branch in seen:
                continue
            seen.add(branch)
            champions.append(row)
        return champions

    def archive_ensemble_pool(self, *, max_pool: int = 10, corr_threshold: float = 0.990) -> list[sqlite3.Row]:
        """Collect a diversity-pruned archive pool from the experiment tree for OOF ensembling.

        Pass 1 selects the best accepted program from each distinct branch (best-first).
        Pass 2 admits diverse runner-ups across the tree whose OOF Pearson correlation with
        already-selected members stays below corr_threshold, capped at max_pool.
        Always ensures the global winner is included.
        """
        with self.connection() as conn:
            order = Direction(campaign_metadata(conn)["direction"]).sql_order
            rows = conn.execute(
                f"""SELECT * FROM programs
                    WHERE accepted=1 AND job_id IS NOT NULL AND oof_path IS NOT NULL
                    ORDER BY primary_metric {order}, id"""
            ).fetchall()
        if not rows:
            return [self.winner()]

        loaded_oofs: dict[int, np.ndarray] = {}

        def get_oof(row: sqlite3.Row) -> np.ndarray | None:
            pid = int(row["id"])
            if pid not in loaded_oofs:
                if not row["oof_path"]:
                    return None
                path = self.root / row["oof_path"]
                if not path.is_file():
                    return None
                arr = np.load(path, allow_pickle=False).astype(np.float64, copy=False)
                if arr.ndim != 1 or not arr.size or not np.isfinite(arr).all():
                    return None
                loaded_oofs[pid] = arr
            return loaded_oofs[pid]

        selected: list[sqlite3.Row] = []
        selected_ids: set[int] = set()
        selected_oofs: list[np.ndarray] = []
        branch_counts: dict[str, int] = {}

        # Pass 1: best accepted program per branch (best-first).
        for row in rows:
            branch = str(row["branch"] or f"p{row['id']}")
            if branch in branch_counts:
                continue
            oof = get_oof(row)
            if oof is None:
                continue
            selected.append(row)
            selected_ids.add(int(row["id"]))
            selected_oofs.append(oof)
            branch_counts[branch] = 1
            if len(selected) >= max_pool:
                break

        # Pass 2: admit diverse runner-ups across the tree (OOF corr < corr_threshold).
        for row in rows:
            if len(selected) >= max_pool:
                break
            pid = int(row["id"])
            if pid in selected_ids:
                continue
            branch = str(row["branch"] or f"p{pid}")
            if branch_counts.get(branch, 0) >= 3:
                continue
            oof = get_oof(row)
            if oof is None:
                continue
            if any(_pearson_corr(oof, prev) >= corr_threshold for prev in selected_oofs):
                continue
            selected.append(row)
            selected_ids.add(pid)
            selected_oofs.append(oof)
            branch_counts[branch] = branch_counts.get(branch, 0) + 1

        if not selected:
            return [self.winner()]
        winner = self.winner()
        if int(winner["id"]) not in selected_ids and get_oof(winner) is not None:
            selected.insert(0, winner)
            selected = selected[:max_pool]
        return selected

    def enqueue_work_orders(self, plan_id: int | None, orders: list[dict], *,
                            replace_queued: bool = True) -> list[int]:
        ids: list[int] = []
        with self.connection(write=True) as conn:
            if replace_queued:
                conn.execute("UPDATE work_orders SET state='superseded' WHERE state='queued'")
            for order in orders:
                oid = conn.execute(
                    """INSERT INTO work_orders(
                           plan_id, state, action, branch, parent_id, partner_id,
                           goal, runtime_budget_s
                       ) VALUES (?, 'queued', ?, ?, ?, ?, ?, ?) RETURNING id""",
                    (
                        plan_id,
                        str(order["action"]),
                        str(order["branch"]),
                        order.get("parent_id"),
                        order.get("partner_id"),
                        str(order["goal"]),
                        order.get("runtime_budget_s"),
                    ),
                ).fetchone()[0]
                ids.append(int(oid))
        return ids

    def queued_work_orders(self) -> list[sqlite3.Row]:
        with self.connection() as conn:
            return conn.execute("SELECT * FROM work_orders WHERE state='queued' ORDER BY id").fetchall()

    def claim_work_order_and_reserve(
        self, total: int, pending_limit: int,
    ) -> tuple[str, int | None, sqlite3.Row | None]:
        """Atomically claim the next queued work order and reserve a job slot."""
        with self.connection(write=True) as conn:
            count, queued_jobs = conn.execute(
                "SELECT COUNT(*), COUNT(*) FILTER (WHERE state IN ('preparing', 'pending')) FROM jobs"
            ).fetchone()
            if count >= total:
                return "exhausted", None, None
            if queued_jobs >= pending_limit:
                return "full", None, None

            order = conn.execute(
                "SELECT * FROM work_orders WHERE state='queued' ORDER BY id LIMIT 1"
            ).fetchone()
            if order is None:
                return "need_plan", None, None

            job_id = conn.execute(
                """INSERT INTO jobs(state, parent_id, partner_id, branch, action)
                   VALUES ('preparing', ?, ?, ?, ?) RETURNING id""",
                (order["parent_id"], order["partner_id"], order["branch"], order["action"]),
            ).fetchone()[0]
            conn.execute(
                "UPDATE work_orders SET state='claimed', job_id=? WHERE id=?",
                (job_id, order["id"]),
            )
            claimed = conn.execute("SELECT * FROM work_orders WHERE id=?", (order["id"],)).fetchone()
            return "reserved", int(job_id), claimed

    def enqueue(self, job_id: int, route: dict, solution: str, hypothesis: dict, metadata: dict,
                smoke_error: str | None) -> None:
        with self.connection(write=True) as conn:
            updated = conn.execute(
                """UPDATE jobs SET state='pending', parent_id=?, partner_id=?, branch=?,
                tier=?, action=?, solution_path=?, hypothesis=?, input_tokens=?, output_tokens=?,
                cost_usd=?, simulated=?, smoke_error=? WHERE id=? AND state='preparing'""",
                (route["parent_id"], route["partner_id"], route["branch"], route["tier"],
                 route["action"], solution, json.dumps(hypothesis), metadata["input_tokens"],
                 metadata["output_tokens"], metadata["cost_usd"], metadata["simulated"],
                 smoke_error, job_id),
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
            event(conn, "plan", {"plan_id": int(plan_id), "trigger": trigger, "at_completed": at_completed,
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


def campaign_metadata(conn: sqlite3.Connection) -> dict[str, str]:
    row = conn.execute("SELECT task, metric_name, direction FROM campaign WHERE id=1").fetchone()
    if row is None:
        raise ValueError("Campaign database has no task metadata")
    return dict(row)
