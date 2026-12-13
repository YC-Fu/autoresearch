from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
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
    last_status TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    paradigm TEXT NOT NULL DEFAULT '',
    grace_remaining INTEGER NOT NULL DEFAULT 0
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
CREATE TABLE IF NOT EXISTS work_orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_id INTEGER REFERENCES plans(id),
    state TEXT NOT NULL DEFAULT 'queued',
    action TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    parent_id INTEGER REFERENCES programs(id),
    partner_id INTEGER REFERENCES programs(id),
    paradigm TEXT,
    goal TEXT NOT NULL,
    runtime_budget_s INTEGER,
    job_id INTEGER REFERENCES jobs(id),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS work_order_queue ON work_orders(state, id);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY, job_id INTEGER REFERENCES jobs(id), kind TEXT NOT NULL,
    payload TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


def event(conn: sqlite3.Connection, kind: str, payload: dict, job_id: int | None = None) -> None:
    conn.execute("INSERT INTO events(job_id, kind, payload) VALUES (?, ?, ?)",
                 (job_id, kind, json.dumps(payload, allow_nan=False)))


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
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(islands)")}
            if "status" not in cols:
                conn.execute("ALTER TABLE islands ADD COLUMN status TEXT NOT NULL DEFAULT 'active'")
            if "paradigm" not in cols:
                conn.execute("ALTER TABLE islands ADD COLUMN paradigm TEXT NOT NULL DEFAULT ''")
            if "grace_remaining" not in cols:
                conn.execute("ALTER TABLE islands ADD COLUMN grace_remaining INTEGER NOT NULL DEFAULT 0")
        with self.connection(write=True) as conn:
            conn.execute("INSERT INTO campaign VALUES (1, :task, :metric_name, :direction) ON CONFLICT DO NOTHING", expected)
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

    def register_baseline(self, scores: dict, objective: float, islands: int) -> None:
        with self.connection(write=True) as conn:
            baseline = conn.execute(
                """INSERT INTO programs(solution_path, diagnostics_path, oof_path, primary_metric, mean_metric,
                fold_std, objective, accepted, active) VALUES (?, ?, ?, ?, ?, ?, ?, 1, 1) RETURNING id""",
                ("baseline/solution.py", "baseline/diagnostics.json", "baseline/oof_preds.npy",
                 scores["primary_metric"], scores["mean_metric"], scores["fold_std"], objective),
            ).fetchone()[0]
            conn.executemany(
                "INSERT INTO islands(id, seed_id, status, paradigm, grace_remaining) VALUES (?, ?, 'active', '', 2)",
                [(island, baseline) for island in range(islands)],
            )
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

    def all_tracks(self) -> list[sqlite3.Row]:
        with self.connection() as conn:
            return conn.execute("SELECT * FROM islands ORDER BY id").fetchall()

    def active_tracks(self) -> list[sqlite3.Row]:
        with self.connection() as conn:
            return conn.execute("SELECT * FROM islands WHERE status='active' ORDER BY id").fetchall()

    def inflight_tracks(self) -> set[int]:
        with self.connection() as conn:
            return {
                int(row["island"])
                for row in conn.execute(
                    """SELECT DISTINCT island FROM jobs
                       WHERE state IN ('preparing', 'pending', 'running') AND island IS NOT NULL"""
                )
            }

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

    def current_track_champions(self, *, active_only: bool = True) -> list[sqlite3.Row]:
        with self.connection() as conn:
            order = Direction(campaign_metadata(conn)["direction"]).sql_order
            where = "WHERE status='active'" if active_only else ""
            tracks = conn.execute(f"SELECT * FROM islands {where} ORDER BY id").fetchall()
            champions: list[sqlite3.Row] = []
            for track in tracks:
                row = conn.execute(
                    f"""SELECT * FROM programs
                        WHERE accepted=1 AND island=? AND generation=? AND oof_path IS NOT NULL
                        ORDER BY primary_metric {order}, id LIMIT 1""",
                    (track["id"], track["generation"]),
                ).fetchone()
                if row is not None:
                    champions.append(row)
            return champions

    def island_champions(self) -> list[sqlite3.Row]:
        """Best accepted program per island across all generations (legacy compatible)."""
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

    def archive_ensemble_pool(self, *, max_pool: int = 8, corr_threshold: float = 0.990) -> list[sqlite3.Row]:
        """Collect a diversity-pruned archive pool for OOF ensembling and final export.

        Includes the best accepted program per (island, generation) lineage plus up to 2
        diverse runner-ups per lineage whose OOF Pearson correlation with already-selected
        members stays below corr_threshold, capped at max_pool.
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
        lineage_counts: dict[tuple[int | None, int | None], int] = {}

        # Pass 1: best accepted program from each (island, generation) lineage (best-first).
        for row in rows:
            lineage = (row["island"], row["generation"])
            if lineage in lineage_counts:
                continue
            oof = get_oof(row)
            if oof is None:
                continue
            selected.append(row)
            selected_ids.add(int(row["id"]))
            selected_oofs.append(oof)
            lineage_counts[lineage] = 1
            if len(selected) >= max_pool:
                return selected

        # Pass 2: admit up to 2 diverse runner-ups per lineage (OOF corr < corr_threshold).
        for row in rows:
            if len(selected) >= max_pool:
                break
            pid = int(row["id"])
            if pid in selected_ids:
                continue
            lineage = (row["island"], row["generation"])
            if lineage_counts.get(lineage, 0) >= 3:
                continue
            oof = get_oof(row)
            if oof is None:
                continue
            if any(_pearson_corr(oof, prev) >= corr_threshold for prev in selected_oofs):
                continue
            selected.append(row)
            selected_ids.add(pid)
            selected_oofs.append(oof)
            lineage_counts[lineage] = lineage_counts.get(lineage, 0) + 1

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
                           plan_id, state, action, track_id, parent_id, partner_id,
                           paradigm, goal, runtime_budget_s
                       ) VALUES (?, 'queued', ?, ?, ?, ?, ?, ?, ?) RETURNING id""",
                    (
                        plan_id,
                        str(order["action"]),
                        int(order["track_id"]),
                        order.get("parent_id"),
                        order.get("partner_id"),
                        order.get("paradigm"),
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
        """Atomically claim the next runnable work order and reserve a job slot."""
        with self.connection(write=True) as conn:
            count, queued_jobs = conn.execute(
                "SELECT COUNT(*), COUNT(*) FILTER (WHERE state IN ('preparing', 'pending')) FROM jobs"
            ).fetchone()
            if count >= total:
                return "exhausted", None, None
            if queued_jobs >= pending_limit:
                return "full", None, None

            orders = conn.execute(
                "SELECT * FROM work_orders WHERE state='queued' ORDER BY id"
            ).fetchall()
            if not orders:
                return "need_plan", None, None

            inflight = {
                int(row["island"])
                for row in conn.execute(
                    """SELECT DISTINCT island FROM jobs
                       WHERE state IN ('preparing', 'pending', 'running') AND island IS NOT NULL"""
                )
            }
            chosen = next((order for order in orders if int(order["track_id"]) not in inflight), None)
            if chosen is None:
                return "wait", None, None

            track = conn.execute("SELECT * FROM islands WHERE id=?", (chosen["track_id"],)).fetchone()
            generation = int(track["generation"]) if track is not None else 0
            job_id = conn.execute(
                """INSERT INTO jobs(state, island, generation, parent_id, partner_id, reason)
                   VALUES ('preparing', ?, ?, ?, ?, ?) RETURNING id""",
                (chosen["track_id"], generation, chosen["parent_id"], chosen["partner_id"], chosen["action"]),
            ).fetchone()[0]
            conn.execute(
                "UPDATE work_orders SET state='claimed', job_id=? WHERE id=?",
                (job_id, chosen["id"]),
            )
            claimed_order = conn.execute("SELECT * FROM work_orders WHERE id=?", (chosen["id"],)).fetchone()
            return "reserved", int(job_id), claimed_order

    def update_track_paradigm(self, track_id: int, paradigm: str) -> None:
        if not paradigm:
            return
        with self.connection(write=True) as conn:
            conn.execute("UPDATE islands SET paradigm=? WHERE id=?", (paradigm, track_id))

    def retire_track(self, track_id: int, reason: str, *, plan_id: int | None = None) -> None:
        with self.connection(write=True) as conn:
            conn.execute("UPDATE islands SET status='retired' WHERE id=?", (track_id,))
            conn.execute(
                "UPDATE work_orders SET state='superseded' WHERE state='queued' AND track_id=?",
                (track_id,),
            )
            event(conn, "track_pruned", {"track_id": track_id, "reason": reason, "plan_id": plan_id})

    def pivot_track(self, track_id: int, paradigm: str, *, grace_rounds: int = 2,
                    plan_id: int | None = None) -> tuple[int, int]:
        """Cleanly reset a track to baseline under a new paradigm with a grace window."""
        with self.connection(write=True) as conn:
            baseline = conn.execute("SELECT id FROM programs WHERE job_id IS NULL").fetchone()
            if baseline is None:
                raise ValueError("Cannot pivot track before baseline is registered")
            baseline_id = int(baseline["id"])
            row = conn.execute("SELECT generation FROM islands WHERE id=?", (track_id,)).fetchone()
            new_gen = int(row["generation"]) + 1
            conn.execute(
                """UPDATE islands
                   SET generation=?, seed_id=?, stagnation=0, last_status='pivot',
                       status='active', paradigm=?, grace_remaining=?
                   WHERE id=?""",
                (new_gen, baseline_id, paradigm, grace_rounds, track_id),
            )
            event(
                conn,
                "track_pivot",
                {
                    "track_id": track_id,
                    "generation": new_gen,
                    "seed_id": baseline_id,
                    "paradigm": paradigm,
                    "grace_rounds": grace_rounds,
                    "plan_id": plan_id,
                },
            )
            return new_gen, baseline_id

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
