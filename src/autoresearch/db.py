from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
from shutil import rmtree
import sqlite3

import numpy as np

from autoresearch.config import (
    DEFAULT_ENSEMBLE_CORR_THRESHOLD,
    DEFAULT_ENSEMBLE_MAX_PER_BRANCH,
    DEFAULT_ENSEMBLE_MAX_POOL,
    DEFAULT_STAGNATION_LIMIT,
)
from autoresearch.metrics import Direction


SCHEMA = """
CREATE TABLE IF NOT EXISTS campaign (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    task TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    direction TEXT NOT NULL CHECK (direction IN ('minimize', 'maximize'))
);
CREATE TABLE IF NOT EXISTS branches (
    name TEXT PRIMARY KEY,
    family TEXT NOT NULL,
    strategy TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'active' CHECK (state IN ('active', 'paused', 'retired')),
    priority INTEGER NOT NULL DEFAULT 1,
    next_parent_id INTEGER REFERENCES programs(id),
    next_partner_id INTEGER REFERENCES programs(id),
    next_action TEXT,
    next_directive TEXT,
    stagnation INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS programs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER UNIQUE,
    parent_id INTEGER REFERENCES programs(id),
    branch TEXT NOT NULL DEFAULT 'baseline',
    solution_path TEXT NOT NULL,
    diagnostics_path TEXT,
    oof_path TEXT,
    oof_proba_path TEXT,
    primary_metric REAL,
    mean_metric REAL,
    fold_std REAL,
    overfit_gap REAL,
    objective REAL,
    accepted INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    state TEXT NOT NULL,
    parent_id INTEGER REFERENCES programs(id),
    partner_id INTEGER REFERENCES programs(id),
    branch TEXT NOT NULL DEFAULT '',
    action TEXT NOT NULL DEFAULT 'iterate',
    directive TEXT,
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
CREATE UNIQUE INDEX IF NOT EXISTS one_finished_order ON jobs(finished_order) WHERE finished_order IS NOT NULL;
CREATE TABLE IF NOT EXISTS branch_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL UNIQUE REFERENCES jobs(id),
    program_id INTEGER REFERENCES programs(id),
    parent_id INTEGER REFERENCES programs(id),
    branch TEXT NOT NULL,
    outcome TEXT NOT NULL CHECK (outcome IN ('win', 'dead_end')),
    reason TEXT NOT NULL,
    axis TEXT NOT NULL,
    changes_json TEXT NOT NULL,
    hypothesis TEXT NOT NULL,
    rationale TEXT NOT NULL,
    primary_metric REAL,
    delta_vs_parent REAL,
    ensemble_gain REAL,
    overfit_gap REAL,
    duration_s REAL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS ledger_by_branch ON branch_ledger(branch, id);
CREATE TABLE IF NOT EXISTS advisories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trigger TEXT NOT NULL,
    at_completed INTEGER NOT NULL,
    tier TEXT NOT NULL,
    model_id TEXT NOT NULL,
    status TEXT NOT NULL,
    payload_json TEXT,
    error TEXT,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    simulated INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS global_lessons (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    advisory_id INTEGER REFERENCES advisories(id),
    lesson TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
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
            abandoned = conn.execute("DELETE FROM jobs WHERE state='preparing' RETURNING id").fetchall()
            conn.execute("UPDATE jobs SET state='pending' WHERE state='running'")
        for row in abandoned:
            proposal = self.root / "proposals" / str(row["id"])
            if proposal.exists():
                rmtree(proposal)

    def register_baseline(self, scores: dict, objective_val: float) -> int:
        oof_proba_rel = "baseline/oof_proba.npy" if (self.root / "baseline/oof_proba.npy").is_file() else None
        with self.connection(write=True) as conn:
            baseline = conn.execute(
                """INSERT INTO programs(parent_id, branch, solution_path, diagnostics_path, oof_path,
                   oof_proba_path, primary_metric, mean_metric, fold_std, overfit_gap, objective, accepted)
                   VALUES (NULL, 'baseline', ?, ?, ?, ?, ?, ?, ?, ?, ?, 1) RETURNING id""",
                (
                    "baseline/solution.py",
                    "baseline/diagnostics.json",
                    "baseline/oof_preds.npy",
                    oof_proba_rel,
                    scores["primary_metric"],
                    scores["mean_metric"],
                    scores["fold_std"],
                    scores.get("overfit_gap"),
                    objective_val,
                ),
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

    def branches(self, *, active_only: bool = False) -> list[sqlite3.Row]:
        with self.connection() as conn:
            where = "WHERE state='active'" if active_only else ""
            return conn.execute(
                f"SELECT * FROM branches {where} ORDER BY priority DESC, created_at ASC, name ASC"
            ).fetchall()

    def upsert_branch(
        self,
        *,
        name: str,
        family: str,
        strategy: str,
        priority: int = 1,
        state: str = "active",
        next_parent_id: int | None = None,
        next_partner_id: int | None = None,
        next_action: str | None = None,
        next_directive: str | None = None,
        reset_stagnation: bool = False,
    ) -> None:
        with self.connection(write=True) as conn:
            conn.execute(
                """INSERT INTO branches(
                       name, family, strategy, state, priority,
                       next_parent_id, next_partner_id, next_action, next_directive
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(name) DO UPDATE SET
                       family=excluded.family,
                       strategy=excluded.strategy,
                       state=excluded.state,
                       priority=excluded.priority,
                       next_parent_id=excluded.next_parent_id,
                       next_partner_id=excluded.next_partner_id,
                       next_action=excluded.next_action,
                       next_directive=excluded.next_directive""",
                (name, family, strategy, state, int(priority),
                 next_parent_id, next_partner_id, next_action, next_directive),
            )
            if reset_stagnation:
                conn.execute("UPDATE branches SET stagnation=0 WHERE name=?", (name,))

    def retire_branch(self, name: str) -> None:
        with self.connection(write=True) as conn:
            conn.execute(
                """UPDATE branches SET state='retired', next_parent_id=NULL, next_partner_id=NULL,
                   next_action=NULL, next_directive=NULL WHERE name=?""",
                (name,),
            )

    def replace_global_lessons(self, advisory_id: int | None, lessons: list[str]) -> None:
        cleaned = [str(item).strip() for item in lessons if str(item).strip()][:6]
        with self.connection(write=True) as conn:
            conn.execute("DELETE FROM global_lessons")
            for lesson in cleaned:
                conn.execute(
                    "INSERT INTO global_lessons(advisory_id, lesson) VALUES (?, ?)",
                    (advisory_id, lesson),
                )

    def global_lessons(self) -> list[str]:
        with self.connection() as conn:
            rows = conn.execute("SELECT lesson FROM global_lessons ORDER BY id LIMIT 6").fetchall()
            return [str(r["lesson"]) for r in rows]

    def branch_ledger(self, branch: str, *, limit_wins: int = 10, limit_dead_ends: int = 10) -> dict[str, list[dict]]:
        with self.connection() as conn:
            wins = conn.execute(
                """SELECT * FROM branch_ledger
                   WHERE branch=? AND outcome='win'
                   ORDER BY id DESC LIMIT ?""",
                (branch, limit_wins),
            ).fetchall()
            dead_ends = conn.execute(
                """SELECT * FROM branch_ledger
                   WHERE branch=? AND outcome='dead_end'
                   ORDER BY id DESC LIMIT ?""",
                (branch, limit_dead_ends),
            ).fetchall()
        return {
            "validated_wins": [dict(r) for r in reversed(wins)],
            "dead_ends": [dict(r) for r in reversed(dead_ends)],
        }

    def all_ledger_entries(self) -> list[dict]:
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM branch_ledger ORDER BY id").fetchall()
            return [dict(r) for r in rows]

    def inflight_jobs(self) -> list[sqlite3.Row]:
        with self.connection() as conn:
            return conn.execute(
                """SELECT id, state, branch, parent_id, partner_id, action, directive
                   FROM jobs
                   WHERE state IN ('preparing', 'pending', 'running')
                   ORDER BY id"""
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

    def branch_best_program(self, branch: str) -> sqlite3.Row | None:
        with self.connection() as conn:
            order = Direction(campaign_metadata(conn)["direction"]).sql_order
            return conn.execute(
                f"""SELECT * FROM programs
                    WHERE accepted=1 AND branch=?
                    ORDER BY primary_metric {order}, id LIMIT 1""",
                (branch,),
            ).fetchone()

    def branch_champions(self, *, include_baseline: bool = False) -> list[sqlite3.Row]:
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

    def archive_ensemble_pool(
        self,
        *,
        max_pool: int = DEFAULT_ENSEMBLE_MAX_POOL,
        corr_threshold: float = DEFAULT_ENSEMBLE_CORR_THRESHOLD,
        max_per_branch: int = DEFAULT_ENSEMBLE_MAX_PER_BRANCH,
    ) -> list[sqlite3.Row]:
        """Collect a diversity-pruned archive pool for OOF ensembling / Level-2 Stacking."""
        with self.connection() as conn:
            order = Direction(campaign_metadata(conn)["direction"]).sql_order
            rows = conn.execute(
                f"""SELECT * FROM programs
                    WHERE accepted=1 AND oof_path IS NOT NULL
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

        # Pass 1: best accepted program per distinct branch.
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

        # Pass 2: admit diverse runner-ups across branches (OOF corr < corr_threshold).
        for row in rows:
            if len(selected) >= max_pool:
                break
            pid = int(row["id"])
            if pid in selected_ids:
                continue
            branch = str(row["branch"] or f"p{pid}")
            if branch_counts.get(branch, 0) >= max_per_branch:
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

    def claim_next_round(
        self,
        total_budget: int,
        pending_limit: int,
        *,
        stagnation_limit: int = DEFAULT_STAGNATION_LIMIT,
    ) -> tuple[str, int | None, dict | None]:
        """Atomically select an active branch and reserve a job slot without per-round LLM dispatch.

        Selection priority among active branches not currently in-flight:
        1. Branches with a pending milestone one-shot directive (confluence / synthesize / backtrack / pivot).
        2. Non-stagnant branches ahead of stagnant branches (stagnation >= stagnation_limit).
        3. Branches with fewer effective jobs (evals plus stagnation penalty, weighted by priority).
        If all active branches are currently in-flight and slots remain, allows a second job only when
        active_branches < pending_limit and no idle branch exists.
        """
        with self.connection(write=True) as conn:
            count, queued_jobs = conn.execute(
                "SELECT COUNT(*), COUNT(*) FILTER (WHERE state IN ('preparing', 'pending')) FROM jobs"
            ).fetchone()
            if count >= total_budget:
                return "exhausted", None, None
            if queued_jobs >= pending_limit:
                return "full", None, None

            active = conn.execute("SELECT * FROM branches WHERE state='active'").fetchall()
            if not active:
                return "need_opening", None, None

            baseline = conn.execute("SELECT id FROM programs WHERE job_id IS NULL").fetchone()
            if baseline is None:
                raise ValueError("Baseline program must be registered before claiming rounds")
            baseline_id = int(baseline["id"])

            order = Direction(campaign_metadata(conn)["direction"]).sql_order
            inflight_counts = {
                str(r["branch"]): int(r["cnt"])
                for r in conn.execute(
                    """SELECT branch, COUNT(*) AS cnt FROM jobs
                       WHERE state IN ('preparing', 'pending', 'running')
                       GROUP BY branch"""
                ).fetchall()
            }
            total_counts = {
                str(r["branch"]): int(r["cnt"])
                for r in conn.execute("SELECT branch, COUNT(*) AS cnt FROM jobs GROUP BY branch").fetchall()
            }

            def sort_key(row: sqlite3.Row) -> tuple:
                name = str(row["name"])
                in_flight = inflight_counts.get(name, 0)
                has_directive = 0 if (row["next_directive"] or row["next_action"] or row["next_parent_id"] is not None) else 1
                evals = total_counts.get(name, 0)
                priority = max(1, int(row["priority"] or 1))
                stagnation = max(0, int(row["stagnation"] or 0))
                stagnant_tier = 1 if (has_directive == 1 and stagnation >= max(1, int(stagnation_limit))) else 0
                effective_evals = evals + max(0, stagnation - 1)
                # Weighted workload: higher priority branches get proportionally more turns,
                # while stagnant branches without directives yield to productive tracks.
                weighted_evals = effective_evals / float(priority)
                return (in_flight, has_directive, stagnant_tier, weighted_evals, evals, -priority, name)

            chosen = min(active, key=sort_key)
            branch_name = str(chosen["name"])
            if inflight_counts.get(branch_name, 0) > 0 and len(active) > 1:
                # Prefer not stacking duplicate concurrent edits on the same branch while others are running.
                return "wait", None, None

            # Resolve parent_id, partner_id, action, directive.
            best_row = conn.execute(
                f"""SELECT id FROM programs WHERE accepted=1 AND branch=?
                    ORDER BY primary_metric {order}, id LIMIT 1""",
                (branch_name,),
            ).fetchone()
            default_parent = int(best_row["id"]) if best_row is not None else baseline_id
            default_action = "iterate" if best_row is not None else "branch"

            parent_id = default_parent
            if chosen["next_parent_id"] is not None:
                valid_parent = conn.execute(
                    "SELECT id FROM programs WHERE id=? AND accepted=1",
                    (int(chosen["next_parent_id"]),),
                ).fetchone()
                if valid_parent is not None:
                    parent_id = int(valid_parent["id"])

            partner_id = None
            if chosen["next_partner_id"] is not None:
                valid_partner = conn.execute(
                    "SELECT id FROM programs WHERE id=? AND accepted=1 AND oof_path IS NOT NULL",
                    (int(chosen["next_partner_id"]),),
                ).fetchone()
                if valid_partner is not None and int(valid_partner["id"]) != parent_id:
                    partner_id = int(valid_partner["id"])

            action = str(chosen["next_action"] or default_action)
            if action == "pivot" and chosen["next_parent_id"] is None:
                parent_id = baseline_id
            if action == "synthesize" and partner_id is None:
                action = default_action
            directive = chosen["next_directive"]

            # Consume one-shot milestone overrides immediately upon reservation.
            if (chosen["next_parent_id"] is not None or chosen["next_partner_id"] is not None
                    or chosen["next_action"] is not None or chosen["next_directive"] is not None):
                conn.execute(
                    """UPDATE branches SET next_parent_id=NULL, next_partner_id=NULL,
                       next_action=NULL, next_directive=NULL WHERE name=?""",
                    (branch_name,),
                )

            job_id = conn.execute(
                """INSERT INTO jobs(state, parent_id, partner_id, branch, action, directive)
                   VALUES ('preparing', ?, ?, ?, ?, ?) RETURNING id""",
                (parent_id, partner_id, branch_name, action, directive),
            ).fetchone()[0]
            assignment = {
                "branch": branch_name,
                "family": str(chosen["family"]),
                "strategy": str(chosen["strategy"]),
                "parent_id": parent_id,
                "partner_id": partner_id,
                "action": action,
                "directive": directive,
            }
            return "reserved", int(job_id), assignment

    def enqueue(
        self,
        job_id: int,
        assignment: dict,
        solution: str,
        hypothesis: dict,
        metadata: dict,
        smoke_error: str | None,
    ) -> None:
        with self.connection(write=True) as conn:
            updated = conn.execute(
                """UPDATE jobs SET state='pending', parent_id=?, partner_id=?, branch=?,
                   action=?, solution_path=?, hypothesis=?, input_tokens=?, output_tokens=?,
                   cost_usd=?, simulated=?, smoke_error=? WHERE id=? AND state='preparing'""",
                (
                    assignment["parent_id"],
                    assignment["partner_id"],
                    assignment["branch"],
                    assignment["action"],
                    solution,
                    json.dumps(hypothesis),
                    metadata["input_tokens"],
                    metadata["output_tokens"],
                    metadata["cost_usd"],
                    metadata["simulated"],
                    smoke_error,
                    job_id,
                ),
            )
            if updated.rowcount != 1:
                raise RuntimeError(f"Job {job_id} is not reserved")
            event(conn, "enqueued", assignment, job_id)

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
            return int(conn.execute("SELECT count(*) FROM jobs WHERE state='done'").fetchone()[0])

    def record_advisory(
        self,
        *,
        trigger: str,
        at_completed: int,
        tier: str,
        model_id: str,
        status: str,
        payload: dict | None,
        error: str | None,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        simulated: bool,
    ) -> int:
        payload_text = json.dumps(payload, ensure_ascii=False, allow_nan=False) if payload is not None else None
        with self.connection(write=True) as conn:
            adv_id = conn.execute(
                """INSERT INTO advisories(trigger, at_completed, tier, model_id, status, payload_json, error,
                   input_tokens, output_tokens, cost_usd, simulated)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING id""",
                (
                    trigger, at_completed, tier, model_id, status, payload_text, error,
                    input_tokens, output_tokens, cost_usd, int(simulated),
                ),
            ).fetchone()[0]
            event(
                conn,
                "advisory",
                {"advisory_id": int(adv_id), "trigger": trigger, "at_completed": at_completed,
                 "tier": tier, "status": status},
            )
            return int(adv_id)

    def latest_advisory(self, *, ok_only: bool = False, trigger: str | None = None) -> sqlite3.Row | None:
        clauses: list[str] = []
        params: list[object] = []
        if ok_only:
            clauses.append("status='ok'")
        if trigger is not None:
            clauses.append("trigger=?")
            params.append(trigger)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connection() as conn:
            return conn.execute(f"SELECT * FROM advisories {where} ORDER BY id DESC LIMIT 1", params).fetchone()

    def advisories(self) -> list[sqlite3.Row]:
        with self.connection() as conn:
            return conn.execute("SELECT * FROM advisories ORDER BY id").fetchall()

    def has_advisory_trigger(self, trigger: str) -> bool:
        with self.connection() as conn:
            row = conn.execute("SELECT 1 FROM advisories WHERE trigger=? LIMIT 1", (trigger,)).fetchone()
            return row is not None


def campaign_metadata(conn: sqlite3.Connection) -> dict[str, str]:
    row = conn.execute("SELECT task, metric_name, direction FROM campaign WHERE id=1").fetchone()
    if row is None:
        raise ValueError("Campaign database has no task metadata")
    return dict(row)
