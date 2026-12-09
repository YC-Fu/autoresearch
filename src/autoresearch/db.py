from __future__ import annotations

import json
import sqlite3
from shutil import rmtree
from contextlib import contextmanager
from pathlib import Path

import numpy as np


SCHEMA = """
CREATE TABLE IF NOT EXISTS programs (
    id INTEGER PRIMARY KEY, job_id INTEGER UNIQUE REFERENCES jobs(id),
    island INTEGER, generation INTEGER, parent_id INTEGER REFERENCES programs(id),
    solution_path TEXT NOT NULL, diagnostics_path TEXT, oof_path TEXT,
    val_rmsle REAL, mean_rmsle REAL, fold_std REAL, objective REAL,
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
    status TEXT NOT NULL, accepted INTEGER NOT NULL, delta REAL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY, job_id INTEGER REFERENCES jobs(id), kind TEXT NOT NULL,
    payload TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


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

    def initialize(self) -> None:
        with self.connection() as conn:
            conn.commit()
            conn.execute("PRAGMA journal_mode=WAL").fetchone()
            conn.executescript(SCHEMA)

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
                """INSERT INTO programs(solution_path, diagnostics_path, oof_path, val_rmsle, mean_rmsle,
                fold_std, objective, accepted, active) VALUES (?, ?, ?, ?, ?, ?, ?, 1, 1) RETURNING id""",
                ("baseline/solution.py", "baseline/diagnostics.json", "baseline/oof_preds.npy",
                 scores["val_rmsle"], scores["mean_rmsle"], scores["fold_std"], objective),
            ).fetchone()[0]
            conn.executemany("INSERT INTO islands(id, seed_id) VALUES (?, ?)",
                             [(island, baseline) for island in range(islands)])
            event(conn, "baseline", {"program_id": baseline, "val_rmsle": scores["val_rmsle"]})

    def baseline(self) -> sqlite3.Row | None:
        with self.connection() as conn:
            return conn.execute("SELECT * FROM programs WHERE job_id IS NULL").fetchone()

    def winner(self) -> sqlite3.Row:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM programs WHERE accepted=1 ORDER BY val_rmsle, id LIMIT 1"
            ).fetchone()
            if row is None:
                raise ValueError("No validated program in campaign")
            return row

    def reserve(self, total: int, pending_limit: int) -> tuple[str, int | None]:
        with self.connection(write=True) as conn:
            count, queued = conn.execute(
                "SELECT COUNT(*), COUNT(*) FILTER (WHERE state IN ('preparing', 'pending')) FROM jobs"
            ).fetchone()
            if count >= total:
                return "exhausted", None
            if queued >= pending_limit:
                return "full", None
            job = conn.execute("INSERT INTO jobs(state) VALUES ('preparing') RETURNING id").fetchone()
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

    def complementary(self, reference: sqlite3.Row, candidates: list[sqlite3.Row], targets: np.ndarray):
        if not candidates:
            return None
        truth = np.log1p(targets)

        def centered_residuals(program: sqlite3.Row) -> np.ndarray:
            preds = np.load(self.root / program["oof_path"], allow_pickle=False)
            if preds.shape != targets.shape:
                raise ValueError(f"Program {program['id']} OOF rows do not align with validation targets")
            residual = np.log1p(preds) - truth
            return residual - residual.mean()

        anchor = centered_residuals(reference)
        scored = []
        for candidate in candidates:
            if candidate["id"] == reference["id"]:
                continue
            residual = centered_residuals(candidate)
            denominator = np.linalg.norm(anchor) * np.linalg.norm(residual)
            if denominator > 0:
                correlation = float(anchor @ residual / denominator)
                scored.append((correlation, candidate["objective"], candidate["id"], candidate))
        return min(scored)[-1] if scored else None


def population(conn: sqlite3.Connection, island: sqlite3.Row) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT * FROM programs WHERE id=? OR (island=? AND generation=? AND accepted=1 AND active=1)
        ORDER BY objective, id""",
        (island["seed_id"], island["id"], island["generation"]),
    ).fetchall()


def reset_weakest(conn: sqlite3.Connection, job_id: int) -> None:
    islands = conn.execute("SELECT * FROM islands ORDER BY id").fetchall()
    if len(islands) < 2:
        return
    ranked = sorted([(population(conn, island)[0], island) for island in islands],
                    key=lambda pair: (pair[0]["objective"], pair[1]["id"]))
    strongest, source = ranked[0]
    _, weakest = ranked[-1]
    conn.execute(
        """UPDATE islands SET generation=generation+1, seed_id=?, stagnation=0,
        last_status='reset' WHERE id=?""",
        (strongest["id"], weakest["id"]),
    )
    event(conn, "island_reset", {"island": weakest["id"], "source_island": source["id"],
                                 "seed_id": strongest["id"], "generation": weakest["generation"] + 1}, job_id)


def prune_island(conn: sqlite3.Connection, island_id: int, job_id: int) -> None:
    island = conn.execute("SELECT * FROM islands WHERE id=?", (island_id,)).fetchone()
    programs = [program for program in population(conn, island) if program["id"] != island["seed_id"]]
    removed = [program["id"] for program in programs[(len(programs) + 1) // 2:]]
    conn.executemany("UPDATE programs SET active=0 WHERE id=?", [(pid,) for pid in removed])
    conn.execute("UPDATE islands SET last_status='prune' WHERE id=?", (island_id,))
    event(conn, "island_prune", {"island": island_id, "removed": removed}, job_id)
