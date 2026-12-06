from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import DATA_DIR


logger = logging.getLogger(__name__)

DB_PATH = DATA_DIR / "arda_runs.db"


def _get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=15)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the research_runs table if it does not exist."""
    try:
        with _get_conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS research_runs (
                    run_id TEXT PRIMARY KEY,
                    topic TEXT NOT NULL,
                    domain TEXT,
                    objective TEXT,
                    mode TEXT,
                    status TEXT,
                    created_at TEXT,
                    updated_at TEXT,
                    counts_json TEXT,
                    selected_candidate TEXT,
                    report_path TEXT,
                    pdf_path TEXT,
                    state_json TEXT
                )
                """
            )
            conn.commit()
    except Exception as exc:
        logger.warning("SQLite init_db failed: %s", exc)


def save_run_state(state: dict[str, Any]) -> None:
    """Persist or update a research run in SQLite."""
    run_id = str(state.get("run_id") or "").strip()
    if not run_id:
        return

    init_db()
    now = datetime.now(timezone.utc).isoformat()
    selected_cand = state.get("selected_candidate") or {}
    selected_title = (
        selected_cand.get("title", "")
        if isinstance(selected_cand, dict)
        else str(selected_cand or "")
    )

    retrieval_stats = state.get("retrieval_stats") or {}
    counts = {
        "discovered": retrieval_stats.get("discovered_count", 0),
        "unique": retrieval_stats.get("unique_count", 0),
        "selected": len(state.get("literature_papers") or []),
        "evidence": len(state.get("structured_evidence") or state.get("retrieved_evidence") or []),
        "gaps": len(state.get("candidate_gaps") or []),
        "candidates": len(state.get("candidate_directions") or []),
    }

    try:
        state_json = json.dumps(state, default=str, ensure_ascii=False)
        with _get_conn() as conn:
            conn.execute(
                """
                INSERT INTO research_runs (
                    run_id, topic, domain, objective, mode, status,
                    created_at, updated_at, counts_json, selected_candidate,
                    report_path, pdf_path, state_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    topic = excluded.topic,
                    domain = excluded.domain,
                    objective = excluded.objective,
                    mode = excluded.mode,
                    status = excluded.status,
                    updated_at = excluded.updated_at,
                    counts_json = excluded.counts_json,
                    selected_candidate = excluded.selected_candidate,
                    report_path = excluded.report_path,
                    pdf_path = excluded.pdf_path,
                    state_json = excluded.state_json
                """,
                (
                    run_id,
                    str(state.get("research_query") or ""),
                    str(state.get("domain") or ""),
                    str(state.get("objective") or ""),
                    str(state.get("research_mode") or "deep"),
                    str(state.get("status") or ""),
                    str(state.get("created_at") or now),
                    str(state.get("updated_at") or now),
                    json.dumps(counts),
                    selected_title,
                    str(state.get("report_path") or ""),
                    str(state.get("pdf_path") or ""),
                    state_json,
                ),
            )
            conn.commit()
    except Exception as exc:
        logger.warning("Failed to persist run %s to SQLite: %s", run_id, exc)


def load_run_state(run_id: str) -> dict[str, Any] | None:
    """Load a persisted research run by run_id."""
    if not DB_PATH.exists():
        return None
    try:
        with _get_conn() as conn:
            row = conn.execute(
                "SELECT state_json FROM research_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if row and row["state_json"]:
                return json.loads(row["state_json"])
    except Exception as exc:
        logger.warning("Failed to load run %s from SQLite: %s", run_id, exc)
    return None


def list_persisted_runs(limit: int = 50) -> list[dict[str, Any]]:
    """List persisted runs (lightweight metadata, newest first)."""
    if not DB_PATH.exists():
        return []
    try:
        with _get_conn() as conn:
            rows = conn.execute(
                """
                SELECT run_id, topic, domain, objective, mode, status,
                       created_at, updated_at, counts_json, selected_candidate,
                       report_path, pdf_path
                FROM research_runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                try:
                    item["counts"] = json.loads(item.pop("counts_json") or "{}")
                except Exception:
                    item["counts"] = {}
                out.append(item)
            return out
    except Exception as exc:
        logger.warning("Failed to list persisted runs: %s", exc)
        return []


def delete_persisted_run(run_id: str) -> bool:
    """Delete a persisted run from SQLite."""
    if not DB_PATH.exists():
        return False
    try:
        with _get_conn() as conn:
            cur = conn.execute(
                "DELETE FROM research_runs WHERE run_id = ?",
                (run_id,),
            )
            conn.commit()
            return cur.rowcount > 0
    except Exception as exc:
        logger.warning("Failed to delete run %s: %s", run_id, exc)
        return False
