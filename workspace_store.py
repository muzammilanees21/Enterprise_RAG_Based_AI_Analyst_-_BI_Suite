"""Persistent Enterprise Workspace Store (SQLite).

Stores cross-refresh application data in `data/app_audit.db`:
1. Query Audit Log (`audit_logs`) — every AI query, SQL, latency, status, tables touched
2. Saved Workspaces / Bookmarks (`saved_bookmarks`) — saved questions, SQL, insights
3. Semantic Layer / Business Glossary (`business_glossary`) — official KPI formulas
4. Scheduled Automated Reports (`scheduled_reports`) — cron/email/Slack report jobs
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import WORKSPACE_DB_PATH


def _get_conn(db_path: Optional[Path] = None) -> sqlite3.Connection:
    target = Path(db_path or WORKSPACE_DB_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=15)
    conn.row_factory = sqlite3.Row
    return conn


def init_workspace_store(db_path: Optional[Path] = None) -> None:
    """Create tables if they do not exist."""
    with _get_conn(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                username TEXT NOT NULL DEFAULT 'local_user',
                db_name TEXT NOT NULL DEFAULT '',
                source_module TEXT NOT NULL DEFAULT 'Analyst Chat',
                prompt TEXT NOT NULL,
                sql_text TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'Success',
                latency_ms REAL,
                tables_used TEXT NOT NULL DEFAULT '[]',
                summary TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS saved_bookmarks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                username TEXT NOT NULL DEFAULT 'local_user',
                db_name TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL,
                item_type TEXT NOT NULL DEFAULT 'query',
                prompt TEXT NOT NULL DEFAULT '',
                sql_text TEXT NOT NULL DEFAULT '',
                notes TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS business_glossary (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                term TEXT NOT NULL UNIQUE,
                domain TEXT NOT NULL DEFAULT 'General',
                definition TEXT NOT NULL,
                sql_formula TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS scheduled_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                report_type TEXT NOT NULL DEFAULT 'Executive Summary',
                frequency TEXT NOT NULL DEFAULT 'Weekly',
                schedule_time TEXT NOT NULL DEFAULT '09:00',
                day_of_week TEXT NOT NULL DEFAULT 'Monday',
                channels TEXT NOT NULL DEFAULT '["Email"]',
                recipients TEXT NOT NULL DEFAULT '',
                enabled INTEGER NOT NULL DEFAULT 1,
                last_run_at TEXT,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.commit()


# ---------------------------------------------------------------------------
# 1. Persistent Query Audit Log
# ---------------------------------------------------------------------------

def log_query_event(
    *,
    prompt: str,
    source_module: str = "Analyst Chat",
    db_name: str = "",
    sql_text: str = "",
    status: str = "Success",
    latency_ms: Optional[float] = None,
    tables_used: Optional[List[str]] = None,
    summary: str = "",
    username: str = "local_user",
    db_path: Optional[Path] = None,
) -> int:
    init_workspace_store(db_path)
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    with _get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO audit_logs
                (created_at, username, db_name, source_module, prompt, sql_text, status, latency_ms, tables_used, summary)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                username or "local_user",
                db_name or "",
                source_module,
                (prompt or "")[:500],
                (sql_text or "")[:5000],
                status,
                float(latency_ms) if latency_ms is not None else None,
                json.dumps(tables_used or []),
                (summary or "")[:400],
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_audit_logs(limit: int = 200, db_name: Optional[str] = None, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    init_workspace_store(db_path)
    with _get_conn(db_path) as conn:
        if db_name:
            rows = conn.execute(
                "SELECT * FROM audit_logs WHERE db_name = ? ORDER BY id DESC LIMIT ?",
                (db_name, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
    result = []
    for r in rows:
        item = dict(r)
        try:
            item["tables_used"] = json.loads(item.get("tables_used") or "[]")
        except Exception:
            item["tables_used"] = []
        result.append(item)
    return result


def clear_audit_logs(db_path: Optional[Path] = None) -> None:
    init_workspace_store(db_path)
    with _get_conn(db_path) as conn:
        conn.execute("DELETE FROM audit_logs")
        conn.commit()


# ---------------------------------------------------------------------------
# 2. Saved Workspaces / Bookmarks
# ---------------------------------------------------------------------------

def save_bookmark(
    *,
    title: str,
    item_type: str = "query",
    prompt: str = "",
    sql_text: str = "",
    notes: str = "",
    db_name: str = "",
    username: str = "local_user",
    db_path: Optional[Path] = None,
) -> int:
    init_workspace_store(db_path)
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    with _get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO saved_bookmarks
                (created_at, username, db_name, title, item_type, prompt, sql_text, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ts, username or "local_user", db_name or "", title.strip()[:160], item_type, prompt, sql_text, notes),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_bookmarks(limit: int = 100, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    init_workspace_store(db_path)
    with _get_conn(db_path) as conn:
        rows = conn.execute("SELECT * FROM saved_bookmarks ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def delete_bookmark(bookmark_id: int, db_path: Optional[Path] = None) -> None:
    init_workspace_store(db_path)
    with _get_conn(db_path) as conn:
        conn.execute("DELETE FROM saved_bookmarks WHERE id = ?", (int(bookmark_id),))
        conn.commit()


# ---------------------------------------------------------------------------
# 3. Semantic Layer / Business Glossary
# ---------------------------------------------------------------------------

def upsert_glossary_term(
    *,
    term: str,
    definition: str,
    domain: str = "General",
    sql_formula: str = "",
    db_path: Optional[Path] = None,
) -> int:
    init_workspace_store(db_path)
    clean_term = term.strip()
    if not clean_term:
        raise ValueError("Glossary term cannot be empty.")
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    with _get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO business_glossary (term, domain, definition, sql_formula, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(term) DO UPDATE SET
                domain = excluded.domain,
                definition = excluded.definition,
                sql_formula = excluded.sql_formula,
                updated_at = excluded.updated_at
            """,
            (clean_term, domain.strip() or "General", definition.strip(), sql_formula.strip(), ts),
        )
        conn.commit()
        row = conn.execute("SELECT id FROM business_glossary WHERE term = ?", (clean_term,)).fetchone()
        return int(row["id"]) if row else 0


def list_glossary_terms(db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    init_workspace_store(db_path)
    with _get_conn(db_path) as conn:
        rows = conn.execute("SELECT * FROM business_glossary ORDER BY domain ASC, term ASC").fetchall()
    return [dict(r) for r in rows]


def delete_glossary_term(term_id: int, db_path: Optional[Path] = None) -> None:
    init_workspace_store(db_path)
    with _get_conn(db_path) as conn:
        conn.execute("DELETE FROM business_glossary WHERE id = ?", (int(term_id),))
        conn.commit()


def build_glossary_prompt_context(db_path: Optional[Path] = None) -> str:
    """Format active company glossary terms for injection into LLM SQL prompts."""
    terms = list_glossary_terms(db_path)
    if not terms:
        return ""
    lines = ["", "### Official Company Business Glossary / Semantic Layer (MUST FOLLOW):"]
    for t in terms:
        formula = f" | Formula Hint: `{t['sql_formula']}`" if t.get("sql_formula") else ""
        lines.append(f"- **{t['term']}** ({t['domain']}): {t['definition']}{formula}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. Scheduled Automated Reports
# ---------------------------------------------------------------------------

def save_scheduled_report(
    *,
    name: str,
    report_type: str = "Executive Summary",
    frequency: str = "Weekly",
    schedule_time: str = "09:00",
    day_of_week: str = "Monday",
    channels: Optional[List[str]] = None,
    recipients: str = "",
    enabled: bool = True,
    db_path: Optional[Path] = None,
) -> int:
    init_workspace_store(db_path)
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    with _get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO scheduled_reports
                (name, report_type, frequency, schedule_time, day_of_week, channels, recipients, enabled, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                name.strip()[:140],
                report_type,
                frequency,
                schedule_time,
                day_of_week,
                json.dumps(channels or ["Email"]),
                recipients.strip(),
                1 if enabled else 0,
                ts,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_scheduled_reports(db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    init_workspace_store(db_path)
    with _get_conn(db_path) as conn:
        rows = conn.execute("SELECT * FROM scheduled_reports ORDER BY id DESC").fetchall()
    out = []
    for r in rows:
        item = dict(r)
        try:
            item["channels"] = json.loads(item.get("channels") or '["Email"]')
        except Exception:
            item["channels"] = ["Email"]
        item["enabled"] = bool(item.get("enabled"))
        out.append(item)
    return out


def toggle_scheduled_report(schedule_id: int, enabled: bool, db_path: Optional[Path] = None) -> None:
    init_workspace_store(db_path)
    with _get_conn(db_path) as conn:
        conn.execute("UPDATE scheduled_reports SET enabled = ? WHERE id = ?", (1 if enabled else 0, int(schedule_id)))
        conn.commit()


def mark_scheduled_report_ran(schedule_id: int, db_path: Optional[Path] = None) -> None:
    init_workspace_store(db_path)
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    with _get_conn(db_path) as conn:
        conn.execute("UPDATE scheduled_reports SET last_run_at = ? WHERE id = ?", (ts, int(schedule_id)))
        conn.commit()


def delete_scheduled_report(schedule_id: int, db_path: Optional[Path] = None) -> None:
    init_workspace_store(db_path)
    with _get_conn(db_path) as conn:
        conn.execute("DELETE FROM scheduled_reports WHERE id = ?", (int(schedule_id),))
        conn.commit()
