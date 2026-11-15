import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from app.case_rules import Case, compute_case_facts, parse_escalate, review_case
from app.observability import start_trace

logger = logging.getLogger("opsintel.queue")

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "review_queue.db"

Status = Literal["pending", "approved", "rejected"]


class ReviewItem(BaseModel):
    id: int
    created_at: str
    case: Case
    agent_answer: str
    reason: str
    status: Status
    reviewer: str | None = None
    reviewer_note: str | None = None


def connect(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    # Opens the database (creating the file and table if they don't exist yet).
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("""
        CREATE TABLE IF NOT EXISTS review_queue (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            case_json TEXT NOT NULL,
            agent_answer TEXT NOT NULL,
            reason TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            reviewer TEXT,
            reviewer_note TEXT
        )
    """)
    return conn


def add_to_queue(conn: sqlite3.Connection, case: Case, agent_answer: str, reason: str) -> int:
    cursor = conn.execute(
        "INSERT INTO review_queue (created_at, case_json, agent_answer, reason) VALUES (?, ?, ?, ?)",
        (datetime.now().isoformat(timespec="seconds"), case.model_dump_json(), agent_answer, reason),
    )
    conn.commit()
    return cursor.lastrowid


def _row_to_item(row: sqlite3.Row) -> ReviewItem:
    return ReviewItem(
        id=row["id"],
        created_at=row["created_at"],
        case=Case.model_validate_json(row["case_json"]),
        agent_answer=row["agent_answer"],
        reason=row["reason"],
        status=row["status"],
        reviewer=row["reviewer"],
        reviewer_note=row["reviewer_note"],
    )


def list_pending(conn: sqlite3.Connection) -> list[ReviewItem]:
    rows = conn.execute("SELECT * FROM review_queue WHERE status = 'pending' ORDER BY id").fetchall()
    return [_row_to_item(r) for r in rows]

def list_resolved(conn: sqlite3.Connection) -> list[ReviewItem]:
    rows = conn.execute("SELECT * FROM review_queue WHERE status != 'pending' ORDER BY id").fetchall()
    return [_row_to_item(r) for r in rows]



def get_item(conn: sqlite3.Connection, item_id: int) -> ReviewItem | None:
    row = conn.execute("SELECT * FROM review_queue WHERE id = ?", (item_id,)).fetchone()
    return _row_to_item(row) if row else None


def resolve(conn: sqlite3.Connection, item_id: int, decision: Status, reviewer: str, note: str = "") -> None:
    reviewer = reviewer.strip()
    note = note.strip()
    # A human records a decision. Only pending items can be resolved; decisions are never overwritten.
    if decision == "pending":
        raise ValueError("A decision must be 'approved' or 'rejected'.")
    if not reviewer:
        raise ValueError("A reviewer name is required for the audit trail.")

    cursor = conn.execute(
        "UPDATE review_queue SET status = ?, reviewer = ?, reviewer_note = ? WHERE id = ? AND status = 'pending'",
        (decision, reviewer, note, item_id),
    )
    conn.commit()
    if cursor.rowcount == 0:
        raise ValueError(f"Item {item_id} does not exist or was already resolved.")
    logger.info("case_resolved", extra={"fields": {"item_id": item_id, "decision": decision}})

def process_case(engine, case: Case, agent, conn: sqlite3.Connection) -> tuple[str, int | None]:
    # Runs the full pipeline. Escalated (or unclear) cases go to the human review queue.
    start_trace()                            # every log line for this case gets the same trace_id
    answer = review_case(engine, case, agent)
    decision = parse_escalate(answer)
    if decision is False:                    # only a clear "no" skips human review
        logger.info("case_routine")
        return answer, None

    facts = compute_case_facts(case)
    if facts.rules_fired:
        reason = " ".join(facts.rules_fired)
    elif decision is None:
        reason = "The agent's answer had no clear escalation decision."
    else:
        reason = "The agent recommended escalation."
    item_id = add_to_queue(conn, case, answer, reason)
    logger.info("case_queued", extra={"fields": {"item_id": item_id, "rules_fired": len(facts.rules_fired)}})
    return answer, item_id

