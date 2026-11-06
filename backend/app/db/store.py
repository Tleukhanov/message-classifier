import sqlite3
from pathlib import Path

from app import config

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
SCHEMA_PATH = Path(__file__).with_name("schema.sql")

def db_path(path: str | Path | None = None) -> Path:
    candidate = path or config.settings.database_path
    # проверяю на абсолюта
    candidate_path = Path(candidate)
    if candidate_path.is_absolute():
        return candidate_path
    if candidate_path.parts[0] == "backend":
        return REPOSITORY_ROOT / candidate
    return REPOSITORY_ROOT / "backend" / candidate

def init_db(path: str | None = None) -> None:
    """Initialize the database."""
    resolved_path = db_path(path)
    with sqlite3.connect(resolved_path) as conn, open(
        SCHEMA_PATH, encoding="utf-8"
    ) as f:
        conn.executescript(f.read())
        return resolved_path


def save_message(conn, text: str, label: str, source: str | None = None) -> int:
    """Insert a message and return its row id."""
    cursor = conn.execute(
        "INSERT INTO messages (text, label, source) VALUES (?, ?, ?)",
        (text, label, source),
    )
    return cursor.lastrowid


def save_prediction(
    conn,
    text: str,
    predicted_label: str,
    confidence: float,
    model_version: str,
) -> int:
    """Insert a prediction and return its row id."""
    cursor = conn.execute(
        "INSERT INTO predictions "
        "(text, predicted_label, confidence, model_version) "
        "VALUES (?, ?, ?, ?)",
        (text, predicted_label, confidence, model_version),
    )
    return cursor.lastrowid


def get_recent_messages(conn, limit: int = 100) -> list:
    """Return the most recent messages, newest first."""
    rows = conn.execute(
        "SELECT id, text, label, source, created_at FROM messages "
        "ORDER BY id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return rows
