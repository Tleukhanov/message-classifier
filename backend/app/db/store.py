import sqlite3 
from pathlib import Path

from app import config

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
SCHEMA_PATH = Path(__file__).with_name("schema.sql")

def db_path(path: str | None = None) -> str:
    candidate = path or config.settings.database_path
    #проверяю на абсолюта
    if candidate.is_absolute():
        return str(candidate)
    if Path(candidate).parts[0] == "backend":
        return str(REPOSITORY_ROOT / candidate)
    return str(REPOSITORY_ROOT / "backend" / candidate)

def init_db(path: str | None = None) -> None:
    """Initialize the database."""
    resolved_path = db_path(path)
    with sqlite3.connect(resolved_path) as conn:
        with open(SCHEMA_PATH, encoding="utf-8" ) as f:
            conn.executescript(f.read())
            return resolved_path