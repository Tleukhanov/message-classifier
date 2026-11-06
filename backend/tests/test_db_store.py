"""Tests for database path resolution and initialization."""

import sqlite3
from pathlib import Path

from app.db.store import db_path, init_db

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def test_db_path_with_absolute_path_returns_same_path(tmp_path):
    absolute_path = tmp_path / "database.sqlite3"

    assert db_path(absolute_path) == absolute_path


def test_db_path_with_backend_prefix_stays_inside_repository_backend():
    expected_path = REPOSITORY_ROOT / "backend" / "data" / "x.db"

    assert db_path("backend/data/x.db") == expected_path


def test_db_path_with_data_prefix_points_to_backend_data():
    expected_path = REPOSITORY_ROOT / "backend" / "data" / "x.db"

    assert db_path("data/x.db") == expected_path


def test_init_db_creates_database_and_both_tables(tmp_path):
    database_path = tmp_path / "database.sqlite3"

    init_db(database_path)

    assert database_path.is_file()
    with sqlite3.connect(database_path) as connection:
        names = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
    assert {"messages", "predictions"} <= names

    init_db(database_path)
