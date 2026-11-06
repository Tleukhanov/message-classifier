"""Tests for database path resolution and initialization."""

import sqlite3
from pathlib import Path

from app.db.store import (
    db_path,
    get_recent_messages,
    init_db,
    save_message,
    save_prediction,
)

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


def test_save_message_returns_row_id_and_persists(tmp_path):
    database_path = tmp_path / "database.sqlite3"
    init_db(database_path)
    connection = sqlite3.connect(database_path)
    try:
        row_id = save_message(connection, "win free cash", "spam", "api")
        connection.commit()
        assert isinstance(row_id, int)
        assert row_id == 1
        row = connection.execute(
            "SELECT id, text, label, source FROM messages WHERE id = ?",
            (row_id,),
        ).fetchone()
        assert row == (row_id, "win free cash", "spam", "api")
    finally:
        connection.close()


def test_save_prediction_returns_row_id_and_persists(tmp_path):
    database_path = tmp_path / "database.sqlite3"
    init_db(database_path)
    connection = sqlite3.connect(database_path)
    try:
        row_id = save_prediction(
            connection,
            "hello friend",
            "ham",
            0.91,
            "v2",
        )
        connection.commit()
        assert isinstance(row_id, int)
        assert row_id == 1
        row = connection.execute(
            "SELECT id, text, predicted_label, confidence, model_version "
            "FROM predictions WHERE id = ?",
            (row_id,),
        ).fetchone()
        assert row == (row_id, "hello friend", "ham", 0.91, "v2")
    finally:
        connection.close()


def test_get_recent_messages_returns_newest_first_limited(tmp_path):
    database_path = tmp_path / "database.sqlite3"
    init_db(database_path)
    connection = sqlite3.connect(database_path)
    try:
        save_message(connection, "first", "ham", "api")
        save_message(connection, "second", "spam", "api")
        save_message(connection, "third", "ham", "api")
        connection.commit()

        rows = get_recent_messages(connection, limit=2)
        assert len(rows) == 2
        assert rows[0][1] == "third"
        assert rows[1][1] == "second"

        all_rows = get_recent_messages(connection)
        assert len(all_rows) == 3
        assert all_rows[0][1] == "third"
    finally:
        connection.close()
