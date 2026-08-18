"""Shared SQLite connection hardening for local single-process stores."""

import sqlite3
from contextlib import suppress
from pathlib import Path

SQLITE_BUSY_TIMEOUT_MS = 10_000


def connect_sqlite(database_path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(database_path, timeout=SQLITE_BUSY_TIMEOUT_MS / 1000)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute(f"PRAGMA busy_timeout = {SQLITE_BUSY_TIMEOUT_MS}")
    with suppress(sqlite3.DatabaseError):
        connection.execute("PRAGMA journal_mode = WAL")
    return connection
