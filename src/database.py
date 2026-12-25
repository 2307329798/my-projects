"""Store application predictions separately from the research dataset."""
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd

from .data_loader import ROOT

DATABASE_PATH = ROOT / "data" / "history.sqlite3"


@contextmanager
def connect():
    path = os.environ.get("RUMOR_HISTORY_DB", str(DATABASE_PATH))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    try:
        with connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY,
                    text TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    model TEXT NOT NULL,
                    recognized_at TEXT NOT NULL,
                    mode TEXT NOT NULL CHECK (mode IN ('单条', '批量'))
                )
            """)
            connection.execute("CREATE INDEX IF NOT EXISTS history_time ON history(recognized_at)")
            yield connection
    finally:
        connection.close()


def save_predictions(records, model, mode):
    timestamp = datetime.now().isoformat(sep=" ", timespec="seconds")
    parameters = [
        (text, prediction, model, timestamp, mode) for text, prediction in records
    ]
    if parameters:
        with connect() as connection:
            connection.executemany(
                "INSERT INTO history(text, prediction, model, recognized_at, mode) VALUES (?, ?, ?, ?, ?)",
                parameters,
            )
    return timestamp


def history(prediction=None, keyword="", start=None, end=None):
    clauses, values = [], []
    for condition, value in (
        ("prediction = ?", prediction),
        ("instr(text, ?) > 0", keyword),
        ("recognized_at >= ?", start),
        ("recognized_at < ?", end),
    ):
        if value:
            clauses.append(condition)
            values.append(value)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    with connect() as connection:
        return pd.read_sql_query(
            "SELECT id, text, prediction, model, recognized_at, mode FROM history"
            + where + " ORDER BY id DESC",
            connection, params=values,
        )


def recent_activity(start):
    with connect() as connection:
        return pd.read_sql_query("""
            SELECT substr(recognized_at, 1, 10) AS day, COUNT(*) AS total
            FROM history WHERE recognized_at >= ? GROUP BY day ORDER BY day
        """, connection, params=(start,))
