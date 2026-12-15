"""Shared helpers: where the dataset lives and how to read it safely.

Design decision (beginner note):
    Every SQLite file is opened with ``mode=ro`` (read-only). Even if a bug
    tried to write, SQLite would refuse, so the original dataset cannot be
    modified by these tools.
"""

from __future__ import annotations

import os
import sqlite3
from functools import lru_cache
from pathlib import Path

# code/tools/db.py -> code/tools -> code -> repository root
REPO_ROOT = Path(__file__).resolve().parents[2]


def dataset_dir() -> Path:
    """Return the dataset folder. Override with the DATASET_DIR env variable."""
    return Path(os.environ.get("DATASET_DIR", REPO_ROOT / "dataset")).resolve()


@lru_cache(maxsize=None)
def _connect(db_name: str) -> sqlite3.Connection:
    path = dataset_dir() / f"{db_name}.sqlite"
    if not path.exists():
        raise FileNotFoundError(f"Missing database: {path}")
    # as_uri() gives file:///C:/... which SQLite understands on every OS.
    con = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def query(db_name: str, sql: str, params: tuple | list = ()) -> list[dict]:
    """Run a SELECT against one dataset database and return plain dicts."""
    return [dict(row) for row in _connect(db_name).execute(sql, tuple(params)).fetchall()]


def placeholders(values) -> str:
    """Return '?,?,?' for an IN (...) clause with len(values) items."""
    return ",".join("?" for _ in values) or "NULL"
