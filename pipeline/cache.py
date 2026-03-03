"""SQLite-based 3-layer cache for pipeline results.

Caches: frame hashes, evidence bundles, Cosmos responses.
Zero dependencies beyond stdlib.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = "cache.db"


class PipelineCache:
    """SQLite cache for expensive pipeline computations."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH):
        self.db_path = str(db_path)
        self._conn: sqlite3.Connection | None = None
        self._init_db()

    def _init_db(self):
        conn = self._get_conn()
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS frame_cache (
                hash TEXT PRIMARY KEY,
                data TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS evidence_cache (
                video_hash TEXT PRIMARY KEY,
                data TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cosmos_cache (
                prompt_hash TEXT PRIMARY KEY,
                response TEXT NOT NULL,
                thinking TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL
            );
        """)
        conn.commit()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self.db_path)
        return self._conn

    @staticmethod
    def hash_content(content: str | bytes) -> str:
        if isinstance(content, str):
            content = content.encode()
        return hashlib.sha256(content).hexdigest()[:16]

    # Frame cache
    def get_frame_result(self, frame_hash: str) -> dict | None:
        row = (
            self._get_conn()
            .execute("SELECT data FROM frame_cache WHERE hash = ?", (frame_hash,))
            .fetchone()
        )
        return json.loads(row[0]) if row else None

    def set_frame_result(self, frame_hash: str, data: dict):
        self._get_conn().execute(
            "INSERT OR REPLACE INTO frame_cache (hash, data, created_at) VALUES (?, ?, ?)",
            (frame_hash, json.dumps(data), time.time()),
        )
        self._get_conn().commit()

    # Evidence cache
    def get_evidence(self, video_hash: str) -> dict | None:
        row = (
            self._get_conn()
            .execute("SELECT data FROM evidence_cache WHERE video_hash = ?", (video_hash,))
            .fetchone()
        )
        return json.loads(row[0]) if row else None

    def set_evidence(self, video_hash: str, data: dict):
        self._get_conn().execute(
            "INSERT OR REPLACE INTO evidence_cache (video_hash, data, created_at) VALUES (?, ?, ?)",
            (video_hash, json.dumps(data), time.time()),
        )
        self._get_conn().commit()

    # Cosmos response cache
    def get_cosmos_response(self, prompt_hash: str) -> dict | None:
        row = (
            self._get_conn()
            .execute(
                "SELECT response, thinking FROM cosmos_cache WHERE prompt_hash = ?",
                (prompt_hash,),
            )
            .fetchone()
        )
        if row:
            return {"response": row[0], "thinking": row[1]}
        return None

    def set_cosmos_response(self, prompt_hash: str, response: str, thinking: str = ""):
        self._get_conn().execute(
            "INSERT OR REPLACE INTO cosmos_cache (prompt_hash, response, thinking, created_at) "
            "VALUES (?, ?, ?, ?)",
            (prompt_hash, response, thinking, time.time()),
        )
        self._get_conn().commit()

    def clear(self):
        conn = self._get_conn()
        conn.executescript("""
            DELETE FROM frame_cache;
            DELETE FROM evidence_cache;
            DELETE FROM cosmos_cache;
        """)
        conn.commit()

    def stats(self) -> dict:
        conn = self._get_conn()
        return {
            "frames": conn.execute("SELECT COUNT(*) FROM frame_cache").fetchone()[0],
            "evidence": conn.execute("SELECT COUNT(*) FROM evidence_cache").fetchone()[0],
            "cosmos": conn.execute("SELECT COUNT(*) FROM cosmos_cache").fetchone()[0],
        }

    def close(self):
        if self._conn:
            self._conn.close()
            self._conn = None
