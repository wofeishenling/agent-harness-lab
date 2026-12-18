"""Deterministic batch-hash computation and SQLite trace persistence."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any


def compute_batch_hash(
    query: str,
    entity: str,
    cutoff: str,
    contract_version: str,
    context_version: str,
    model_name: str,
    corpus_fingerprint: str,
) -> str:
    """Deterministic key tying execution to PIT anchor, schema contract, and corpus state."""
    canonical = json.dumps(
        {
            "query": query,
            "entity": entity,
            "cutoff": cutoff,
            "contract_version": contract_version,
            "context_version": context_version,
            "model_name": model_name,
            "corpus_fingerprint": corpus_fingerprint,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class SQLiteTraceStore:
    """Zero-dependency SQLite store supporting deterministic replay cache hits."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS traces (
                trace_id TEXT PRIMARY KEY,
                batch_hash TEXT NOT NULL,
                entity TEXT NOT NULL,
                cutoff TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_traces_batch_hash ON traces(batch_hash)"
        )
        self._conn.commit()

    def save_trace(self, trace_dict: dict[str, Any]) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO traces (
                trace_id, batch_hash, entity, cutoff, status, created_at, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trace_dict["trace_id"],
                trace_dict["batch_hash"],
                trace_dict["entity"],
                trace_dict["cutoff"],
                trace_dict["outcome"]["status"],
                trace_dict["created_at"],
                json.dumps(trace_dict, ensure_ascii=False),
            ),
        )
        self._conn.commit()

    def get_by_batch_hash(self, batch_hash: str) -> dict[str, Any] | None:
        cur = self._conn.execute(
            "SELECT payload_json FROM traces WHERE batch_hash = ? ORDER BY created_at DESC LIMIT 1",
            (batch_hash,),
        )
        row = cur.fetchone()
        if not row:
            return None
        return json.loads(row[0])

    def list_traces(self, limit: int = 50) -> list[dict[str, Any]]:
        cur = self._conn.execute(
            "SELECT payload_json FROM traces ORDER BY created_at DESC LIMIT ?",
            (limit,),
        )
        return [json.loads(r[0]) for r in cur.fetchall()]

    def close(self) -> None:
        self._conn.close()
