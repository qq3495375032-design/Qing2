"""Structured JSONL and SQLite trace logger for deterministic auditing."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from ava_core.contracts.models import TraceRecord


class TraceLogger:
    """Persists TraceRecord entries to memory, optional JSONL, and optional SQLite."""

    def __init__(
        self,
        jsonl_path: str | Path | None = None,
        sqlite_path: str | Path | None = None,
    ) -> None:
        self.records: list[TraceRecord] = []
        self._jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        self._sqlite_path = Path(sqlite_path) if sqlite_path is not None else None
        self._conn: sqlite3.Connection | None = None

        if self._jsonl_path is not None:
            self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            self._jsonl_path.write_text("", encoding="utf-8")

        if self._sqlite_path is not None:
            self._sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self._sqlite_path))
            self._init_sqlite()

    def _init_sqlite(self) -> None:
        assert self._conn is not None
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS traces (
                run_id TEXT NOT NULL,
                recording_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                source_frame_index INTEGER,
                timestamp_relative_ms INTEGER NOT NULL,
                timebase TEXT NOT NULL,
                clock_origin TEXT NOT NULL,
                component TEXT NOT NULL,
                input_hash TEXT NOT NULL,
                output_hash TEXT NOT NULL,
                decision TEXT NOT NULL,
                latency_ms REAL,
                resource_metrics_json TEXT NOT NULL,
                code_version TEXT NOT NULL,
                config_hash TEXT NOT NULL,
                schema_version TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def log(self, record: TraceRecord) -> None:
        self.records.append(record)
        if self._jsonl_path is not None:
            with self._jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(record.model_dump_json() + "\n")
        if self._conn is not None:
            self._conn.execute(
                """
                INSERT INTO traces (
                    run_id, recording_id, seq, source_frame_index,
                    timestamp_relative_ms, timebase, clock_origin, component,
                    input_hash, output_hash, decision, latency_ms,
                    resource_metrics_json, code_version, config_hash, schema_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.run_id,
                    record.recording_id,
                    record.seq,
                    record.source_frame_index,
                    record.timestamp_relative_ms,
                    record.timebase,
                    record.clock_origin,
                    record.component,
                    record.input_hash,
                    record.output_hash,
                    record.decision,
                    record.latency_ms,
                    json.dumps(record.resource_metrics, sort_keys=True, ensure_ascii=False),
                    record.code_version,
                    record.config_hash,
                    record.schema_version,
                ),
            )
            self._conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> TraceLogger:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
