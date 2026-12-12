"""SQLite WAL ledger with BEGIN IMMEDIATE optimistic epoch concurrency."""

from __future__ import annotations

import sqlite3
import threading
import time

from calcite_mill_shard.mill_state_ledger.contracts import (
    BatchPayloadRecord,
    ClassifierRunRecord,
    CommitBatchOutcome,
    IdempotencyConflictError,
    LedgerConcurrencyError,
    LedgerSnapshot,
    MillVersionRecord,
    ReleaseDecisionRecord,
    RetractedChannelRecord,
    RollbackOutcome,
    VersionNotFoundError,
)

DDL_STATEMENTS = (
    "CREATE TABLE IF NOT EXISTS ledger_meta (id INTEGER PRIMARY KEY CHECK (id = 1), active_version INTEGER NOT NULL, current_epoch INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS mill_versions (version_id INTEGER PRIMARY KEY, parent_version INTEGER NOT NULL, epoch INTEGER NOT NULL, batch_key TEXT NOT NULL, payload_hash TEXT NOT NULL, weights_json TEXT NOT NULL, step_count INTEGER NOT NULL, norm_anchors_json TEXT NOT NULL, status TEXT NOT NULL, created_at_ms INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS classifier_runs (batch_key TEXT PRIMARY KEY, version_id INTEGER NOT NULL, epoch INTEGER NOT NULL, payload_hash TEXT NOT NULL, record_count INTEGER NOT NULL, summary_json TEXT NOT NULL, status TEXT NOT NULL, created_at_ms INTEGER NOT NULL, calibration_version TEXT NOT NULL DEFAULT 'legacy-v1')",
    "CREATE TABLE IF NOT EXISTS retracted_channels (retraction_id INTEGER PRIMARY KEY AUTOINCREMENT, wheel_ch TEXT NOT NULL, batch_key TEXT NOT NULL, reason TEXT NOT NULL, applied_version INTEGER NOT NULL, created_at_ms INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS batch_payloads (batch_key TEXT PRIMARY KEY, calibration_version TEXT NOT NULL, cutoff_ts_ms INTEGER NOT NULL, retracted_channels_json TEXT NOT NULL, canonical_payload_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS release_decisions (decision_id INTEGER PRIMARY KEY AUTOINCREMENT, decided_at_ms INTEGER NOT NULL, decision TEXT NOT NULL, scope TEXT NOT NULL, trial_count INTEGER NOT NULL, lines_json TEXT NOT NULL, guardrails_json TEXT NOT NULL, evidence_json TEXT NOT NULL, rationale TEXT NOT NULL)",
)


def _column_names(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(row["name"]) for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}


class MillStateLedgerService:
    """Persists mill versions, classifier runs, and retractions in SQLite WAL."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None, timeout=5.0)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._init_schema()

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> str:
        with self._lock:
            mode_row = self._conn.execute("PRAGMA journal_mode=WAL").fetchone()
            mode = str(mode_row[0]).lower() if mode_row else "unknown"
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for stmt in DDL_STATEMENTS:
                    self._conn.execute(stmt)
                # Migrate ledger files created before calibration-version fencing.
                if "calibration_version" not in _column_names(self._conn, "classifier_runs"):
                    self._conn.execute(
                        "ALTER TABLE classifier_runs ADD COLUMN calibration_version TEXT NOT NULL DEFAULT 'legacy-v1'"
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return mode

    def ensure_genesis(self, weights_json: str, norm_anchors_json: str = "{}") -> tuple[int, int]:
        """Ensure version 0 / epoch 0 genesis checkpoint exists."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                meta = self._conn.execute("SELECT active_version, current_epoch FROM ledger_meta WHERE id = 1").fetchone()
                if meta is not None:
                    self._conn.execute("COMMIT")
                    return int(meta["active_version"]), int(meta["current_epoch"])
                now_ms = int(time.time() * 1000)
                self._conn.execute(
                    "INSERT INTO mill_versions VALUES (0, 0, 0, 'genesis', 'genesis', ?, 0, ?, 'ACTIVE', ?)",
                    (weights_json, norm_anchors_json, now_ms),
                )
                self._conn.execute("INSERT INTO ledger_meta VALUES (1, 0, 0)")
                self._conn.execute("COMMIT")
                return 0, 0
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def current_head(self) -> tuple[int, int]:
        """Return (active_version, current_epoch)."""
        with self._lock:
            row = self._conn.execute("SELECT active_version, current_epoch FROM ledger_meta WHERE id = 1").fetchone()
            return (0, 0) if row is None else (int(row["active_version"]), int(row["current_epoch"]))

    def commit_batch(
        self,
        batch_key: str,
        payload_hash: str,
        expected_epoch: int,
        record_count: int,
        weights_json: str,
        step_count: int,
        norm_anchors_json: str,
        summary_json: str,
        calibration_version: str = "legacy-v1",
        canonical_payload_json: str | None = None,
        cutoff_ts_ms: int = 0,
        retracted_channels_json: str = "[]",
    ) -> CommitBatchOutcome:
        """Atomically commit a batch with idempotency and optimistic epoch fencing."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT version_id, epoch, payload_hash FROM classifier_runs WHERE batch_key = ?",
                    (batch_key,),
                ).fetchone()
                if existing is not None:
                    if str(existing["payload_hash"]) == payload_hash:
                        self._conn.execute("COMMIT")
                        return CommitBatchOutcome(int(existing["version_id"]), int(existing["epoch"]), batch_key, True, "REPLAYED")
                    self._conn.execute("ROLLBACK")
                    raise IdempotencyConflictError(f"batch_key={batch_key} payload hash mismatch")

                meta = self._conn.execute("SELECT active_version, current_epoch FROM ledger_meta WHERE id = 1").fetchone()
                if meta is None:
                    self._conn.execute("ROLLBACK")
                    raise LedgerConcurrencyError("ledger genesis not initialized")
                active_ver, current_epoch = int(meta["active_version"]), int(meta["current_epoch"])
                if current_epoch != expected_epoch:
                    self._conn.execute("ROLLBACK")
                    raise LedgerConcurrencyError(f"epoch mismatch: expected={expected_epoch}, actual={current_epoch}")

                max_row = self._conn.execute("SELECT COALESCE(MAX(version_id), 0) AS max_v FROM mill_versions").fetchone()
                next_ver, next_epoch = int(max_row["max_v"]) + 1, current_epoch + 1
                now_ms = int(time.time() * 1000)

                self._conn.execute(
                    "INSERT INTO mill_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?)",
                    (next_ver, active_ver, next_epoch, batch_key, payload_hash, weights_json, step_count, norm_anchors_json, now_ms),
                )
                self._conn.execute(
                    "INSERT INTO classifier_runs VALUES (?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?)",
                    (batch_key, next_ver, next_epoch, payload_hash, record_count, summary_json, now_ms, calibration_version),
                )
                if canonical_payload_json is not None:
                    self._conn.execute(
                        "INSERT INTO batch_payloads VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            batch_key, calibration_version, cutoff_ts_ms,
                            retracted_channels_json, canonical_payload_json, now_ms,
                        ),
                    )
                self._conn.execute("UPDATE ledger_meta SET active_version = ?, current_epoch = ? WHERE id = 1", (next_ver, next_epoch))
                self._conn.execute("COMMIT")
                return CommitBatchOutcome(next_ver, next_epoch, batch_key, False, "COMMITTED")
            except (IdempotencyConflictError, LedgerConcurrencyError):
                raise
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_batch_payload(self, batch_key: str) -> BatchPayloadRecord | None:
        """Return the retained canonical payload snapshot for a batch key."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM batch_payloads WHERE batch_key = ?", (batch_key,)
            ).fetchone()
            return None if row is None else self._hydrate_payload(row)

    def record_release_decision(
        self,
        decision: str,
        scope: str,
        trial_count: int,
        lines_json: str,
        guardrails_json: str,
        evidence_json: str,
        rationale: str,
    ) -> ReleaseDecisionRecord:
        """Persist the system-adjudicated ramp/rollback decision and its evidence."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                now_ms = int(time.time() * 1000)
                cur = self._conn.execute(
                    "INSERT INTO release_decisions (decided_at_ms, decision, scope, trial_count, lines_json, guardrails_json, evidence_json, rationale) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (now_ms, decision, scope, trial_count, lines_json, guardrails_json, evidence_json, rationale),
                )
                self._conn.execute("COMMIT")
                return ReleaseDecisionRecord(
                    int(cur.lastrowid or 0), now_ms, decision, scope, trial_count,
                    lines_json, guardrails_json, evidence_json, rationale,
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    @staticmethod
    def _hydrate_payload(row: sqlite3.Row) -> BatchPayloadRecord:
        return BatchPayloadRecord(
            batch_key=str(row["batch_key"]),
            calibration_version=str(row["calibration_version"]),
            cutoff_ts_ms=int(row["cutoff_ts_ms"]),
            retracted_channels_json=str(row["retracted_channels_json"]),
            canonical_payload_json=str(row["canonical_payload_json"]),
            created_at_ms=int(row["created_at_ms"]),
        )

    def record_retraction(
        self, wheel_ch: str, batch_key: str, reason: str, expected_epoch: int
    ) -> RetractedChannelRecord:
        """Persist a late wheel channel retraction and advance ledger epoch."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                meta = self._conn.execute("SELECT active_version, current_epoch FROM ledger_meta WHERE id = 1").fetchone()
                if meta is None:
                    self._conn.execute("ROLLBACK")
                    raise LedgerConcurrencyError("ledger genesis not initialized")
                active_ver, current_epoch = int(meta["active_version"]), int(meta["current_epoch"])
                if current_epoch != expected_epoch:
                    self._conn.execute("ROLLBACK")
                    raise LedgerConcurrencyError(f"retraction epoch mismatch: expected={expected_epoch}, actual={current_epoch}")
                now_ms = int(time.time() * 1000)
                cur = self._conn.execute(
                    "INSERT INTO retracted_channels (wheel_ch, batch_key, reason, applied_version, created_at_ms) VALUES (?, ?, ?, ?, ?)",
                    (wheel_ch, batch_key, reason, active_ver, now_ms),
                )
                self._conn.execute("UPDATE ledger_meta SET current_epoch = ? WHERE id = 1", (current_epoch + 1,))
                self._conn.execute("COMMIT")
                return RetractedChannelRecord(int(cur.lastrowid or 0), wheel_ch, batch_key, reason, active_ver, now_ms)
            except LedgerConcurrencyError:
                raise
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_to_version(self, target_version: int, expected_epoch: int | None = None) -> RollbackOutcome:
        """Roll back ledger head to target_version and bump epoch to fence writers."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                meta = self._conn.execute("SELECT active_version, current_epoch FROM ledger_meta WHERE id = 1").fetchone()
                if meta is None:
                    self._conn.execute("ROLLBACK")
                    raise VersionNotFoundError("ledger has no versions")
                prev_ver, current_epoch = int(meta["active_version"]), int(meta["current_epoch"])
                if expected_epoch is not None and current_epoch != expected_epoch:
                    self._conn.execute("ROLLBACK")
                    raise LedgerConcurrencyError(f"rollback epoch mismatch: expected={expected_epoch}, actual={current_epoch}")

                target = self._conn.execute(
                    "SELECT version_id, weights_json, step_count, norm_anchors_json, status FROM mill_versions WHERE version_id = ?",
                    (target_version,),
                ).fetchone()
                if target is None or str(target["status"]) != "ACTIVE":
                    self._conn.execute("ROLLBACK")
                    raise VersionNotFoundError(f"active version {target_version} not found for rollback")

                stale_rows = self._conn.execute(
                    "SELECT version_id FROM mill_versions WHERE version_id > ? AND status = 'ACTIVE' ORDER BY version_id ASC",
                    (target_version,),
                ).fetchall()
                rolled_back = tuple(int(r["version_id"]) for r in stale_rows)
                self._conn.execute("UPDATE mill_versions SET status = 'ROLLED_BACK' WHERE version_id > ?", (target_version,))
                self._conn.execute("UPDATE classifier_runs SET status = 'ROLLED_BACK' WHERE version_id > ?", (target_version,))
                new_epoch = current_epoch + 1
                self._conn.execute("UPDATE ledger_meta SET active_version = ?, current_epoch = ? WHERE id = 1", (target_version, new_epoch))
                self._conn.execute("COMMIT")
                return RollbackOutcome(
                    target_version, prev_ver, new_epoch, rolled_back,
                    str(target["weights_json"]), int(target["step_count"]), str(target["norm_anchors_json"]),
                )
            except (LedgerConcurrencyError, VersionNotFoundError):
                raise
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def snapshot(self) -> LedgerSnapshot:
        """Read a consistent snapshot of all ledger tables."""
        with self._lock:
            active_ver, current_epoch = self.current_head()
            ver_rows = self._conn.execute("SELECT * FROM mill_versions ORDER BY version_id ASC").fetchall()
            run_rows = self._conn.execute("SELECT * FROM classifier_runs ORDER BY version_id ASC, batch_key ASC").fetchall()
            ret_rows = self._conn.execute("SELECT * FROM retracted_channels ORDER BY retraction_id ASC").fetchall()
            payload_rows = self._conn.execute("SELECT * FROM batch_payloads ORDER BY batch_key ASC").fetchall()
            decision_rows = self._conn.execute("SELECT * FROM release_decisions ORDER BY decision_id ASC").fetchall()
            return LedgerSnapshot(
                active_version=active_ver,
                current_epoch=current_epoch,
                journal_mode=self._journal_mode,
                versions=tuple(
                    MillVersionRecord(
                        int(r["version_id"]), int(r["parent_version"]), int(r["epoch"]), str(r["batch_key"]),
                        str(r["payload_hash"]), str(r["weights_json"]), int(r["step_count"]),
                        str(r["norm_anchors_json"]), str(r["status"]), int(r["created_at_ms"]),
                    )
                    for r in ver_rows
                ),
                runs=tuple(
                    ClassifierRunRecord(
                        str(r["batch_key"]), int(r["version_id"]), int(r["epoch"]), str(r["payload_hash"]),
                        int(r["record_count"]), str(r["summary_json"]), str(r["status"]), int(r["created_at_ms"]),
                        str(r["calibration_version"]),
                    )
                    for r in run_rows
                ),
                retractions=tuple(
                    RetractedChannelRecord(
                        int(r["retraction_id"]), str(r["wheel_ch"]), str(r["batch_key"]),
                        str(r["reason"]), int(r["applied_version"]), int(r["created_at_ms"]),
                    )
                    for r in ret_rows
                ),
                payloads=tuple(self._hydrate_payload(r) for r in payload_rows),
                release_decisions=tuple(
                    ReleaseDecisionRecord(
                        int(r["decision_id"]), int(r["decided_at_ms"]), str(r["decision"]), str(r["scope"]),
                        int(r["trial_count"]), str(r["lines_json"]), str(r["guardrails_json"]),
                        str(r["evidence_json"]), str(r["rationale"]),
                    )
                    for r in decision_rows
                ),
            )
