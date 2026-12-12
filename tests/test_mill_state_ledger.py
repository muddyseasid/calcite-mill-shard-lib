"""Unit tests for mill_state_ledger SQLite WAL persistence and rollback fencing."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from calcite_mill_shard.mill_state_ledger import (
    IdempotencyConflictError,
    LedgerConcurrencyError,
    MillStateLedgerService,
    VersionNotFoundError,
)


class TestMillStateLedger(unittest.TestCase):
    """Tests for WAL mode, BEGIN IMMEDIATE epoch concurrency, idempotency, and rollback."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._db_file = str(Path(self._tmp.name) / "mill_ledger.sqlite3")
        self.ledger = MillStateLedgerService(db_path=self._db_file)
        self.ledger.ensure_genesis(weights_json='{"w_bias":"10.0"}', norm_anchors_json="{}")

    def tearDown(self) -> None:
        self.ledger.close()
        self._tmp.cleanup()

    def test_file_backed_sqlite_enables_wal_journal_mode(self) -> None:
        self.assertEqual(self.ledger.journal_mode, "wal")
        self.assertEqual(self.ledger.current_head(), (0, 0))

    def test_commit_batch_advances_version_and_epoch(self) -> None:
        out = self.ledger.commit_batch(
            batch_key="k1",
            payload_hash="h1",
            expected_epoch=0,
            record_count=12,
            weights_json='{"w_bias":"9.9"}',
            step_count=1,
            norm_anchors_json='{"W1":{"d97_um":"10.0"}}',
            summary_json='{"d97_mean":"10.0"}',
        )
        self.assertEqual(out.version_id, 1)
        self.assertEqual(out.epoch, 1)
        self.assertFalse(out.replayed)
        self.assertEqual(self.ledger.current_head(), (1, 1))

    def test_idempotent_replay_returns_existing_without_bumping_epoch(self) -> None:
        first = self.ledger.commit_batch(
            batch_key="k-idem",
            payload_hash="hash-same",
            expected_epoch=0,
            record_count=8,
            weights_json='{"w_bias":"9.8"}',
            step_count=1,
            norm_anchors_json="{}",
            summary_json="{}",
        )
        replay = self.ledger.commit_batch(
            batch_key="k-idem",
            payload_hash="hash-same",
            expected_epoch=0,
            record_count=8,
            weights_json='{"w_bias":"9.8"}',
            step_count=1,
            norm_anchors_json="{}",
            summary_json="{}",
        )
        self.assertTrue(replay.replayed)
        self.assertEqual(replay.version_id, first.version_id)
        self.assertEqual(self.ledger.current_head(), (1, 1))

    def test_idempotency_conflict_raises_on_different_payload_hash(self) -> None:
        self.ledger.commit_batch(
            batch_key="k-dup",
            payload_hash="hash-a",
            expected_epoch=0,
            record_count=4,
            weights_json="{}",
            step_count=1,
            norm_anchors_json="{}",
            summary_json="{}",
        )
        with self.assertRaises(IdempotencyConflictError):
            self.ledger.commit_batch(
                batch_key="k-dup",
                payload_hash="hash-b",
                expected_epoch=1,
                record_count=4,
                weights_json="{}",
                step_count=2,
                norm_anchors_json="{}",
                summary_json="{}",
            )

    def test_optimistic_epoch_mismatch_raises_concurrency_error(self) -> None:
        self.ledger.commit_batch(
            batch_key="k1",
            payload_hash="h1",
            expected_epoch=0,
            record_count=4,
            weights_json="{}",
            step_count=1,
            norm_anchors_json="{}",
            summary_json="{}",
        )
        with self.assertRaises(LedgerConcurrencyError):
            self.ledger.commit_batch(
                batch_key="k2",
                payload_hash="h2",
                expected_epoch=0,
                record_count=4,
                weights_json="{}",
                step_count=2,
                norm_anchors_json="{}",
                summary_json="{}",
            )

    def test_record_retraction_persists_and_bumps_epoch(self) -> None:
        self.ledger.commit_batch(
            batch_key="k1",
            payload_hash="h1",
            expected_epoch=0,
            record_count=8,
            weights_json="{}",
            step_count=1,
            norm_anchors_json="{}",
            summary_json="{}",
        )
        rec = self.ledger.record_retraction("W3", "k1", "sensor_purge", expected_epoch=1)
        self.assertEqual(rec.wheel_ch, "W3")
        self.assertEqual(self.ledger.current_head(), (1, 2))
        self.assertEqual(len(self.ledger.snapshot().retractions), 1)

    def test_rollback_marks_newer_versions_and_bumps_epoch(self) -> None:
        self.ledger.commit_batch(
            batch_key="k1",
            payload_hash="h1",
            expected_epoch=0,
            record_count=6,
            weights_json='{"w_bias":"9.5"}',
            step_count=1,
            norm_anchors_json='{"W1":{"d97_um":"9.5"}}',
            summary_json="{}",
        )
        self.ledger.commit_batch(
            batch_key="k2",
            payload_hash="h2",
            expected_epoch=1,
            record_count=6,
            weights_json='{"w_bias":"9.1"}',
            step_count=2,
            norm_anchors_json='{"W1":{"d97_um":"9.1"}}',
            summary_json="{}",
        )
        rb = self.ledger.rollback_to_version(target_version=1)
        self.assertEqual(rb.target_version, 1)
        self.assertEqual(rb.rolled_back_versions, (2,))
        self.assertEqual(rb.new_epoch, 3)
        self.assertEqual(rb.restored_weights_json, '{"w_bias":"9.5"}')
        self.assertEqual(self.ledger.current_head(), (1, 3))

        with self.assertRaises(VersionNotFoundError):
            self.ledger.rollback_to_version(target_version=2)

    def test_commit_retains_canonical_payload_for_recompute(self) -> None:
        self.ledger.commit_batch(
            batch_key="payload-1",
            payload_hash="h-payload",
            expected_epoch=0,
            record_count=4,
            weights_json="{}",
            step_count=1,
            norm_anchors_json="{}",
            summary_json='{"fold_digest":"d1"}',
            calibration_version="calib-v2",
            canonical_payload_json='{"frames":[]}',
            cutoff_ts_ms=12345,
            retracted_channels_json='["W3"]',
        )
        rec = self.ledger.get_batch_payload("payload-1")
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec.calibration_version, "calib-v2")
        self.assertEqual(rec.cutoff_ts_ms, 12345)
        self.assertEqual(json.loads(rec.retracted_channels_json), ["W3"])
        snap = self.ledger.snapshot()
        run = next(r for r in snap.runs if r.batch_key == "payload-1")
        self.assertEqual(run.calibration_version, "calib-v2")
        self.assertEqual([p.batch_key for p in snap.payloads], ["payload-1"])

    def test_release_decision_is_persisted_with_evidence(self) -> None:
        record = self.ledger.record_release_decision(
            decision="ROLLBACK",
            scope="all_lines",
            trial_count=2,
            lines_json='["VRM-A", "VRM-B"]',
            guardrails_json='{"max_reject_ratio": "0.02"}',
            evidence_json='{"trials": []}',
            rationale="version_pin failed on VRM-A",
        )
        self.assertEqual(record.decision, "ROLLBACK")
        snap = self.ledger.snapshot()
        self.assertEqual(len(snap.release_decisions), 1)
        self.assertEqual(snap.release_decisions[0].decision_id, record.decision_id)
        self.assertIn("version_pin", snap.release_decisions[0].rationale)


if __name__ == "__main__":
    unittest.main()
