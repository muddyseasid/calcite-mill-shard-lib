"""Top-level orchestrator coordinating intake, fold, gradients, drift, and ledger."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import threading

from calcite_mill_shard.agglom_drift_fence import AgglomDriftFenceService
from calcite_mill_shard.classifier_intake import (
    ClassifierIntakeService,
    IntakeWindowPolicy,
    MillTelemetryFrame,
)
from calcite_mill_shard.grinder_shard_fold import FoldBatchResult, GrinderShardFoldService
from calcite_mill_shard.micron_span_norm import MicronSpanNormService
from calcite_mill_shard.mill_state_ledger import (
    IdempotencyConflictError,
    LedgerConcurrencyError,
    MillStateLedgerService,
)
from calcite_mill_shard.powder_grad_accum import ModelWeightVector, PowderGradAccumService
from calcite_mill_shard.powder_parity_bench import PowderParityBenchService


@dataclass(frozen=True)
class PipelineConfig:
    """Runtime parameters loaded from defaults.json or explicit overrides."""

    db_path: str = ":memory:"
    shard_count: int = 4
    base_learning_rate: Decimal = Decimal("0.05")
    gradient_clip_norm: Decimal = Decimal("1.50")
    softmax_temperature: Decimal = Decimal("1.0")
    agglom_quarantine_z: Decimal = Decimal("3.2")
    drift_alert_threshold: Decimal = Decimal("0.45")
    default_target_d97_um: Decimal = Decimal("10.0")

    @classmethod
    def from_json_file(cls, path: Path, db_path: str | None = None) -> PipelineConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        mill, srv = raw.get("mill_defaults", {}), raw.get("server", {})
        return cls(
            db_path=db_path if db_path is not None else str(srv.get("db_path", ":memory:")),
            shard_count=int(mill.get("shard_count", 4)),
            base_learning_rate=Decimal(str(mill.get("base_learning_rate", "0.05"))),
            gradient_clip_norm=Decimal(str(mill.get("gradient_clip_norm", "1.50"))),
            softmax_temperature=Decimal(str(mill.get("softmax_temperature", "1.0"))),
            agglom_quarantine_z=Decimal(str(mill.get("agglom_quarantine_z", "3.2"))),
            drift_alert_threshold=Decimal(str(mill.get("drift_alert_threshold", "0.45"))),
            default_target_d97_um=Decimal(str(mill.get("default_target_d97_um", "10.0"))),
        )


class CalciteMillPipeline:
    """End-to-end vertical roller mill shard aggregation and checkpoint pipeline."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self._config = config or PipelineConfig()
        self._lock = threading.RLock()
        self._intake = ClassifierIntakeService(default_shard_count=self._config.shard_count)
        self._norm = MicronSpanNormService(initial_version=0)
        self._fold = GrinderShardFoldService()
        self._grad = PowderGradAccumService(
            base_lr=self._config.base_learning_rate, clip_norm=self._config.gradient_clip_norm, initial_version=0
        )
        self._drift = AgglomDriftFenceService(
            default_baseline_d97_um=self._config.default_target_d97_um,
            temperature=self._config.softmax_temperature,
            quarantine_z_threshold=self._config.agglom_quarantine_z,
            drift_alert_threshold=self._config.drift_alert_threshold,
            initial_version=0,
        )
        self._ledger = MillStateLedgerService(db_path=self._config.db_path)
        self._bench = PowderParityBenchService(shard_count=self._config.shard_count)
        self._last_fold: FoldBatchResult | None = None
        self._ledger.ensure_genesis(json.dumps(self._grad.weights.to_dict(), sort_keys=True), "{}")

    def close(self) -> None:
        self._ledger.close()

    def submit_batch(
        self,
        batch_key: str,
        raw_frames: Sequence[MillTelemetryFrame | Mapping[str, object]],
        cutoff_ts_ms: int,
        expected_epoch: int | None = None,
        retracted_channels: Sequence[str] = (),
        window_start_ts_ms: int = 0,
    ) -> dict[str, object]:
        """Execute causal intake, norm, shard fold, gradient step, drift fence, and commit."""
        if not batch_key or not batch_key.strip():
            raise ValueError("batch_key must be non-empty")

        with self._lock:
            active_ver, current_epoch = self._ledger.current_head()
            target_epoch = current_epoch if expected_epoch is None else expected_epoch
            policy = IntakeWindowPolicy(cutoff_ts_ms=cutoff_ts_ms, window_start_ts_ms=window_start_ts_ms, shard_count=self._config.shard_count)
            intake_res = self._intake.ingest_frames(raw_frames, policy)
            payload_hash = self._compute_payload_hash(intake_res.accepted, cutoff_ts_ms, retracted_channels)

            snap = self._ledger.snapshot()
            for existing in snap.runs:
                if existing.batch_key == batch_key:
                    if existing.payload_hash == payload_hash:
                        return {"status": "REPLAYED", "replayed": True, "batch_key": batch_key, "version_id": existing.version_id, "epoch": existing.epoch, "summary": json.loads(existing.summary_json)}
                    raise IdempotencyConflictError(f"batch_key={batch_key} already exists with different payload")

            if target_epoch != current_epoch:
                raise LedgerConcurrencyError(f"epoch mismatch: expected={target_epoch}, actual={current_epoch}")

            next_ver = max((v.version_id for v in snap.versions), default=0) + 1
            fold_res = self._fold.merge_shards([self._fold.fold_shard(sh) for sh in intake_res.shards], retracted_channels=retracted_channels)
            norm_res = self._norm.normalize_batch(intake_res.accepted, version_id=next_ver)
            for sh in intake_res.shards:
                self._grad.stage_micro_batch(sh.frames, f"{batch_key}:s{sh.shard_id}", version_id=active_ver)
            step_res = self._grad.commit_step(expected_version=active_ver, next_version=next_ver)
            drift_res = self._drift.evaluate_fold(fold_res, version_id=next_ver)

            summary = {
                "accepted_count": len(intake_res.accepted), "rejected_count": len(intake_res.rejected),
                "masked_count": intake_res.masked_count, "future_cutoff_count": intake_res.future_cutoff_count,
                "d50_mean": str(fold_res.d50_mean), "d97_mean": str(fold_res.d97_mean),
                "d97_variance": str(fold_res.d97_variance), "span_mean": str(fold_res.span_mean),
                "fold_digest": fold_res.fold_digest, "norm_digest": norm_res.norm_digest,
                "grad_step_digest": step_res.step_digest, "learning_rate": str(step_res.learning_rate),
                "was_clipped": step_res.was_clipped, "weighted_d97_um": str(drift_res.weighted_d97_um),
                "quarantined_channels": list(drift_res.quarantined_channels), "alert_triggered": drift_res.alert_triggered,
            }
            outcome = self._ledger.commit_batch(
                batch_key, payload_hash, target_epoch, len(intake_res.accepted),
                json.dumps(step_res.weights_after.to_dict(), sort_keys=True),
                step_res.step_count, json.dumps(self._norm.snapshot_anchors(), sort_keys=True),
                json.dumps(summary, sort_keys=True),
            )
            self._last_fold = fold_res
            return {"status": outcome.status, "replayed": outcome.replayed, "batch_key": outcome.batch_key, "version_id": outcome.version_id, "epoch": outcome.epoch, "summary": summary}

    def retract_channel(
        self, wheel_ch: str, batch_key: str, reason: str = "late_sensor_fault", expected_epoch: int | None = None
    ) -> dict[str, object]:
        """Record late wheel channel retraction and recompute active fold summary."""
        with self._lock:
            _, current_epoch = self._ledger.current_head()
            rec = self._ledger.record_retraction(wheel_ch, batch_key, reason, current_epoch if expected_epoch is None else expected_epoch)
            updated_digest, updated_d97 = "", "0"
            if self._last_fold is not None:
                self._last_fold = self._fold.retract_channel(self._last_fold, wheel_ch)
                updated_digest, updated_d97 = self._last_fold.fold_digest, str(self._last_fold.d97_mean)
            _, new_epoch = self._ledger.current_head()
            return {"retraction_id": rec.retraction_id, "wheel_ch": rec.wheel_ch, "batch_key": rec.batch_key, "applied_version": rec.applied_version, "epoch": new_epoch, "updated_fold_digest": updated_digest, "updated_d97_mean": updated_d97}

    def rollback_version(self, target_version: int, expected_epoch: int | None = None) -> dict[str, object]:
        """Atomically roll back ledger and fence norm, gradient, and drift modules."""
        with self._lock:
            outcome = self._ledger.rollback_to_version(target_version=target_version, expected_epoch=expected_epoch)
            restored_weights = ModelWeightVector.from_dict(json.loads(outcome.restored_weights_json))
            self._norm.reset_for_version(outcome.target_version)
            buf = self._grad.rollback_to_version(outcome.target_version, restored_weights, outcome.restored_step_count)
            self._drift.reset_to_version(outcome.target_version)
            return {
                "target_version": outcome.target_version, "previous_version": outcome.previous_version,
                "new_epoch": outcome.new_epoch, "rolled_back_versions": list(outcome.rolled_back_versions),
                "restored_step_count": outcome.restored_step_count, "discarded_staged_batches": buf.discarded_stage_count,
                "module_versions": {"norm": self._norm.active_version, "grad": self._grad.active_version, "drift": self._drift.active_version},
            }

    def get_ledger_state(self) -> dict[str, object]:
        """Return current ledger checkpoint, module fence versions, and history."""
        with self._lock:
            snap = self._ledger.snapshot()
            return {
                "active_version": snap.active_version, "current_epoch": snap.current_epoch, "journal_mode": snap.journal_mode,
                "module_versions": {"norm": self._norm.active_version, "grad": self._grad.active_version, "drift": self._drift.active_version},
                "weights": self._grad.weights.to_dict(), "step_count": self._grad.step_count,
                "versions": [{"version_id": v.version_id, "epoch": v.epoch, "batch_key": v.batch_key, "step_count": v.step_count, "status": v.status} for v in snap.versions],
                "runs": [{"batch_key": r.batch_key, "version_id": r.version_id, "record_count": r.record_count, "status": r.status} for r in snap.runs],
                "retractions": [{"retraction_id": rt.retraction_id, "wheel_ch": rt.wheel_ch, "batch_key": rt.batch_key, "reason": rt.reason} for rt in snap.retractions],
            }

    def run_parity_audit(self, sample_count: int = 24, seed: int = 1509) -> dict[str, object]:
        """Run six-mode equivalence audit across deterministic synthetic mill frames."""
        frames = self._bench.generate_mill_frames(max(4, sample_count), seed=seed)
        report = self._bench.run_six_mode_parity(frames, cutoff_ts_ms=frames[-1].event_ts_ms + 10_000)
        return {
            "all_equal": report.all_equal, "reference_fold_digest": report.reference_fold_digest,
            "reference_grad_digest": report.reference_grad_digest, "mismatches": list(report.mismatches),
            "modes": {
                name: {"active_count": s.active_count, "d50_mean": str(s.d50_mean), "d97_mean": str(s.d97_mean), "d97_variance": str(s.d97_variance), "fold_digest": s.fold_digest, "grad_step_digest": s.grad_step_digest}
                for name, s in report.modes.items()
            },
        }

    def run_demo(self) -> dict[str, object]:
        """Execute a complete local demonstration across all seven modules."""
        frames = self._bench.generate_mill_frames(24, seed=1509)
        cutoff = frames[-1].event_ts_ms + 10_000
        b1 = self.submit_batch("demo-batch-1", frames[:12], cutoff_ts_ms=cutoff)
        b1_replay = self.submit_batch("demo-batch-1", frames[:12], cutoff_ts_ms=cutoff)
        b2 = self.submit_batch("demo-batch-2", frames[12:], cutoff_ts_ms=cutoff)
        retract = self.retract_channel("W3", "demo-batch-2", reason="wheel_seal_purge")
        rb = self.rollback_version(target_version=1)
        parity = self.run_parity_audit(sample_count=16)
        head = self.get_ledger_state()
        return {
            "batch_1": b1, "batch_1_replay": {"status": b1_replay["status"], "replayed": b1_replay["replayed"]},
            "batch_2": b2, "retraction": retract, "rollback": rb, "parity_all_equal": parity["all_equal"],
            "ledger_head": {"active_version": head["active_version"], "current_epoch": head["current_epoch"]},
        }

    @staticmethod
    def _compute_payload_hash(
        frames: Sequence[MillTelemetryFrame], cutoff_ts_ms: int, retracted_channels: Sequence[str]
    ) -> str:
        payload = {
            "cutoff_ts_ms": cutoff_ts_ms,
            "retracted": sorted(retracted_channels),
            "frames": [[f.mill_line, f.wheel_ch, f.laser_seq, f.event_ts_ms, str(f.rotor_rpm), str(f.grinding_pressure_mpa), str(f.air_sweep_m3h), str(f.feed_moisture_pct), str(f.d50_um), str(f.d97_um)] for f in frames],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
