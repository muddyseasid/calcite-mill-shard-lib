"""Top-level orchestrator coordinating intake, fold, gradients, drift, and ledger."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import threading
import time
import tracemalloc

from calcite_mill_shard.agglom_drift_fence import AgglomDriftFenceService
from calcite_mill_shard.calibration_release_gate import (
    CalibrationReleaseGateService,
    LineTrialReport,
    ReleaseGateDecision,
    ReleaseGuardrails,
)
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
    default_calibration_version: str = "legacy-v1"
    max_p95_batch_latency_ms: float = 25.0
    max_peak_memory_kib: float = 32_768.0
    max_1000_sample_elapsed_ms: float = 1_500.0
    max_reject_ratio: Decimal = Decimal("0.02")
    max_ultrafine_d97_drift_ratio: Decimal = Decimal("0.05")

    @classmethod
    def from_json_file(cls, path: Path, db_path: str | None = None) -> PipelineConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        mill, srv = raw.get("mill_defaults", {}), raw.get("server", {})
        gate = raw.get("release_gate", {})
        return cls(
            db_path=db_path if db_path is not None else str(srv.get("db_path", ":memory:")),
            shard_count=int(mill.get("shard_count", 4)),
            base_learning_rate=Decimal(str(mill.get("base_learning_rate", "0.05"))),
            gradient_clip_norm=Decimal(str(mill.get("gradient_clip_norm", "1.50"))),
            softmax_temperature=Decimal(str(mill.get("softmax_temperature", "1.0"))),
            agglom_quarantine_z=Decimal(str(mill.get("agglom_quarantine_z", "3.2"))),
            drift_alert_threshold=Decimal(str(mill.get("drift_alert_threshold", "0.45"))),
            default_target_d97_um=Decimal(str(mill.get("default_target_d97_um", "10.0"))),
            default_calibration_version=str(mill.get("default_calibration_version", "legacy-v1")),
            max_p95_batch_latency_ms=float(gate.get("max_p95_batch_latency_ms", 25.0)),
            max_peak_memory_kib=float(gate.get("max_peak_memory_kib", 32_768.0)),
            max_1000_sample_elapsed_ms=float(gate.get("max_1000_sample_elapsed_ms", 1_000.0)),
            max_reject_ratio=Decimal(str(gate.get("max_reject_ratio", "0.02"))),
            max_ultrafine_d97_drift_ratio=Decimal(str(gate.get("max_ultrafine_d97_drift_ratio", "0.05"))),
        )

    def release_guardrails(self) -> ReleaseGuardrails:
        return ReleaseGuardrails(
            max_p95_batch_latency_ms=self.max_p95_batch_latency_ms,
            max_peak_memory_kib=self.max_peak_memory_kib,
            max_1000_sample_elapsed_ms=self.max_1000_sample_elapsed_ms,
            max_reject_ratio=self.max_reject_ratio,
            max_ultrafine_d97_drift_ratio=self.max_ultrafine_d97_drift_ratio,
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
        self._gate = CalibrationReleaseGateService(self._config.release_guardrails())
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
        calibration_version: str | None = None,
    ) -> dict[str, object]:
        """Execute causal intake, norm, shard fold, gradient step, drift fence, and commit.

        Every accepted frame is pinned to one ``calibration_version``; frames from
        another version are quarantined into the rejection ledger so a single batch
        can never blend old- and new-version particle size reports (串版 guard).
        """
        if not batch_key or not batch_key.strip():
            raise ValueError("batch_key must be non-empty")

        with self._lock:
            active_ver, current_epoch = self._ledger.current_head()
            target_epoch = current_epoch if expected_epoch is None else expected_epoch
            pinned_version = calibration_version or self._config.default_calibration_version
            policy = IntakeWindowPolicy(
                cutoff_ts_ms=cutoff_ts_ms,
                window_start_ts_ms=window_start_ts_ms,
                shard_count=self._config.shard_count,
                expected_calibration_version=pinned_version,
            )
            intake_res = self._intake.ingest_frames(raw_frames, policy)
            effective_version = intake_res.calibration_version
            payload_hash = self._compute_payload_hash(
                intake_res.accepted, cutoff_ts_ms, retracted_channels, effective_version
            )

            snap = self._ledger.snapshot()
            for existing in snap.runs:
                if existing.batch_key == batch_key:
                    if existing.payload_hash == payload_hash:
                        return {"status": "REPLAYED", "replayed": True, "batch_key": batch_key, "version_id": existing.version_id, "epoch": existing.epoch, "calibration_version": existing.calibration_version, "summary": json.loads(existing.summary_json)}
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
                "version_mix_count": intake_res.version_mix_count, "version_pin_held": intake_res.version_pin_held,
                "calibration_version": effective_version,
                "d50_mean": str(fold_res.d50_mean), "d97_mean": str(fold_res.d97_mean),
                "d97_variance": str(fold_res.d97_variance), "span_mean": str(fold_res.span_mean),
                "fold_digest": fold_res.fold_digest, "norm_digest": norm_res.norm_digest,
                "grad_step_digest": step_res.step_digest, "learning_rate": str(step_res.learning_rate),
                "was_clipped": step_res.was_clipped, "weighted_d97_um": str(drift_res.weighted_d97_um),
                "quarantined_channels": list(drift_res.quarantined_channels), "alert_triggered": drift_res.alert_triggered,
            }
            canonical_payload = self._build_canonical_payload(
                intake_res.accepted, cutoff_ts_ms, retracted_channels, effective_version
            )
            outcome = self._ledger.commit_batch(
                batch_key, payload_hash, target_epoch, len(intake_res.accepted),
                json.dumps(step_res.weights_after.to_dict(), sort_keys=True),
                step_res.step_count, json.dumps(self._norm.snapshot_anchors(), sort_keys=True),
                json.dumps(summary, sort_keys=True),
                calibration_version=effective_version,
                canonical_payload_json=json.dumps(canonical_payload, sort_keys=True),
                cutoff_ts_ms=cutoff_ts_ms,
                retracted_channels_json=json.dumps(sorted(retracted_channels)),
            )
            self._last_fold = fold_res
            return {"status": outcome.status, "replayed": outcome.replayed, "batch_key": outcome.batch_key, "version_id": outcome.version_id, "epoch": outcome.epoch, "calibration_version": effective_version, "version_pin_held": intake_res.version_pin_held, "version_mix_count": intake_res.version_mix_count, "summary": summary}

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

    def reconcile_batch(self, batch_key: str) -> dict[str, object]:
        """Recompute a committed batch from its retained payload and compare to ledger.

        Used after an emergency rollback to prove that re-running an original-powder
        batch reproduces the exact old-version particle size distribution
        (``fold_digest``, D50/D97 mean, variance, span) and downstream checkpoints.
        Recomputation runs on isolated services so live rolled-back state is untouched.
        """
        with self._lock:
            snap = self._ledger.snapshot()
            run = next((r for r in snap.runs if r.batch_key == batch_key), None)
            if run is None:
                raise KeyError(f"batch_key={batch_key} not found in ledger")
            payload_rec = self._ledger.get_batch_payload(batch_key)
            if payload_rec is None:
                raise KeyError(f"canonical payload for batch_key={batch_key} was not retained")

            payload = json.loads(payload_rec.canonical_payload_json)
            frames = self._frames_from_canonical_payload(payload)
            retracted = json.loads(payload_rec.retracted_channels_json)
            cutoff_ts_ms = int(payload_rec.cutoff_ts_ms)

            policy = IntakeWindowPolicy(
                cutoff_ts_ms=cutoff_ts_ms,
                shard_count=self._config.shard_count,
                expected_calibration_version=payload_rec.calibration_version,
            )
            intake_res = self._intake.ingest_frames(frames, policy)
            fold_res = self._fold.merge_shards(
                [self._fold.fold_shard(sh) for sh in intake_res.shards],
                retracted_channels=retracted,
            )

            stored_summary = json.loads(run.summary_json)
            recomputed = {
                "fold_digest": fold_res.fold_digest,
                "d50_mean": str(fold_res.d50_mean),
                "d97_mean": str(fold_res.d97_mean),
                "d97_variance": str(fold_res.d97_variance),
                "span_mean": str(fold_res.span_mean),
                "active_count": fold_res.active_count,
            }
            compared_fields = ("fold_digest", "d50_mean", "d97_mean", "d97_variance", "span_mean")
            field_matches = {
                field: str(stored_summary.get(field)) == recomputed[field]
                for field in compared_fields
            }
            distribution_match = all(field_matches.values())

            # Downstream checkpoint reconciliation: replay the gradient chain from
            # genesis through every still-ACTIVE batch in ledger order, then confirm
            # weights and step count equal the current rolled-back head.
            chain_match, chain_detail = self._reconcile_gradient_chain(snap)

            return {
                "batch_key": batch_key,
                "calibration_version": payload_rec.calibration_version,
                "run_status": run.status,
                "version_id": run.version_id,
                "distribution_match": distribution_match,
                "field_matches": field_matches,
                "downstream_chain_match": chain_match,
                "reconciled": distribution_match and chain_match,
                "stored_summary": {k: stored_summary.get(k) for k in compared_fields},
                "recomputed_summary": recomputed,
                "chain_detail": chain_detail,
            }

    def _reconcile_gradient_chain(self, snap) -> tuple[bool, dict[str, object]]:
        """Replay all ACTIVE batches through a fresh gradient accumulator."""
        active_runs = [r for r in snap.runs if r.status == "ACTIVE"]
        replay_grad = PowderGradAccumService(
            base_lr=self._config.base_learning_rate,
            clip_norm=self._config.gradient_clip_norm,
            initial_version=0,
        )
        expected_version = 0
        for run in sorted(active_runs, key=lambda r: r.version_id):
            payload_rec = self._ledger.get_batch_payload(run.batch_key)
            if payload_rec is None:
                return False, {"reason": f"missing payload for {run.batch_key}"}
            payload = json.loads(payload_rec.canonical_payload_json)
            frames = self._frames_from_canonical_payload(payload)
            policy = IntakeWindowPolicy(
                cutoff_ts_ms=int(payload_rec.cutoff_ts_ms),
                shard_count=self._config.shard_count,
                expected_calibration_version=payload_rec.calibration_version,
            )
            intake_res = self._intake.ingest_frames(frames, policy)
            for sh in intake_res.shards:
                replay_grad.stage_micro_batch(
                    sh.frames, f"{run.batch_key}:s{sh.shard_id}", version_id=expected_version
                )
            step = replay_grad.commit_step(
                expected_version=expected_version, next_version=run.version_id
            )
            expected_version = run.version_id
            if step.step_digest != json.loads(run.summary_json).get("grad_step_digest"):
                return False, {
                    "reason": f"grad digest divergence at {run.batch_key}",
                    "batch_key": run.batch_key,
                }

        head = next((v for v in snap.versions if v.version_id == snap.active_version), None)
        head_weights = json.loads(head.weights_json) if head is not None else {}
        chain_match = (
            replay_grad.weights.to_dict() == head_weights
            and replay_grad.step_count == (head.step_count if head is not None else 0)
            and replay_grad.active_version == snap.active_version
        )
        return chain_match, {
            "replayed_batches": len(active_runs),
            "replayed_step_count": replay_grad.step_count,
            "head_step_count": head.step_count if head is not None else 0,
            "head_version": snap.active_version,
        }

    def run_line_trial(
        self,
        mill_line: str,
        candidate_frames: Sequence[MillTelemetryFrame | Mapping[str, object]],
        reference_frames: Sequence[MillTelemetryFrame | Mapping[str, object]],
        calibration_version: str,
        cutoff_ts_ms: int,
        ultrafine_wheel_ch: str | None = None,
        batch_count: int = 20,
    ) -> LineTrialReport:
        """Run an isolated candidate-vs-reference trial for one mill line.

        The trial never mutates the committed ledger: both versions are folded on
        local services, so parallel old/new order intake stays unaffected.
        """
        with self._lock:
            candidate_policy = IntakeWindowPolicy(
                cutoff_ts_ms=cutoff_ts_ms, shard_count=self._config.shard_count,
                expected_calibration_version=calibration_version,
            )
            reference_policy = IntakeWindowPolicy(
                cutoff_ts_ms=cutoff_ts_ms, shard_count=self._config.shard_count,
            )
            cand_intake = self._intake.ingest_frames(candidate_frames, candidate_policy)
            ref_intake = self._intake.ingest_frames(reference_frames, reference_policy)

            cand_fold = self._fold.merge_shards(
                [self._fold.fold_shard(sh) for sh in cand_intake.shards]
            )
            ref_fold = self._fold.merge_shards(
                [self._fold.fold_shard(sh) for sh in ref_intake.shards]
            )

            elapsed_ms, p95_ms, peak_kib = self._measure_trial_performance(
                cand_intake.accepted, batch_count
            )

            cand_d97, ref_d97 = self._trial_ultrafine_d97(
                cand_fold, ref_fold, ultrafine_wheel_ch
            )
            drift_ratio = self._relative_drift(cand_d97, ref_d97)

            return LineTrialReport(
                mill_line=mill_line,
                calibration_version=calibration_version,
                sample_count=len(cand_intake.accepted),
                accepted_count=len(cand_intake.accepted),
                rejected_count=len(cand_intake.rejected),
                version_pin_held=cand_intake.version_pin_held,
                fold_digest=cand_fold.fold_digest,
                reference_fold_digest=ref_fold.fold_digest,
                digest_matches=cand_fold.fold_digest == ref_fold.fold_digest,
                ultrafine_d97_um=cand_d97,
                reference_ultrafine_d97_um=ref_d97,
                ultrafine_d97_drift_ratio=drift_ratio,
                p95_batch_latency_ms=p95_ms,
                peak_memory_kib=peak_kib,
                elapsed_ms_1000=elapsed_ms,
            )

    def _measure_trial_performance(
        self, accepted: Sequence[MillTelemetryFrame], batch_count: int
    ) -> tuple[float, float, float]:
        """Measure 1000-sample-equivalent elapsed, P95 batch latency, and peak memory.

        Uses tracemalloc snapshot deltas so trials stay accurate even when an outer
        caller (bench harness, test runner) already started memory tracing.
        """
        n_items = max(1, len(accepted))
        chunk_size = max(1, (n_items + batch_count - 1) // batch_count)
        chunks = [accepted[i : i + chunk_size] for i in range(0, n_items, chunk_size)]
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        baseline_current, _ = tracemalloc.get_traced_memory()
        observed_peak = 0
        latencies: list[float] = []
        t0 = time.perf_counter()
        grad = PowderGradAccumService(initial_version=0)
        for idx, chunk in enumerate(chunks):
            bt0 = time.perf_counter()
            intake_res = self._intake.ingest_frames(
                chunk,
                IntakeWindowPolicy(
                    cutoff_ts_ms=chunk[-1].event_ts_ms + 10_000,
                    shard_count=self._config.shard_count,
                ),
            )
            self._fold.merge_shards([self._fold.fold_shard(sh) for sh in intake_res.shards])
            grad.stage_micro_batch(intake_res.accepted, f"trial-{idx}", version_id=idx)
            grad.commit_step(expected_version=idx, next_version=idx + 1)
            latencies.append((time.perf_counter() - bt0) * 1000.0)
            after_current, _ = tracemalloc.get_traced_memory()
            observed_peak = max(observed_peak, after_current - baseline_current)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not was_tracing:
            tracemalloc.stop()
        latencies.sort()
        p95_idx = max(0, min(len(latencies) - 1, int(0.95 * len(latencies)) - 1))
        # Normalize to a 1000-sample-equivalent runtime for the fixed-cap guardrail.
        scale = 1000.0 / n_items
        peak_kib = max(observed_peak, 0) / 1024.0
        return elapsed_ms * scale, latencies[p95_idx], peak_kib

    def _trial_ultrafine_d97(self, cand_fold, ref_fold, wheel_ch: str | None) -> tuple[Decimal, Decimal]:
        if wheel_ch is not None and wheel_ch in cand_fold.channel_summaries:
            cand = cand_fold.channel_summaries[wheel_ch].moments["d97_um"].mean
            ref = ref_fold.channel_summaries[wheel_ch].moments["d97_um"].mean
            return cand, ref
        return cand_fold.d97_mean, ref_fold.d97_mean

    @staticmethod
    def _relative_drift(cand: Decimal, ref: Decimal) -> Decimal:
        if ref == Decimal("0"):
            return Decimal("0") if cand == Decimal("0") else Decimal("999")
        return abs(cand - ref) / ref

    def adjudicate_release(
        self,
        trials: Sequence[LineTrialReport],
        scope: str = "all_lines",
        persist: bool = True,
    ) -> dict[str, object]:
        """Let the system decide RAMP versus ROLLBACK and record the evidence basis."""
        with self._lock:
            decision: ReleaseGateDecision = self._gate.adjudicate(trials, scope=scope)
            record = None
            if persist:
                record = self._ledger.record_release_decision(
                    decision=decision.decision,
                    scope=decision.scope,
                    trial_count=decision.trial_count,
                    lines_json=json.dumps(list(decision.lines), sort_keys=True),
                    guardrails_json=json.dumps(self._guardrails_json(), sort_keys=True),
                    evidence_json=json.dumps(decision.evidence, sort_keys=True),
                    rationale=" | ".join(decision.rationale_lines()),
                )
            return {
                "decision": decision.decision,
                "allowed_to_ramp": decision.allowed_to_ramp,
                "scope": decision.scope,
                "candidate_version": decision.candidate_version,
                "trial_count": decision.trial_count,
                "lines": list(decision.lines),
                "violations": [
                    {
                        "guardrail": v.guardrail, "mill_line": v.mill_line,
                        "measured": v.measured, "threshold": v.threshold, "detail": v.detail,
                    }
                    for v in decision.violations
                ],
                "rationale": decision.rationale_lines(),
                "evidence": decision.evidence,
                "guardrails": self._guardrails_json(),
                "decision_id": record.decision_id if record is not None else None,
            }

    def _guardrails_json(self) -> dict[str, object]:
        g = self._config.release_guardrails()
        return {
            "max_p95_batch_latency_ms": g.max_p95_batch_latency_ms,
            "max_peak_memory_kib": g.max_peak_memory_kib,
            "max_1000_sample_elapsed_ms": g.max_1000_sample_elapsed_ms,
            "max_reject_ratio": str(g.max_reject_ratio),
            "max_ultrafine_d97_drift_ratio": str(g.max_ultrafine_d97_drift_ratio),
            "min_lines_evaluated": g.min_lines_evaluated,
            "require_version_pin_held": g.require_version_pin_held,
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
                "runs": [{"batch_key": r.batch_key, "version_id": r.version_id, "record_count": r.record_count, "status": r.status, "calibration_version": r.calibration_version} for r in snap.runs],
                "retained_payloads": [p.batch_key for p in snap.payloads],
                "release_decisions": [
                    {
                        "decision_id": d.decision_id, "decision": d.decision, "scope": d.scope,
                        "trial_count": d.trial_count, "rationale": d.rationale,
                    }
                    for d in snap.release_decisions
                ],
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
        frames: Sequence[MillTelemetryFrame],
        cutoff_ts_ms: int,
        retracted_channels: Sequence[str],
        calibration_version: str,
    ) -> str:
        payload = CalciteMillPipeline._build_canonical_payload(
            frames, cutoff_ts_ms, retracted_channels, calibration_version
        )
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    @staticmethod
    def _build_canonical_payload(
        frames: Sequence[MillTelemetryFrame],
        cutoff_ts_ms: int,
        retracted_channels: Sequence[str],
        calibration_version: str,
    ) -> dict[str, object]:
        """Canonical, order-independent frame snapshot used for hashing and replay."""
        ordered = sorted(frames, key=lambda f: f.canonical_key)
        return {
            "calibration_version": calibration_version,
            "cutoff_ts_ms": cutoff_ts_ms,
            "retracted": sorted(retracted_channels),
            "frames": [
                [
                    f.mill_line, f.wheel_ch, f.laser_seq, f.event_ts_ms,
                    str(f.rotor_rpm), str(f.grinding_pressure_mpa), str(f.air_sweep_m3h),
                    str(f.feed_moisture_pct), str(f.d50_um), str(f.d97_um),
                    f.calibration_version,
                ]
                for f in ordered
            ],
        }

    @staticmethod
    def _frames_from_canonical_payload(payload: Mapping[str, object]) -> list[MillTelemetryFrame]:
        frames: list[MillTelemetryFrame] = []
        default_version = str(payload.get("calibration_version", "legacy-v1"))
        for row in payload.get("frames", ()):
            frames.append(
                MillTelemetryFrame(
                    mill_line=str(row[0]), wheel_ch=str(row[1]), laser_seq=int(row[2]),
                    event_ts_ms=int(row[3]), rotor_rpm=Decimal(str(row[4])),
                    grinding_pressure_mpa=Decimal(str(row[5])),
                    air_sweep_m3h=Decimal(str(row[6])),
                    feed_moisture_pct=Decimal(str(row[7])),
                    d50_um=Decimal(str(row[8])), d97_um=Decimal(str(row[9])),
                    calibration_version=str(row[10]) if len(row) > 10 else default_version,
                )
            )
        return frames
