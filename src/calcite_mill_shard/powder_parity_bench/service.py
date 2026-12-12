"""Six-mode parity verifier, fault-replay harness, and tracemalloc benchmark."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
import json
import math
import random
import time
import tracemalloc

from calcite_mill_shard.agglom_drift_fence.service import AgglomDriftFenceService
from calcite_mill_shard.classifier_intake.contracts import (
    IntakeWindowPolicy,
    MillTelemetryFrame,
)
from calcite_mill_shard.classifier_intake.service import ClassifierIntakeService
from calcite_mill_shard.grinder_shard_fold.service import GrinderShardFoldService
from calcite_mill_shard.micron_span_norm.service import MicronSpanNormService
from calcite_mill_shard.mill_state_ledger.contracts import IdempotencyConflictError
from calcite_mill_shard.mill_state_ledger.service import MillStateLedgerService
from calcite_mill_shard.powder_grad_accum.contracts import (
    ModelWeightVector,
    VersionFenceError,
)
from calcite_mill_shard.powder_grad_accum.service import PowderGradAccumService
from calcite_mill_shard.powder_parity_bench.contracts import (
    BenchProbeReport,
    FaultReplayCheck,
    FaultReplayReport,
    ModeParitySnapshot,
    SixModeParityReport,
)


class PowderParityBenchService:
    """Verifies six-mode numerical equivalence, rollback fencing, and O(N) scaling."""

    def __init__(self, shard_count: int = 4) -> None:
        self._shard_count = shard_count
        self._intake = ClassifierIntakeService(default_shard_count=shard_count)
        self._fold = GrinderShardFoldService()

    def generate_mill_frames(
        self,
        count: int,
        seed: int = 1509,
        base_ts_ms: int = 1_700_000_000_000,
        offset_shift: Decimal = Decimal("0"),
        outlier_channel: str | None = None,
    ) -> list[MillTelemetryFrame]:
        """Generate deterministic synthetic calcium carbonate mill telemetry."""
        rng = random.Random(seed)
        lines, channels = ("VRM-A", "VRM-B"), ("W1", "W2", "W3", "W4")
        frames: list[MillTelemetryFrame] = []
        for idx in range(count):
            wheel_ch = channels[idx % 4]
            d50 = Decimal(str(round(2.4 + rng.uniform(-0.35, 0.45), 4))) + offset_shift
            extra = Decimal("28.0") if wheel_ch == outlier_channel else Decimal("0")
            d97 = d50 + Decimal(str(round(7.4 + rng.uniform(-0.9, 1.2), 4))) + extra
            frames.append(
                MillTelemetryFrame(
                    mill_line=lines[idx % 2],
                    wheel_ch=wheel_ch,
                    laser_seq=idx + 1,
                    event_ts_ms=base_ts_ms + idx * 500,
                    rotor_rpm=Decimal(str(round(320.0 + rng.uniform(-25.0, 55.0), 3))),
                    grinding_pressure_mpa=Decimal(str(round(1.9 + rng.uniform(-0.35, 0.45), 3))),
                    air_sweep_m3h=Decimal(str(round(24000.0 + rng.uniform(-2500.0, 3200.0), 2))),
                    feed_moisture_pct=Decimal(str(round(0.9 + rng.uniform(-0.3, 0.5), 3))),
                    d50_um=d50,
                    d97_um=d97,
                )
            )
        return frames

    def run_six_mode_parity(
        self, frames: Sequence[MillTelemetryFrame], cutoff_ts_ms: int, shard_count: int | None = None
    ) -> SixModeParityReport:
        """Verify exact equivalence across single, micro, full, shuffled, sharded, padded."""
        policy = IntakeWindowPolicy(cutoff_ts_ms=cutoff_ts_ms, shard_count=shard_count or self._shard_count, enforce_upper_bounds=False)
        modes: dict[str, ModeParitySnapshot] = {
            "full": self._eval_chunked("full", [list(frames)], policy),
            "single": self._eval_chunked("single", [[f] for f in frames], policy),
            "micro": self._eval_chunked("micro", [list(frames[i : i + 4]) for i in range(0, len(frames), 4)], policy),
        }
        shuffled = list(frames)
        random.Random(9015).shuffle(shuffled)
        modes["shuffled"] = self._eval_chunked("shuffled", [shuffled], policy)

        intake_res = self._intake.ingest_frames(frames, policy)
        fold_res = self._fold.merge_shards([self._fold.fold_shard(sh) for sh in intake_res.shards])
        grad_svc = PowderGradAccumService(initial_version=0)
        for sh in intake_res.shards:
            grad_svc.stage_micro_batch(sh.frames, f"shard-{sh.shard_id}", version_id=0)
        step_res = grad_svc.commit_step(expected_version=0, next_version=1)
        modes["sharded"] = ModeParitySnapshot(
            "sharded", fold_res.active_count, fold_res.d50_mean, fold_res.d97_mean,
            fold_res.d97_variance, fold_res.span_mean, fold_res.fold_digest, step_res.step_digest,
        )

        padded_input: list[MillTelemetryFrame | dict[str, object]] = []
        for idx, frame in enumerate(frames):
            padded_input.append(frame)
            if idx % 3 == 0:
                padded_input.append({"mill_line": "PAD", "wheel_ch": "PAD", "laser_seq": idx + 100_000, "event_ts_ms": cutoff_ts_ms, "rotor_rpm": float("nan"), "grinding_pressure_mpa": float("inf"), "air_sweep_m3h": 0.0, "feed_moisture_pct": 0.0, "d50_um": 0.0, "d97_um": 0.0, "is_padded": True})
            if idx % 5 == 0:
                padded_input.append({"mill_line": frame.mill_line, "wheel_ch": "BYPASS", "laser_seq": idx + 200_000, "event_ts_ms": cutoff_ts_ms, "rotor_rpm": 0.0, "grinding_pressure_mpa": 0.0, "air_sweep_m3h": 0.0, "feed_moisture_pct": 0.0, "d50_um": 1.0, "d97_um": 1.0, "is_bypass": True})
        modes["padded"] = self._eval_chunked("padded", [padded_input], policy)

        ref = modes["full"]
        mismatches = tuple(
            sorted(
                name for name, snap in modes.items()
                if (snap.fold_digest, snap.grad_step_digest, snap.d97_mean, snap.d97_variance)
                != (ref.fold_digest, ref.grad_step_digest, ref.d97_mean, ref.d97_variance)
            )
        )
        return SixModeParityReport(len(mismatches) == 0, ref.fold_digest, ref.grad_step_digest, modes, mismatches)

    def run_fault_replay(self, db_path: str = ":memory:") -> FaultReplayReport:
        """Execute end-to-end parity, numerical stability, retraction, and rollback checks."""
        base_ts = 1_700_000_000_000
        frames = self.generate_mill_frames(24, seed=1509, base_ts_ms=base_ts)
        parity = self.run_six_mode_parity(frames, cutoff_ts_ms=base_ts + 1_000_000)

        shifted = self.generate_mill_frames(24, seed=1509, base_ts_ms=base_ts, offset_shift=Decimal("1000000000000"))
        norm_a = MicronSpanNormService().normalize_batch(frames, version_id=1)
        norm_b = MicronSpanNormService().normalize_batch(shifted, version_id=1)
        shift_ok = (
            norm_a.global_stats["d97_um"].variance == norm_b.global_stats["d97_um"].variance
            and norm_a.global_stats["span_um"].mean == norm_b.global_stats["span_um"].mean
        )

        drift = AgglomDriftFenceService()
        hi_w = drift.shifted_softmax({"W1": Decimal("5000"), "W2": Decimal("4999")})
        lo_w = drift.shifted_softmax({"W1": Decimal("-5000"), "W2": Decimal("-5001")})
        softmax_ok = (
            all(v.is_finite() and v >= Decimal("0") for v in (*hi_w.values(), *lo_w.values()))
            and abs(sum(hi_w.values()) - Decimal("1")) <= Decimal("0.000001")
            and abs(sum(lo_w.values()) - Decimal("1")) <= Decimal("0.000001")
        )

        out_frames = self.generate_mill_frames(24, seed=1509, base_ts_ms=base_ts, outlier_channel="W4")
        drift_rep = drift.evaluate_fold(self._fold.merge_shards([self._fold.fold_frames(out_frames)]), version_id=1)
        quarantine_ok = "W4" in drift_rep.quarantined_channels and drift_rep.weighted_d97_um < Decimal("15.0")

        full_fold = self._fold.merge_shards([self._fold.fold_frames(frames)])
        retracted_fold = self._fold.retract_channel(full_fold, "W3")
        ref_no_w3 = self._fold.merge_shards([self._fold.fold_frames([f for f in frames if f.wheel_ch != "W3"])])
        retract_ok = retracted_fold.fold_digest == ref_no_w3.fold_digest

        fence_ok, fence_detail = self._verify_rollback_fence(frames, db_path)
        checks = (
            FaultReplayCheck("six_mode_parity", parity.all_equal, "all 6 modes matched digest" if parity.all_equal else f"mismatches={parity.mismatches}"),
            FaultReplayCheck("large_offset_shift_invariance", shift_ok, f"var_base={norm_a.global_stats['d97_um'].variance}"),
            FaultReplayCheck("extreme_softmax_stability", softmax_ok, f"hi={hi_w}, lo={lo_w}"),
            FaultReplayCheck("outlier_wheel_quarantine", quarantine_ok, f"quarantined={drift_rep.quarantined_channels}, d97={drift_rep.weighted_d97_um}"),
            FaultReplayCheck("late_channel_retraction", retract_ok, f"retracted_digest_match={retract_ok}"),
            FaultReplayCheck("rollback_and_idempotency_fence", fence_ok, fence_detail),
        )
        return FaultReplayReport(all(c.passed for c in checks), checks, parity)

    def _verify_rollback_fence(self, frames: Sequence[MillTelemetryFrame], db_path: str) -> tuple[bool, str]:
        ledger = MillStateLedgerService(db_path=db_path)
        try:
            grad, norm, drift = PowderGradAccumService(initial_version=0), MicronSpanNormService(0), AgglomDriftFenceService(initial_version=0)
            ledger.ensure_genesis(json.dumps(grad.weights.to_dict()))
            norm.normalize_batch(frames[:12], version_id=1)
            grad.stage_micro_batch(frames[:12], "b1", version_id=0)
            s1 = grad.commit_step(expected_version=0, next_version=1)
            drift.evaluate_fold(self._fold.merge_shards([self._fold.fold_frames(frames[:12])]), version_id=1)
            c1 = ledger.commit_batch("b1", "h1", 0, 12, json.dumps(s1.weights_after.to_dict()), s1.step_count, json.dumps(norm.snapshot_anchors()), "{}")
            c1_rep = ledger.commit_batch("b1", "h1", 0, 12, json.dumps(s1.weights_after.to_dict()), s1.step_count, json.dumps(norm.snapshot_anchors()), "{}")

            conflict_caught = False
            try:
                ledger.commit_batch("b1", "h1-bad", c1.epoch, 12, "{}", 1, "{}", "{}")
            except IdempotencyConflictError:
                conflict_caught = True

            grad.stage_micro_batch(frames[12:], "b2", version_id=1)
            s2 = grad.commit_step(expected_version=1, next_version=2)
            norm.normalize_batch(frames[12:], version_id=2)
            drift.evaluate_fold(self._fold.merge_shards([self._fold.fold_frames(frames[12:])]), version_id=2)
            ledger.commit_batch("b2", "h2", c1.epoch, 12, json.dumps(s2.weights_after.to_dict()), s2.step_count, json.dumps(norm.snapshot_anchors()), "{}")
            grad.stage_micro_batch(frames[:4], "b3-pending", version_id=2)

            rb = ledger.rollback_to_version(target_version=1)
            norm.reset_for_version(rb.target_version)
            drift.reset_to_version(rb.target_version)
            buf = grad.rollback_to_version(rb.target_version, ModelWeightVector.from_dict(json.loads(rb.restored_weights_json)), rb.restored_step_count)
            stale_blocked = False
            try:
                grad.stage_micro_batch(frames[:2], "stale", version_id=2)
            except VersionFenceError:
                stale_blocked = True

            ok = c1_rep.replayed and conflict_caught and rb.target_version == 1 and buf.staged_batches == 0 and buf.discarded_stage_count == 1 and norm.active_version == 1 and drift.active_version == 1 and stale_blocked
            return ok, f"replayed={c1_rep.replayed}, conflict={conflict_caught}, staged_after_rb={buf.staged_batches}"
        finally:
            ledger.close()

    def run_benchmark(self, items: int = 240, batches: int = 12) -> BenchProbeReport:
        """Benchmark intake + fold + gradient commit with tracemalloc O(N) probe."""
        n_items = max(1, items)
        n_batches = max(1, min(batches, n_items))
        frames = self.generate_mill_frames(n_items, seed=1509)
        policy = IntakeWindowPolicy(cutoff_ts_ms=frames[-1].event_ts_ms + 10_000, shard_count=self._shard_count)
        chunk_size = max(1, math.ceil(n_items / n_batches))
        chunks = [frames[i : i + chunk_size] for i in range(0, n_items, chunk_size)]

        was_tracing = tracemalloc.is_tracing()
        tracemalloc.reset_peak() if was_tracing else tracemalloc.start()
        latencies_ms: list[float] = []
        t0 = time.perf_counter()
        grad_svc = PowderGradAccumService(initial_version=0)
        for idx, chunk in enumerate(chunks):
            bt0 = time.perf_counter()
            intake_res = self._intake.ingest_frames(chunk, policy)
            self._fold.merge_shards([self._fold.fold_shard(sh) for sh in intake_res.shards])
            grad_svc.stage_micro_batch(intake_res.accepted, f"bench-{idx}", version_id=idx)
            grad_svc.commit_step(expected_version=idx, next_version=idx + 1)
            latencies_ms.append((time.perf_counter() - bt0) * 1000.0)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        latencies_ms.sort()
        p95_ms = latencies_ms[max(0, min(len(latencies_ms) - 1, int(math.ceil(0.95 * len(latencies_ms))) - 1))]
        peak_kib = peak_bytes / 1024.0
        return BenchProbeReport(
            items=n_items, batches=len(chunks), elapsed_ms=round(elapsed_ms, 3),
            throughput_items_per_sec=round(n_items / max(elapsed_ms / 1000.0, 1e-6), 2),
            p95_batch_latency_ms=round(p95_ms, 3), peak_memory_kib=round(peak_kib, 2),
            bytes_per_item=round(peak_bytes / float(n_items), 2), memory_linear_ok=peak_kib < 32_768.0,
        )

    def _eval_chunked(
        self, mode_name: str, chunks: Sequence[Sequence[MillTelemetryFrame | dict[str, object]]], policy: IntakeWindowPolicy
    ) -> ModeParitySnapshot:
        shard_summaries = []
        grad_svc = PowderGradAccumService(initial_version=0)
        for idx, chunk in enumerate(chunks):
            intake_res = self._intake.ingest_frames(chunk, policy)
            shard_summaries.append(self._fold.fold_frames(intake_res.accepted, shard_id=idx))
            grad_svc.stage_micro_batch(intake_res.accepted, f"{mode_name}-{idx}", version_id=0)
        fold_res = self._fold.merge_shards(shard_summaries)
        step_res = grad_svc.commit_step(expected_version=0, next_version=1)
        return ModeParitySnapshot(
            mode_name, fold_res.active_count, fold_res.d50_mean, fold_res.d97_mean,
            fold_res.d97_variance, fold_res.span_mean, fold_res.fold_digest, step_res.step_digest,
        )
