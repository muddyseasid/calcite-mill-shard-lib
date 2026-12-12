"""Vertical roller mill classifier telemetry intake and deterministic sharding."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from decimal import Decimal, InvalidOperation, localcontext
import hashlib
import math

from calcite_mill_shard.classifier_intake.contracts import (
    FrameRejectionReason,
    IntakeBatchResult,
    IntakeWindowPolicy,
    MillTelemetryFrame,
    RejectedFrameRecord,
    ShardPartition,
)

DECIMAL_PREC = 34
NUMERIC_FIELDS = (
    "rotor_rpm",
    "grinding_pressure_mpa",
    "air_sweep_m3h",
    "feed_moisture_pct",
    "d50_um",
    "d97_um",
)


class ClassifierIntakeService:
    """Validates classifier telemetry, enforces causal cutoffs, and splits shards."""

    def __init__(self, default_shard_count: int = 4) -> None:
        if default_shard_count < 1:
            raise ValueError("default_shard_count must be >= 1")
        self._default_shard_count = default_shard_count

    def assign_shard(self, canonical_key: tuple[str, str, int], shard_count: int) -> int:
        """Deterministically map a canonical key to a shard index."""
        if shard_count < 1:
            raise ValueError("shard_count must be >= 1")
        payload = f"{canonical_key[0]}|{canonical_key[1]}|{canonical_key[2]}".encode("utf-8")
        return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % shard_count

    def ingest_frames(
        self,
        raw_frames: Iterable[MillTelemetryFrame | Mapping[str, object]],
        policy: IntakeWindowPolicy,
    ) -> IntakeBatchResult:
        """Filter, validate, deduplicate, and deterministically partition frames."""
        shard_count = max(1, policy.shard_count or self._default_shard_count)
        rejected: list[RejectedFrameRecord] = []
        valid_candidates: list[MillTelemetryFrame] = []
        masked_count = future_cutoff_count = non_finite_count = 0
        malformed_version_count = 0

        for idx, item in enumerate(raw_frames):
            parsed, rej = self._parse_and_validate(item, idx, policy)
            if rej is not None:
                rejected.append(rej)
                if rej.reason in (FrameRejectionReason.BYPASS_MASKED, FrameRejectionReason.PADDED_SENTINEL):
                    masked_count += 1
                elif rej.reason == FrameRejectionReason.FUTURE_TIMESTAMP:
                    future_cutoff_count += 1
                elif rej.reason == FrameRejectionReason.NON_FINITE_VALUE:
                    non_finite_count += 1
                elif rej.reason == FrameRejectionReason.MALFORMED_CALIBRATION_VERSION:
                    malformed_version_count += 1
                continue
            assert parsed is not None
            valid_candidates.append(parsed)

        valid_candidates.sort(key=lambda frame: frame.canonical_key)
        accepted: list[MillTelemetryFrame] = []
        seen_keys: set[tuple[str, str, int]] = set()
        duplicate_key_count = 0

        for frame in valid_candidates:
            if frame.canonical_key in seen_keys:
                duplicate_key_count += 1
                rejected.append(
                    RejectedFrameRecord(
                        self._format_key(frame.canonical_key),
                        FrameRejectionReason.DUPLICATE_KEY,
                        "duplicate canonical key in intake window",
                    )
                )
                continue
            seen_keys.add(frame.canonical_key)
            accepted.append(frame)

        pinned_version, accepted, version_mix_count = self._enforce_version_pin(
            accepted, policy, rejected
        )

        buckets: list[list[MillTelemetryFrame]] = [[] for _ in range(shard_count)]
        for frame in accepted:
            buckets[self.assign_shard(frame.canonical_key, shard_count)].append(frame)

        shards = tuple(ShardPartition(shard_id=sid, frames=tuple(b)) for sid, b in enumerate(buckets))
        rejected.sort(key=lambda rec: (rec.raw_key, rec.reason.value))
        return IntakeBatchResult(
            accepted=tuple(accepted),
            rejected=tuple(rejected),
            shards=shards,
            masked_count=masked_count,
            future_cutoff_count=future_cutoff_count,
            non_finite_count=non_finite_count,
            duplicate_key_count=duplicate_key_count,
            calibration_version=pinned_version,
            version_mix_count=version_mix_count + malformed_version_count,
        )

    def _enforce_version_pin(
        self,
        accepted: list[MillTelemetryFrame],
        policy: IntakeWindowPolicy,
        rejected: list[RejectedFrameRecord],
    ) -> tuple[str, list[MillTelemetryFrame], int]:
        """Guarantee one calibration version per batch: split or reject mixed frames."""
        if not accepted:
            pinned = policy.expected_calibration_version or "legacy-v1"
            return pinned, accepted, 0

        versions = sorted({frame.calibration_version for frame in accepted})
        if len(versions) == 1:
            return versions[0], accepted, 0

        if policy.expected_calibration_version is not None:
            pinned_version = policy.expected_calibration_version
        else:
            # Deterministic, arrival-order-independent choice of the surviving version.
            pinned_version = versions[0]

        kept: list[MillTelemetryFrame] = []
        mix_rejected = 0
        for frame in accepted:
            if frame.calibration_version == pinned_version:
                kept.append(frame)
            else:
                mix_rejected += 1
                rejected.append(
                    RejectedFrameRecord(
                        self._format_key(frame.canonical_key),
                        FrameRejectionReason.CALIBRATION_VERSION_MIX,
                        (
                            f"frame version={frame.calibration_version} "
                            f"excluded from batch pinned to {pinned_version}"
                        ),
                    )
                )
        return pinned_version, kept, mix_rejected

    def _parse_and_validate(
        self,
        item: MillTelemetryFrame | Mapping[str, object],
        index: int,
        policy: IntakeWindowPolicy,
    ) -> tuple[MillTelemetryFrame | None, RejectedFrameRecord | None]:
        if isinstance(item, MillTelemetryFrame):
            raw_map: Mapping[str, object] = {
                "mill_line": item.mill_line, "wheel_ch": item.wheel_ch, "laser_seq": item.laser_seq,
                "event_ts_ms": item.event_ts_ms, "rotor_rpm": item.rotor_rpm,
                "grinding_pressure_mpa": item.grinding_pressure_mpa, "air_sweep_m3h": item.air_sweep_m3h,
                "feed_moisture_pct": item.feed_moisture_pct, "d50_um": item.d50_um, "d97_um": item.d97_um,
                "is_bypass": item.is_bypass, "is_padded": item.is_padded,
                "calibration_version": item.calibration_version,
            }
        elif isinstance(item, Mapping):
            raw_map = item
        else:
            return None, RejectedFrameRecord(f"row#{index}", FrameRejectionReason.MALFORMED_KEY, "unsupported payload")

        raw_key, key_tuple, key_err = self._extract_key(raw_map, index)
        if raw_map.get("is_padded") is True:
            return None, RejectedFrameRecord(raw_key, FrameRejectionReason.PADDED_SENTINEL, "padded sentinel masked")
        if raw_map.get("is_bypass") is True:
            return None, RejectedFrameRecord(raw_key, FrameRejectionReason.BYPASS_MASKED, "bypass channel masked")
        if key_err is not None or key_tuple is None:
            return None, RejectedFrameRecord(raw_key, FrameRejectionReason.MALFORMED_KEY, key_err or "invalid key")

        ts_raw = raw_map.get("event_ts_ms")
        if isinstance(ts_raw, bool) or not isinstance(ts_raw, int):
            return None, RejectedFrameRecord(raw_key, FrameRejectionReason.MALFORMED_KEY, "invalid event_ts_ms")
        if ts_raw > policy.cutoff_ts_ms:
            return None, RejectedFrameRecord(raw_key, FrameRejectionReason.FUTURE_TIMESTAMP, f"ts={ts_raw} > cutoff")
        if ts_raw < policy.window_start_ts_ms:
            return None, RejectedFrameRecord(raw_key, FrameRejectionReason.PRE_WINDOW_TIMESTAMP, f"ts={ts_raw} < start")

        parsed_nums: dict[str, Decimal] = {}
        for field in NUMERIC_FIELDS:
            dec_val = self._parse_finite_decimal(raw_map.get(field))
            if dec_val is None:
                return None, RejectedFrameRecord(raw_key, FrameRejectionReason.NON_FINITE_VALUE, f"non-finite {field}")
            parsed_nums[field] = dec_val

        range_err = self._check_physical_bounds(parsed_nums, policy)
        if range_err is not None:
            return None, RejectedFrameRecord(raw_key, FrameRejectionReason.OUT_OF_RANGE, range_err)

        cal_version, ver_err = self._extract_calibration_version(raw_map, policy)
        if ver_err is not None:
            return None, RejectedFrameRecord(raw_key, FrameRejectionReason.MALFORMED_CALIBRATION_VERSION, ver_err)

        mill_line, wheel_ch, laser_seq = key_tuple
        return (
            MillTelemetryFrame(
                mill_line=mill_line, wheel_ch=wheel_ch, laser_seq=laser_seq, event_ts_ms=ts_raw,
                rotor_rpm=parsed_nums["rotor_rpm"], grinding_pressure_mpa=parsed_nums["grinding_pressure_mpa"],
                air_sweep_m3h=parsed_nums["air_sweep_m3h"], feed_moisture_pct=parsed_nums["feed_moisture_pct"],
                d50_um=parsed_nums["d50_um"], d97_um=parsed_nums["d97_um"],
                calibration_version=cal_version,
            ),
            None,
        )

    def _extract_key(
        self, raw_map: Mapping[str, object], index: int
    ) -> tuple[str, tuple[str, str, int] | None, str | None]:
        mill_line, wheel_ch, laser_seq = raw_map.get("mill_line"), raw_map.get("wheel_ch"), raw_map.get("laser_seq")
        fallback = f"{mill_line}|{wheel_ch}|{laser_seq}" if mill_line is not None else f"row#{index}"
        if not isinstance(mill_line, str) or not mill_line.strip():
            return fallback, None, "mill_line must be non-empty string"
        if not isinstance(wheel_ch, str) or not wheel_ch.strip():
            return fallback, None, "wheel_ch must be non-empty string"
        if isinstance(laser_seq, bool) or not isinstance(laser_seq, int) or laser_seq < 0:
            return fallback, None, "laser_seq must be non-negative int"
        key_tuple = (mill_line.strip(), wheel_ch.strip(), laser_seq)
        return self._format_key(key_tuple), key_tuple, None

    def _parse_finite_decimal(self, value: object) -> Decimal | None:
        if value is None or isinstance(value, bool):
            return None
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            try:
                if isinstance(value, Decimal):
                    dec = +value
                elif isinstance(value, float):
                    if not math.isfinite(value):
                        return None
                    dec = Decimal(str(value))
                elif isinstance(value, int):
                    dec = Decimal(value)
                elif isinstance(value, str):
                    dec = Decimal(value.strip())
                else:
                    return None
            except (InvalidOperation, ValueError):
                return None
            return dec if dec.is_finite() else None

    def _extract_calibration_version(
        self, raw_map: Mapping[str, object], policy: IntakeWindowPolicy
    ) -> tuple[str, str | None]:
        raw = raw_map.get("calibration_version")
        version = "legacy-v1" if raw is None else raw
        if not isinstance(version, str) or not version.strip():
            return "", "calibration_version must be a non-empty string"
        version = version.strip()
        if any(ch.isspace() for ch in version):
            return "", "calibration_version must not contain whitespace"
        # Pin mismatch is enforced deterministically after parsing via
        # _enforce_version_pin so it is recorded as CALIBRATION_VERSION_MIX.
        return version, None

    def _check_physical_bounds(self, nums: Mapping[str, Decimal], policy: IntakeWindowPolicy) -> str | None:
        zero = Decimal("0")
        if nums["d50_um"] <= zero:
            return "d50_um must be strictly positive"
        if nums["d97_um"] < nums["d50_um"]:
            return "d97_um cannot be smaller than d50_um"
        if any(nums[f] < zero for f in ("rotor_rpm", "grinding_pressure_mpa", "air_sweep_m3h", "feed_moisture_pct")):
            return "process telemetry fields must be non-negative"
        if policy.enforce_upper_bounds:
            limits = (
                ("rotor_rpm", policy.max_rotor_rpm),
                ("grinding_pressure_mpa", policy.max_pressure_mpa),
                ("air_sweep_m3h", policy.max_air_sweep_m3h),
                ("feed_moisture_pct", policy.max_moisture_pct),
            )
            for field, limit in limits:
                if nums[field] > limit:
                    return f"{field} exceeds limit {limit}"
        return None

    @staticmethod
    def _format_key(canonical_key: tuple[str, str, int]) -> str:
        return f"{canonical_key[0]}:{canonical_key[1]}:{canonical_key[2]}"
