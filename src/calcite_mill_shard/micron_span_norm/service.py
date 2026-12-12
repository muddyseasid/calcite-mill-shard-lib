"""Midrange-anchored offset-invariant normalization for D50/D97 span features."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import hashlib
import json

from calcite_mill_shard.classifier_intake.contracts import MillTelemetryFrame
from calcite_mill_shard.micron_span_norm.contracts import (
    FEATURE_NAMES,
    ChannelFeatureStats,
    ChannelNormProfile,
    NormBatchOutput,
    NormalizedFrameVector,
)

DECIMAL_PREC = 34
QUANT = Decimal("0.000000000001")
ZERO = Decimal("0")
TWO = Decimal("2")


def _quantize(value: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = max(DECIMAL_PREC, abs(value.adjusted()) + 18) if value.is_finite() else DECIMAL_PREC
        q = value.quantize(QUANT, rounding=ROUND_HALF_EVEN)
        return ZERO if q == ZERO else q


def _compensated_sum(values: Sequence[Decimal]) -> Decimal:
    """Compensated high-precision Decimal accumulation preserving small deltas."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        total = ZERO
        comp = ZERO
        for val in values:
            nxt = total + val
            if abs(total) >= abs(val):
                comp += (total - nxt) + val
            else:
                comp += (val - nxt) + total
            total = nxt
        return total + comp


class MicronSpanNormService:
    """Computes offset-invariant midrange-anchored feature scaling per wheel channel."""

    def __init__(self, initial_version: int = 0) -> None:
        self._active_version = initial_version
        self._channel_history: dict[int, dict[str, ChannelNormProfile]] = {}
        self._latest_profiles: dict[str, ChannelNormProfile] = {}

    @property
    def active_version(self) -> int:
        return self._active_version

    @property
    def latest_profiles(self) -> dict[str, ChannelNormProfile]:
        return dict(self._latest_profiles)

    def normalize_batch(
        self,
        frames: Iterable[MillTelemetryFrame],
        version_id: int,
        expected_channels: Iterable[str] | None = None,
    ) -> NormBatchOutput:
        """Compute per-channel and global midrange-anchored stats and z-scores."""
        ordered_frames = sorted(frames, key=lambda f: f.canonical_key)
        by_channel: dict[str, list[MillTelemetryFrame]] = {}
        if expected_channels is not None:
            for ch in expected_channels:
                by_channel.setdefault(ch, [])
        for frame in ordered_frames:
            by_channel.setdefault(frame.wheel_ch, []).append(frame)

        channel_profiles: dict[str, ChannelNormProfile] = {}
        for wheel_ch in sorted(by_channel):
            ch_frames = by_channel[wheel_ch]
            stats_map = {
                feat: self._compute_feature_stats(feat, ch_frames)
                for feat in FEATURE_NAMES
            }
            profile_digest = self._hash_stats_map(wheel_ch, stats_map)
            channel_profiles[wheel_ch] = ChannelNormProfile(
                wheel_ch=wheel_ch,
                version_id=version_id,
                sample_count=len(ch_frames),
                empty_channel=len(ch_frames) == 0,
                feature_stats=stats_map,
                profile_digest=profile_digest,
            )

        global_stats = {
            feat: self._compute_feature_stats(feat, ordered_frames)
            for feat in FEATURE_NAMES
        }

        normalized_vectors: list[NormalizedFrameVector] = []
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            for frame in ordered_frames:
                z_scores: dict[str, Decimal] = {}
                for feat in FEATURE_NAMES:
                    stat = global_stats[feat]
                    raw_val = self._extract_feature(frame, feat)
                    if stat.empty_channel or stat.constant_channel or stat.std_dev == ZERO:
                        z_scores[feat] = ZERO
                    else:
                        shifted = (raw_val - stat.midrange_anchor) - (
                            stat.mean - stat.midrange_anchor
                        )
                        z_scores[feat] = _quantize(shifted / stat.std_dev)
                normalized_vectors.append(
                    NormalizedFrameVector(
                        canonical_key=frame.canonical_key,
                        mill_line=frame.mill_line,
                        wheel_ch=frame.wheel_ch,
                        laser_seq=frame.laser_seq,
                        z_scores=z_scores,
                        raw_d50_um=frame.d50_um,
                        raw_d97_um=frame.d97_um,
                    )
                )

        norm_digest = self._hash_batch(channel_profiles, global_stats, normalized_vectors)
        self._active_version = version_id
        self._latest_profiles = dict(channel_profiles)
        self._channel_history[version_id] = dict(channel_profiles)

        return NormBatchOutput(
            version_id=version_id,
            channel_profiles=channel_profiles,
            global_stats=global_stats,
            normalized_frames=tuple(normalized_vectors),
            norm_digest=norm_digest,
        )

    def reset_for_version(self, target_version: int) -> None:
        """Discard scaling state from versions newer than target_version."""
        stale_versions = [v for v in self._channel_history if v > target_version]
        for v in stale_versions:
            del self._channel_history[v]
        self._active_version = target_version
        if target_version in self._channel_history:
            self._latest_profiles = dict(self._channel_history[target_version])
        else:
            self._latest_profiles = {}

    def snapshot_anchors(self) -> dict[str, dict[str, str]]:
        """Serialize current per-channel midrange anchors for ledger checkpointing."""
        snapshot: dict[str, dict[str, str]] = {}
        for ch in sorted(self._latest_profiles):
            profile = self._latest_profiles[ch]
            snapshot[ch] = {
                feat: str(profile.feature_stats[feat].midrange_anchor)
                for feat in FEATURE_NAMES
            }
        return snapshot

    def _compute_feature_stats(
        self, feature_name: str, frames: Sequence[MillTelemetryFrame]
    ) -> ChannelFeatureStats:
        if not frames:
            return ChannelFeatureStats(
                feature_name=feature_name,
                sample_count=0,
                midrange_anchor=ZERO,
                mean=ZERO,
                variance=ZERO,
                std_dev=ZERO,
                min_value=ZERO,
                max_value=ZERO,
                constant_channel=False,
                empty_channel=True,
            )

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            vals = [self._extract_feature(frame, feature_name) for frame in frames]
            min_v = min(vals)
            max_v = max(vals)
            anchor = (min_v + max_v) / TWO
            deltas = [v - anchor for v in vals]
            n = Decimal(len(vals))
            sum_delta = _compensated_sum(deltas)
            mean_delta = sum_delta / n
            mean_val = anchor + mean_delta

            if min_v == max_v or len(vals) < 2:
                variance = ZERO
                std_dev = ZERO
                constant = True
            else:
                centered_sq = [(d - mean_delta) * (d - mean_delta) for d in deltas]
                ss = _compensated_sum(centered_sq)
                variance = ZERO if ss <= ZERO else ss / n
                std_dev = variance.sqrt() if variance > ZERO else ZERO
                constant = std_dev == ZERO

            return ChannelFeatureStats(
                feature_name=feature_name,
                sample_count=len(vals),
                midrange_anchor=_quantize(anchor),
                mean=_quantize(mean_val),
                variance=_quantize(variance),
                std_dev=_quantize(std_dev),
                min_value=_quantize(min_v),
                max_value=_quantize(max_v),
                constant_channel=constant,
                empty_channel=False,
            )

    @staticmethod
    def _extract_feature(frame: MillTelemetryFrame, feature_name: str) -> Decimal:
        if feature_name == "span_um":
            return frame.span_um
        return getattr(frame, feature_name)

    @staticmethod
    def _hash_stats_map(
        label: str, stats_map: dict[str, ChannelFeatureStats]
    ) -> str:
        payload = {
            "label": label,
            "stats": {
                feat: {
                    "n": stats_map[feat].sample_count,
                    "anchor": str(stats_map[feat].midrange_anchor),
                    "mean": str(stats_map[feat].mean),
                    "var": str(stats_map[feat].variance),
                    "std": str(stats_map[feat].std_dev),
                }
                for feat in FEATURE_NAMES
            },
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _hash_batch(
        channel_profiles: dict[str, ChannelNormProfile],
        global_stats: dict[str, ChannelFeatureStats],
        vectors: Sequence[NormalizedFrameVector],
    ) -> str:
        payload = {
            "channels": {ch: channel_profiles[ch].profile_digest for ch in sorted(channel_profiles)},
            "global": {
                feat: {
                    "mean": str(global_stats[feat].mean),
                    "var": str(global_stats[feat].variance),
                    "std": str(global_stats[feat].std_dev),
                }
                for feat in FEATURE_NAMES
            },
            "z_vectors": [
                {
                    "k": list(v.canonical_key),
                    "z": {feat: str(v.z_scores[feat]) for feat in FEATURE_NAMES},
                }
                for v in vectors
            ],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()
