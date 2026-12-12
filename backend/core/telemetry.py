"""Per-stage latency profiler with P50/P90/P95/P99 summaries and per-turn waterfalls.

Every pipeline stage records a duration in milliseconds; the telemetry message sent to the UI
reports count/mean/min/max/percentiles for each, plus the last turn waterfalls. Samples are kept
in a bounded ring per metric so a long session cannot grow memory without bound.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class LatencySummary:
    count: int
    mean: float
    min: float
    max: float
    p50: float
    p90: float
    p95: float
    p99: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "count": self.count,
            "mean": round(self.mean, 3),
            "min": round(self.min, 3),
            "max": round(self.max, 3),
            "p50": round(self.p50, 3),
            "p90": round(self.p90, 3),
            "p95": round(self.p95, 3),
            "p99": round(self.p99, 3),
        }


def compute_percentile(sorted_values: list[float], pct: float) -> float:
    """Compute percentile using linear interpolation on pre-sorted values."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(sorted_values[lo])
    frac = rank - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


class StageProfiler:
    """High-resolution perf_counter_ns() stage profiler and percentile tracker."""

    CORE_METRICS = (
        "ttfab_ms",
        "vad_ms",
        "eou_ms",
        "vlm_ttft_ms",
        "tts_ttfa_ms",
        "barge_in_cutoff_ms",
        "visual_frame_drop_pct",
        "token_savings_pct",
    )

    def __init__(self, history_size: int = 500) -> None:
        self._history_size = max(10, int(history_size))
        self._samples: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=self._history_size)
        )
        self._active_spans: dict[str, int] = {}
        self._counters: dict[str, int] = defaultdict(int)
        # The UI shows the last few turns; older waterfalls are not needed for the summary
        self._turn_waterfalls: deque[dict[str, Any]] = deque(maxlen=100)

    def start_span(self, span_key: str) -> int:
        """Start a named span and return its start timestamp in nanoseconds."""
        ts = time.perf_counter_ns()
        self._active_spans[span_key] = ts
        return ts

    def end_span(self, span_key: str, metric_name: str | None = None) -> float:
        """Close a span, record its duration in ms, and return that duration."""
        end_ns = time.perf_counter_ns()
        start_ns = self._active_spans.pop(span_key, None)
        if start_ns is None:
            return 0.0
        elapsed_ms = (end_ns - start_ns) / 1_000_000.0
        self.record(metric_name or span_key, elapsed_ms)
        return elapsed_ms

    def record(self, metric_name: str, value: float) -> None:
        """Append one latency sample in milliseconds."""
        self._samples[metric_name].append(float(value))

    def increment(self, counter_name: str, delta: int = 1) -> int:
        """Add to an event counter and return its new value."""
        self._counters[counter_name] += delta
        return self._counters[counter_name]

    def record_turn_waterfall(
        self,
        epoch: int,
        *,
        vad_ms: float = 0.0,
        eou_ms: float = 0.0,
        vlm_ttft_ms: float = 0.0,
        tts_ttfa_ms: float = 0.0,
        ttfab_ms: float = 0.0,
    ) -> dict[str, Any]:
        entry = {
            "epoch": epoch,
            "vad_ms": round(vad_ms, 3),
            "eou_ms": round(eou_ms, 3),
            "vlm_ttft_ms": round(vlm_ttft_ms, 3),
            "tts_ttfa_ms": round(tts_ttfa_ms, 3),
            "ttfab_ms": round(ttfab_ms, 3),
            "timestamp_ns": time.perf_counter_ns(),
        }
        self._turn_waterfalls.append(entry)
        if vad_ms > 0:
            self.record("vad_ms", vad_ms)
        if eou_ms > 0:
            self.record("eou_ms", eou_ms)
        if vlm_ttft_ms > 0:
            self.record("vlm_ttft_ms", vlm_ttft_ms)
        if tts_ttfa_ms > 0:
            self.record("tts_ttfa_ms", tts_ttfa_ms)
        if ttfab_ms > 0:
            self.record("ttfab_ms", ttfab_ms)
        return entry

    def stats(self, metric_name: str) -> LatencySummary:
        """Return count/mean/min/max/percentiles for one metric."""
        values = sorted(self._samples.get(metric_name, ()))
        if not values:
            return LatencySummary(count=0, mean=0.0, min=0.0, max=0.0, p50=0.0, p90=0.0, p95=0.0, p99=0.0)
        return LatencySummary(
            count=len(values),
            mean=sum(values) / len(values),
            min=values[0],
            max=values[-1],
            p50=compute_percentile(values, 50.0),
            p90=compute_percentile(values, 90.0),
            p95=compute_percentile(values, 95.0),
            p99=compute_percentile(values, 99.0),
        )

    def summary(self) -> dict[str, Any]:
        """Snapshot every metric, counter, and the last turn waterfalls."""
        metrics = {
            name: self.stats(name).to_dict()
            for name in sorted(set(self.CORE_METRICS) | set(self._samples.keys()))
            if self._samples.get(name)
        }
        return {
            "metrics": metrics,
            "counters": dict(self._counters),
            "recent_waterfalls": list(self._turn_waterfalls)[-10:],
        }

