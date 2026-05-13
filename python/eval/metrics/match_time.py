from __future__ import annotations

import re
from dataclasses import dataclass, field

_CLOCK_RE = re.compile(r"^(\d+):(\d{1,2})$")


def _parse_clock(s: str | None) -> int | None:
    if not s:
        return None
    m = _CLOCK_RE.match(s.strip())
    if not m:
        return None
    return int(m.group(1)) * 60 + int(m.group(2))


@dataclass
class MatchTimeMetrics:
    accuracy_within_tol: float = 0.0
    median_offset_sec: float = 0.0
    mean_abs_offset_sec: float = 0.0
    abstention_rate: float = 0.0
    failure_examples: list[dict] = field(default_factory=list)


def score_match_times(samples: list[dict], *, tolerance_sec: int = 10) -> MatchTimeMetrics:
    n = len(samples)
    if n == 0:
        return MatchTimeMetrics()
    abstain = 0
    offsets: list[int] = []
    correct = 0
    evaluated = 0
    failures: list[dict] = []
    for s in samples:
        exp = _parse_clock(s["expected"])
        pred = _parse_clock(s.get("pred"))
        if s.get("pred") is None:
            abstain += 1
            continue
        if pred is None:
            evaluated += 1
            failures.append({**s, "offset_sec": None})
            continue
        evaluated += 1
        offset = pred - (exp or 0)
        offsets.append(offset)
        if abs(offset) <= tolerance_sec:
            correct += 1
        elif abs(offset) > 30:
            failures.append({**s, "offset_sec": offset})
    offsets_sorted = sorted(offsets)
    median = offsets_sorted[len(offsets_sorted) // 2] if offsets_sorted else 0.0
    mean_abs = sum(abs(o) for o in offsets) / len(offsets) if offsets else 0.0
    return MatchTimeMetrics(
        accuracy_within_tol=(correct / evaluated) if evaluated else 0.0,
        median_offset_sec=float(median),
        mean_abs_offset_sec=float(mean_abs),
        abstention_rate=(abstain / n),
        failure_examples=failures[:10],
    )
