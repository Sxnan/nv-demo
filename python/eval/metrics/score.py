from __future__ import annotations

import re
from dataclasses import dataclass, field

_SCORE_RE = re.compile(r"^\s*(\d+)\s*[-:：]\s*(\d+)\s*$")


def _normalize(s: str | None) -> str | None:
    if not s:
        return None
    m = _SCORE_RE.match(s)
    if not m:
        return None
    return f"{int(m.group(1))}-{int(m.group(2))}"


@dataclass
class ScoreMetrics:
    exact_accuracy: float = 0.0
    abstention_rate: float = 0.0
    confusion: dict[tuple[str, str], int] = field(default_factory=dict)
    error_breakdown: dict[str, int] = field(default_factory=dict)


def _classify_error(exp: str, pred: str) -> str:
    eh, ea = map(int, exp.split("-"))
    ph, pa = map(int, pred.split("-"))
    if ph == ea and pa == eh:
        return "swapped"
    if pa == ea and abs(ph - eh) == 1:
        return "off_by_one_home"
    if ph == eh and abs(pa - ea) == 1:
        return "off_by_one_away"
    return "other"


def score_score_strings(samples: list[dict]) -> ScoreMetrics:
    non_amb = [s for s in samples if not s.get("ambiguous", False)]
    if not non_amb:
        return ScoreMetrics()
    confusion: dict[tuple[str, str], int] = {}
    error_breakdown: dict[str, int] = {}
    correct = 0
    abstain = 0
    evaluated = 0
    for s in non_amb:
        exp = _normalize(s["expected"])
        pred = _normalize(s.get("pred"))
        if s.get("pred") is None:
            abstain += 1
            continue
        evaluated += 1
        if pred is None:
            error_breakdown["other"] = error_breakdown.get("other", 0) + 1
            continue
        confusion[(exp, pred)] = confusion.get((exp, pred), 0) + 1
        if pred == exp:
            correct += 1
        else:
            kind = _classify_error(exp, pred)
            error_breakdown[kind] = error_breakdown.get(kind, 0) + 1
    return ScoreMetrics(
        exact_accuracy=(correct / evaluated) if evaluated else 0.0,
        abstention_rate=(abstain / len(non_amb)),
        confusion=confusion,
        error_breakdown=error_breakdown,
    )
