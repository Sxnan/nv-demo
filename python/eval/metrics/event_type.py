from __future__ import annotations

from dataclasses import dataclass, field

from eval.label_mapping import CURRENT_EVENT_TYPES


@dataclass
class ClassMetrics:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return (2 * p * r / (p + r)) if (p + r) else 0.0


@dataclass
class EventTypeMetrics:
    per_class: dict[str, ClassMetrics] = field(default_factory=dict)
    micro_avg: ClassMetrics = field(default_factory=ClassMetrics)
    hallucination_rate_on_empty: float = 0.0
    confusion: dict[tuple[str | None, str | None], int] = field(default_factory=dict)


def score_event_types(samples: list[dict]) -> EventTypeMetrics:
    per_class: dict[str, ClassMetrics] = {cls: ClassMetrics() for cls in CURRENT_EVENT_TYPES}
    confusion: dict[tuple[str | None, str | None], int] = {}
    empty_total = 0
    empty_hallucinated = 0

    for s in samples:
        gt: set[str] = s["gt"]
        pred: set[str] = s["pred"]
        if s["category"] == "empty":
            empty_total += 1
            if pred:
                empty_hallucinated += 1
        for cls in CURRENT_EVENT_TYPES:
            if cls in gt and cls in pred:
                per_class[cls].tp += 1
            elif cls in gt:
                per_class[cls].fn += 1
                confusion[(cls, None)] = confusion.get((cls, None), 0) + 1
            elif cls in pred:
                per_class[cls].fp += 1
                confusion[(None, cls)] = confusion.get((None, cls), 0) + 1

    micro = ClassMetrics()
    for m in per_class.values():
        micro.tp += m.tp
        micro.fp += m.fp
        micro.fn += m.fn

    return EventTypeMetrics(
        per_class=per_class,
        micro_avg=micro,
        hallucination_rate_on_empty=(empty_hallucinated / empty_total) if empty_total else 0.0,
        confusion=confusion,
    )
