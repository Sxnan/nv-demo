from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SceneTypeMetrics:
    accuracy: float = 0.0
    abstention_rate: float = 0.0
    confusion: dict[tuple[str, str], int] = field(default_factory=dict)
    n_evaluated: int = 0


def score_scene_types(frames: list[dict]) -> SceneTypeMetrics:
    confusion: dict[tuple[str, str], int] = {}
    correct = 0
    valid = 0
    abstain = 0
    total_with_gt = 0
    for f in frames:
        gt, pred = f.get("gt"), f.get("pred")
        if gt is None:
            continue
        total_with_gt += 1
        if pred is None:
            abstain += 1
            continue
        valid += 1
        confusion[(gt, pred)] = confusion.get((gt, pred), 0) + 1
        if gt == pred:
            correct += 1
    return SceneTypeMetrics(
        accuracy=(correct / valid) if valid else 0.0,
        abstention_rate=(abstain / total_with_gt) if total_with_gt else 0.0,
        confusion=confusion,
        n_evaluated=valid,
    )
