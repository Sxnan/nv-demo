from __future__ import annotations

from datetime import datetime

from eval.metrics.event_type import EventTypeMetrics
from eval.metrics.scene_type import SceneTypeMetrics
from eval.metrics.match_time import MatchTimeMetrics
from eval.metrics.score import ScoreMetrics
from eval.metrics.description_judge import DescriptionMetrics


def render_markdown_report(
    *,
    run_name: str,
    model: str,
    judge_model: str,
    n_segments: int,
    n_frames: int,
    cache_hit_rate: float,
    event_type: EventTypeMetrics,
    scene_type: SceneTypeMetrics,
    match_time: MatchTimeMetrics,
    score: ScoreMetrics,
    description: DescriptionMetrics,
) -> str:
    lines: list[str] = []
    lines.append(f"# Eval Report: {run_name}")
    lines.append(f"**Timestamp**: {datetime.now().isoformat(timespec='seconds')} "
                 f"| **Model**: {model} | **Judge**: {judge_model}")
    lines.append(f"**Segments**: {n_segments} | **Frames**: {n_frames} "
                 f"| **Cache hit**: {cache_hit_rate:.0%}")
    lines.append("")
    lines.append("## Summary")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| event_type micro-F1 | {event_type.micro_avg.f1:.2f} |")
    lines.append(f"| event_type hallucination rate (empty segs) | {event_type.hallucination_rate_on_empty:.1%} |")
    lines.append(f"| scene_type accuracy | {scene_type.accuracy:.2f} |")
    lines.append(f"| match_time accuracy (±10s) | {match_time.accuracy_within_tol:.2f} |")
    lines.append(f"| match_time mean abs offset | {match_time.mean_abs_offset_sec:.1f}s |")
    lines.append(f"| score exact accuracy | {score.exact_accuracy:.2f} |")
    lines.append(f"| description avg factual | {description.avg_factual_accuracy:.2f} / 5 |")
    lines.append(f"| description hallucination rate | {description.hallucination_rate:.1%} |")
    lines.append("")
    lines.append("## event_type per-class")
    lines.append("| class | P | R | F1 | TP | FP | FN |")
    lines.append("|---|---|---|---|---|---|---|")
    for cls, m in sorted(event_type.per_class.items()):
        if m.tp == m.fp == m.fn == 0:
            continue
        lines.append(f"| {cls} | {m.precision:.2f} | {m.recall:.2f} | {m.f1:.2f} | {m.tp} | {m.fp} | {m.fn} |")
    lines.append("")
    lines.append("## description failure modes")
    for mode, count in sorted(description.failure_mode_counts.items(), key=lambda kv: -kv[1]):
        lines.append(f"- {mode}: {count}")
    return "\n".join(lines)
