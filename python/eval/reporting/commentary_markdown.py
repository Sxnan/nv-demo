from __future__ import annotations

from datetime import datetime

from eval.commentary.judge import CommentaryJudgeMetrics


def render_commentary_report(
    *,
    run_name: str,
    commentary_model: str,
    judge_model: str,
    frame_source: str,
    n_segments: int,
    n_events: int,
    cache_hit_rate: float,
    metrics: CommentaryJudgeMetrics,
) -> str:
    lines: list[str] = []
    lines.append(f"# Commentary Eval Report: {run_name}")
    lines.append(f"**Timestamp**: {datetime.now().isoformat(timespec='seconds')}")
    lines.append(f"**Frame source**: {frame_source}")
    lines.append(f"**Commentary model**: {commentary_model} | **Judge**: {judge_model}")
    lines.append(f"**Segments**: {n_segments} | **Event segments**: {n_events} "
                 f"| **Cache hit**: {cache_hit_rate:.0%}")
    lines.append("")
    lines.append("## Summary")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| factual_accuracy avg | {metrics.avg_factual_accuracy:.2f} / 5 |")
    lines.append(f"| event_coverage avg (event segments only) | {metrics.avg_event_coverage:.2f} / 5 |")
    lines.append(f"| hallucination rate | {metrics.hallucination_rate:.1%} |")
    lines.append("")
    lines.append("## Per-class event mention recall (judge-derived)")
    lines.append("| event_type | tp | fn | recall |")
    lines.append("|---|---|---|---|")
    for cls, r in sorted(metrics.per_class_event_recall.items()):
        lines.append(f"| {cls} | {r.tp} | {r.fn} | {r.recall:.2f} |")
    lines.append("")
    lines.append("## Failure mode breakdown")
    if metrics.failure_mode_counts:
        for mode, count in sorted(metrics.failure_mode_counts.items(), key=lambda kv: -kv[1]):
            lines.append(f"- {mode}: {count}")
    else:
        lines.append("- (none)")
    lines.append("")
    lines.append("## Per-primary-event-type breakdown")
    lines.append("| primary_event | factual | event_coverage | halluc rate |")
    lines.append("|---|---|---|---|")
    for pe, sub in sorted(metrics.per_event_type.items()):
        lines.append(f"| {pe} | {sub.avg_factual_accuracy:.2f} | "
                     f"{sub.avg_event_coverage:.2f} | {sub.hallucination_rate:.1%} |")
    lines.append("")
    lines.append("---")
    self_bias_note = (
        " (same as commentary model — self-bias possible on subjective dimensions)"
        if judge_model == commentary_model else ""
    )
    lines.append(
        f"**Note**: stateless per-segment eval. Cross-segment continuity / "
        f"repetition is not measured here. Judge model is {judge_model}"
        f"{self_bias_note}."
    )
    return "\n".join(lines)
