from __future__ import annotations

from datetime import datetime

from eval.commentary.judge import CommentaryJudgeMetrics
from eval.commentary.programmatic_metrics import (
    SilenceMetrics, ReplayPastTenseMetrics,
)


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
    silence_metrics: SilenceMetrics | None = None,
    replay_metrics: ReplayPastTenseMetrics | None = None,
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
    if silence_metrics is not None or replay_metrics is not None:
        lines.append("## Programmatic checks (judge-independent)")
        lines.append("")
        if silence_metrics is not None:
            lines.append("### Empty-segment silence (M1)")
            lines.append("| metric | value |")
            lines.append("|---|---|")
            lines.append(f"| silence_rate | {silence_metrics.silence_rate:.1%} |")
            lines.append(f"| n empty segments | {silence_metrics.n_target} |")
            lines.append(f"| n silent (≤12 chars or empty) | {silence_metrics.n_silent} |")
            lines.append(f"| avg commentary length on empty segs | {silence_metrics.avg_len_target:.1f} |")
            lines.append("")
        if replay_metrics is not None:
            lines.append("### Replay past-tense handling (M2)")
            lines.append("| metric | value |")
            lines.append("|---|---|")
            lines.append(f"| past_tense_rate | {replay_metrics.past_tense_rate:.1%} |")
            lines.append(f"| n non-live-dominant segments | {replay_metrics.n_target} |")
            lines.append(f"| n using past tense | {replay_metrics.n_past} |")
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
