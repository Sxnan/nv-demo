from eval.commentary.judge import CommentaryJudgeMetrics, ClassRecall
from eval.reporting.commentary_markdown import render_commentary_report


def test_render_report_contains_key_numbers():
    m = CommentaryJudgeMetrics(
        avg_factual_accuracy=3.85,
        avg_event_coverage=2.40,
        hallucination_rate=0.55,
        per_class_event_recall={
            "goal": ClassRecall(tp=2, fn=1),
            "foul": ClassRecall(tp=10, fn=8),
        },
        failure_mode_counts={"fabricated_player_name": 35, "missed_critical_event": 22},
    )
    md = render_commentary_report(
        run_name="commentary_baseline",
        commentary_model="qwen3.6-plus",
        judge_model="qwen3.6-plus",
        frame_source="p3_balanced_imperative",
        n_segments=255,
        n_events=180,
        cache_hit_rate=0.0,
        metrics=m,
    )
    assert "commentary_baseline" in md
    assert "p3_balanced_imperative" in md
    assert "3.85" in md or "3.8" in md
    assert "2.40" in md or "2.4" in md
    assert "55" in md  # hallucination rate
    assert "goal" in md and "foul" in md
    assert "fabricated_player_name" in md
    assert "35" in md
