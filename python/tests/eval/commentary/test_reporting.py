from eval.commentary.judge import CommentaryJudgeMetrics, ClassRecall
from eval.commentary.programmatic_metrics import (
    SilenceMetrics, ReplayPastTenseMetrics,
)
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


def test_render_report_includes_programmatic_section():
    m = CommentaryJudgeMetrics(
        avg_factual_accuracy=4.0, avg_event_coverage=3.0,
        hallucination_rate=0.2,
        per_class_event_recall={"goal": ClassRecall(tp=1, fn=0)},
        failure_mode_counts={},
    )
    silence = SilenceMetrics(silence_rate=0.6, n_target=50,
                             n_silent=30, avg_len_target=8.5)
    replay = ReplayPastTenseMetrics(past_tense_rate=0.71,
                                     n_target=7, n_past=5)

    md = render_commentary_report(
        run_name="commentary_c3",
        commentary_model="qwen3.6-plus",
        judge_model="qwen3.6-plus",
        frame_source="p3_balanced_imperative",
        n_segments=255, n_events=180, cache_hit_rate=1.0,
        metrics=m,
        silence_metrics=silence,
        replay_metrics=replay,
    )
    # Section header
    assert "Programmatic checks" in md
    # Silence numbers
    assert "60" in md       # silence_rate 60%
    assert "50" in md       # n_target
    assert "30" in md       # n_silent
    assert "8.5" in md      # avg_len_target
    # Replay numbers
    assert "71" in md       # past_tense_rate 71%
    assert "7" in md        # n_target
    assert "5" in md        # n_past
