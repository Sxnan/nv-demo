from eval.metrics.event_type import EventTypeMetrics, ClassMetrics
from eval.metrics.scene_type import SceneTypeMetrics
from eval.metrics.match_time import MatchTimeMetrics
from eval.metrics.score import ScoreMetrics
from eval.metrics.description_judge import DescriptionMetrics
from eval.reporting.markdown import render_markdown_report
from eval.reporting.failures import (
    render_event_type_misses, render_scene_type_confusion, render_match_time_outliers,
)


def test_render_markdown_summary_contains_key_numbers():
    et = EventTypeMetrics(
        per_class={"goal": ClassMetrics(tp=2, fp=0, fn=1),
                   "attack": ClassMetrics(tp=10, fp=5, fn=3)},
        micro_avg=ClassMetrics(tp=12, fp=5, fn=4),
        hallucination_rate_on_empty=0.1,
    )
    st = SceneTypeMetrics(accuracy=0.81, abstention_rate=0.05, n_evaluated=4000)
    mt = MatchTimeMetrics(accuracy_within_tol=0.74, mean_abs_offset_sec=4.2, abstention_rate=0.1)
    sc = ScoreMetrics(exact_accuracy=0.91, abstention_rate=0.03)
    dsc = DescriptionMetrics(avg_factual_accuracy=3.8, hallucination_rate=0.14)

    md = render_markdown_report(
        run_name="baseline", model="qwen3.6-flash", judge_model="qwen3.6-plus",
        n_segments=260, n_frames=5200, cache_hit_rate=0.0,
        event_type=et, scene_type=st, match_time=mt, score=sc, description=dsc,
    )
    assert "baseline" in md
    assert "qwen3.6-flash" in md
    assert "0.81" in md and "0.74" in md and "0.91" in md
    assert "goal" in md and "attack" in md


def test_render_failures_contains_examples():
    misses = [{"segment_id": "h2_00420000", "gt_only": ["goal"], "frames": [{"description": "..."}]}]
    out = render_event_type_misses(misses)
    assert "h2_00420000" in out
    assert "goal" in out

    confusion = {("live", "replay"): 12, ("replay", "live"): 8}
    out = render_scene_type_confusion(confusion)
    assert "live" in out and "replay" in out and "12" in out

    outliers = [{"segment_id": "h1_00100000", "expected": "01:50", "pred": "07:20", "offset_sec": 330}]
    out = render_match_time_outliers(outliers)
    assert "01:50" in out and "07:20" in out


from eval.reporting.compare import render_diff


def test_render_diff_marks_up_and_down():
    baseline = {"event_type_f1": 0.50, "scene_accuracy": 0.85, "halluc_rate": 0.20}
    new      = {"event_type_f1": 0.62, "scene_accuracy": 0.80, "halluc_rate": 0.20}
    md = render_diff("baseline", "exp1", baseline=baseline, new=new)
    assert "event_type_f1" in md
    assert "+0.12" in md or "↑" in md
    assert "-0.05" in md or "↓" in md
    assert "0.20" in md   # unchanged still appears
