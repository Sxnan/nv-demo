from pathlib import Path
from eval.data_loader import LabeledEvent
from eval.segment_builder import (
    EvalSegment, build_segments, sample_subset, build_score_timeline,
    SEGMENT_DURATION_MS,
)

VIDEO_1 = Path("/fake/1_720p.mp4")
VIDEO_2 = Path("/fake/2_720p.mp4")


def _mk(half, pos_ms, source="v2", **kw):
    return LabeledEvent(
        half=half, position_ms=pos_ms,
        video_path=VIDEO_1 if half == 1 else VIDEO_2,
        source=source, raw_label="x", **kw,
    )


def test_build_segments_covers_two_halves_each_45min():
    segs = build_segments(half_duration_ms=2_700_000)
    assert len(segs) == 2 * 270
    assert segs[0].half == 1
    assert segs[0].start_ms == 0
    assert segs[0].end_ms == SEGMENT_DURATION_MS
    assert segs[269].end_ms == 2_700_000
    assert segs[270].half == 2
    assert segs[270].start_ms == 0


def test_sample_subset_picks_event_empty_and_replay_segments():
    segs = build_segments(half_duration_ms=2_700_000)
    v2 = [_mk(1, 5_000, mapped_event_type="goal"),
          _mk(1, 15_500, mapped_event_type="attack"),
          _mk(2, 100_000, mapped_event_type="dead_ball")]
    cameras_replay = [_mk(1, 25_000, source="cameras", mapped_scene_type="replay"),
                      _mk(1, 35_000, source="cameras", mapped_scene_type="replay")]
    sampled = sample_subset(segs, v2_events=v2, replay_events=cameras_replay,
                            n_empty=2, n_replay=2, seed=42)
    assert any(s.start_ms == 0 and s.half == 1 for s in sampled)            # 5_000
    assert any(s.start_ms == 10_000 and s.half == 1 for s in sampled)       # 15_500
    assert any(s.start_ms == 100_000 and s.half == 2 for s in sampled)      # 100_000
    event_seg_count = sum(1 for s in sampled if s.category == "event")
    empty_count = sum(1 for s in sampled if s.category == "empty")
    replay_count = sum(1 for s in sampled if s.category == "replay")
    assert event_seg_count >= 3 and empty_count == 2 and replay_count == 2


def test_build_score_timeline():
    goals = [
        _mk(2, 430_040, mapped_event_type="goal", team="away"),
        _mk(2, 1_811_680, mapped_event_type="goal", team="home"),
        _mk(2, 1_914_301, mapped_event_type="goal", team="away"),
    ]
    timeline = build_score_timeline(goals)
    assert timeline.score_at(half=1, position_ms=0) == "0-0"
    assert timeline.score_at(half=2, position_ms=0) == "0-0"
    assert timeline.score_at(half=2, position_ms=430_040) == "0-1"
    assert timeline.score_at(half=2, position_ms=1_811_680) == "1-1"
    assert timeline.score_at(half=2, position_ms=1_914_301) == "1-2"
