from pathlib import Path
from eval.data_loader import LabeledEvent
from eval.segment_builder import EvalSegment, ScoreTimeline
from eval.ground_truth import (
    events_in_segment, active_camera_at, expected_clock, expected_score, is_score_ambiguous,
)


VP = Path("/fake/1_720p.mp4")


def _v2(half, pos, mapped, label="x", team="home"):
    return LabeledEvent(half=half, position_ms=pos, video_path=VP, source="v2",
                       raw_label=label, mapped_event_type=mapped, team=team)


def _cam(half, pos, scene):
    return LabeledEvent(half=half, position_ms=pos, video_path=VP, source="cameras",
                       raw_label="x", mapped_scene_type=scene)


def test_events_in_segment_with_1s_tolerance():
    seg = EvalSegment(half=1, start_ms=10_000, end_ms=20_000, video_path=VP, category="event")
    v2 = [_v2(1, 9_500, "goal"),     # inside tol (-1000 to 21000)
          _v2(1, 15_000, "attack"),  # inside core
          _v2(1, 20_500, "foul"),    # inside tol on right
          _v2(1, 22_000, "kickoff"), # outside
          _v2(2, 15_000, "goal")]    # wrong half
    assert events_in_segment(seg, v2, tolerance_ms=1_000) == {"goal", "attack", "foul"}


def test_active_camera_at_picks_most_recent_le_t():
    cams = [_cam(1, 0, "live"), _cam(1, 5_000, "replay"), _cam(1, 12_000, "live")]
    assert active_camera_at(1, 3_000, cams) == "live"
    assert active_camera_at(1, 5_000, cams) == "replay"
    assert active_camera_at(1, 11_999, cams) == "replay"
    assert active_camera_at(1, 12_000, cams) == "live"


def test_active_camera_returns_none_before_first_anno():
    cams = [_cam(1, 30_000, "live")]
    assert active_camera_at(1, 5_000, cams) is None


def test_expected_clock_continuous():
    assert expected_clock(1, 0, convention="continuous") == "00:00"
    assert expected_clock(1, 430_040, convention="continuous") == "07:10"
    assert expected_clock(2, 0, convention="continuous") == "45:00"
    assert expected_clock(2, 430_040, convention="continuous") == "52:10"


def test_expected_clock_half_resetting():
    assert expected_clock(2, 430_040, convention="half-resetting") == "07:10"


def test_expected_score_uses_timeline():
    timeline = ScoreTimeline(points=[(2, 430_040, "0-1"), (2, 1_811_680, "1-1"), (2, 1_914_301, "1-2")])
    assert expected_score(half=1, position_ms=10_000, timeline=timeline) == "0-0"
    assert expected_score(half=2, position_ms=429_000, timeline=timeline) == "0-0"
    assert expected_score(half=2, position_ms=430_040, timeline=timeline) == "0-1"
    assert expected_score(half=2, position_ms=2_000_000, timeline=timeline) == "1-2"


def test_is_score_ambiguous_within_5s_of_goal():
    timeline = ScoreTimeline(points=[(2, 430_040, "0-1")])
    assert is_score_ambiguous(half=2, position_ms=430_040 - 4_000, timeline=timeline) is True
    assert is_score_ambiguous(half=2, position_ms=430_040 + 5_000, timeline=timeline) is True
    assert is_score_ambiguous(half=2, position_ms=430_040 + 6_000, timeline=timeline) is False
