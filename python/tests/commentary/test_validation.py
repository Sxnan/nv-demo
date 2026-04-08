import pytest
from nv_demo.commentary.validation import validate_frame_descriptions, filter_fourth_wall


def test_score_monotonicity_keeps_valid_scores():
    frames = [
        {"frame_seq": 0, "offset_ms": 0, "score": "0-0", "event_type": ["attack"], "event_confidence": "high", "scene_type": "live", "description": "d0"},
        {"frame_seq": 1, "offset_ms": 1000, "score": "1-0", "event_type": ["goal"], "event_confidence": "high", "scene_type": "live", "description": "d1"},
        {"frame_seq": 2, "offset_ms": 2000, "score": "2-0", "event_type": None, "event_confidence": "medium", "scene_type": "live", "description": "d2"},
    ]
    result = validate_frame_descriptions(frames)
    assert result[0]["score"] == "0-0"
    assert result[1]["score"] == "1-0"
    assert result[2]["score"] == "2-0"


def test_score_monotonicity_fixes_regression():
    frames = [
        {"frame_seq": 0, "offset_ms": 0, "score": "1-0", "event_type": None, "event_confidence": "medium", "scene_type": "live", "description": "d0"},
        {"frame_seq": 1, "offset_ms": 1000, "score": "0-0", "event_type": None, "event_confidence": "low", "scene_type": "live", "description": "d1"},
        {"frame_seq": 2, "offset_ms": 2000, "score": "2-0", "event_type": ["goal"], "event_confidence": "high", "scene_type": "live", "description": "d2"},
    ]
    result = validate_frame_descriptions(frames)
    assert result[0]["score"] == "1-0"
    assert result[1]["score"] == "1-0"  # fixed: was 0-0
    assert result[2]["score"] == "2-0"


def test_score_null_preserved():
    frames = [
        {"frame_seq": 0, "offset_ms": 0, "score": "1-0", "event_type": None, "event_confidence": "medium", "scene_type": "live", "description": "d0"},
        {"frame_seq": 1, "offset_ms": 1000, "score": None, "event_type": None, "event_confidence": "medium", "scene_type": "live", "description": "d1"},
    ]
    result = validate_frame_descriptions(frames)
    assert result[0]["score"] == "1-0"
    assert result[1]["score"] is None


def test_low_confidence_filters_event_type():
    frames = [
        {"frame_seq": 0, "offset_ms": 0, "score": None, "event_type": ["goal"], "event_confidence": "low", "scene_type": "live", "description": "d0"},
    ]
    result = validate_frame_descriptions(frames)
    assert result[0]["event_type"] is None


def test_high_confidence_keeps_event_type():
    frames = [
        {"frame_seq": 0, "offset_ms": 0, "score": None, "event_type": ["goal"], "event_confidence": "high", "scene_type": "live", "description": "d0"},
    ]
    result = validate_frame_descriptions(frames)
    assert result[0]["event_type"] == ["goal"]


def test_non_live_scene_clears_event_type():
    frames = [
        {"frame_seq": 0, "offset_ms": 0, "score": None, "event_type": ["goal"], "event_confidence": "high", "scene_type": "replay", "description": "d0"},
        {"frame_seq": 1, "offset_ms": 1000, "score": None, "event_type": ["attack"], "event_confidence": "medium", "scene_type": "celebration", "description": "d1"},
    ]
    result = validate_frame_descriptions(frames)
    assert result[0]["event_type"] is None
    assert result[1]["event_type"] is None


def test_all_rules_combined():
    frames = [
        {"frame_seq": 0, "offset_ms": 0, "score": "2-1", "event_type": ["goal"], "event_confidence": "high", "scene_type": "live", "description": "d0"},
        {"frame_seq": 1, "offset_ms": 1000, "score": "1-0", "event_type": ["attack"], "event_confidence": "low", "scene_type": "replay", "description": "d1"},
    ]
    result = validate_frame_descriptions(frames)
    assert result[0]["score"] == "2-1"
    assert result[0]["event_type"] == ["goal"]
    assert result[1]["score"] == "2-1"  # fixed regression
    assert result[1]["event_type"] is None  # cleared by both low confidence and non-live


def test_empty_input():
    assert validate_frame_descriptions([]) == []


def test_filter_fourth_wall_removes_phrases():
    text = "从视频中可以看到，巴西队发动了进攻。根据画面显示，比分已经变为2-0。"
    result = filter_fourth_wall(text)
    assert "从视频中可以看到" not in result
    assert "根据画面显示" not in result
    assert "巴西队发动了进攻" in result
    assert "比分已经变为2-0" in result


def test_filter_fourth_wall_variants():
    cases = [
        ("从画面中可以看到球员在跑动", "球员在跑动"),
        ("画面中显示比分为1-0", "比分为1-0"),
        ("从画面上看，形势紧张", "形势紧张"),
        ("视频显示球飞向球门", "球飞向球门"),
        ("可以观察到防守队员失位", "防守队员失位"),
    ]
    for input_text, expected_fragment in cases:
        result = filter_fourth_wall(input_text)
        assert expected_fragment in result, f"Expected '{expected_fragment}' in '{result}'"


def test_filter_fourth_wall_no_match():
    text = "巴西队发动了漂亮的进攻，皮球直挂死角！"
    assert filter_fourth_wall(text) == text


def test_filter_fourth_wall_cleans_punctuation():
    text = "从视频中可以看到，巴西队进球了"
    result = filter_fourth_wall(text)
    assert result == "巴西队进球了"
