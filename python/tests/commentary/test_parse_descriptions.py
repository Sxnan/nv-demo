import json
from nv_demo.commentary.frame_description_agent import _parse_descriptions

_SAMPLE_FRAMES = [
    {"frame_seq": 0, "frame_offset_ms": 0, "frame_bytes": "", "mime_type": "image/jpeg"},
    {"frame_seq": 1, "frame_offset_ms": 1000, "frame_bytes": "", "mime_type": "image/jpeg"},
]


def test_parse_valid_structured_json():
    response = json.dumps([
        {"frame_seq": 0, "score": "1-0", "event_type": ["attack"], "event_confidence": "high", "scene_type": "live", "description": "球员控球"},
        {"frame_seq": 1, "score": "2-0", "event_type": ["goal"], "event_confidence": "high", "scene_type": "live", "description": "进球了"},
    ])
    result = _parse_descriptions(response, _SAMPLE_FRAMES)
    assert len(result) == 2
    assert result[0]["score"] == "1-0"
    assert result[0]["event_type"] == ["attack"]
    assert result[0]["event_confidence"] == "high"
    assert result[0]["scene_type"] == "live"
    assert result[0]["description"] == "球员控球"
    assert result[0]["offset_ms"] == 0
    assert result[1]["score"] == "2-0"
    assert result[1]["event_type"] == ["goal"]


def test_parse_structured_json_with_code_fences():
    response = "```json\n" + json.dumps([
        {"frame_seq": 0, "score": None, "event_type": None, "event_confidence": "low", "scene_type": "replay", "description": "回放"},
    ]) + "\n```"
    result = _parse_descriptions(response, _SAMPLE_FRAMES[:1])
    assert result[0]["score"] is None
    assert result[0]["scene_type"] == "replay"


def test_parse_invalid_event_type_coerced_to_null():
    response = json.dumps([
        {"frame_seq": 0, "score": "1-0", "event_type": "goal", "event_confidence": "high", "scene_type": "live", "description": "desc"},
    ])
    result = _parse_descriptions(response, _SAMPLE_FRAMES[:1])
    assert result[0]["event_type"] is None


def test_parse_missing_structured_fields_default_to_null():
    response = json.dumps([
        {"frame_seq": 0, "description": "只有描述"},
    ])
    result = _parse_descriptions(response, _SAMPLE_FRAMES[:1])
    assert result[0]["description"] == "只有描述"
    assert result[0]["score"] is None
    assert result[0]["event_type"] is None
    assert result[0]["event_confidence"] is None
    assert result[0]["scene_type"] is None


def test_parse_regex_fallback():
    response = '[{"frame_seq": 0, "description": "提取到的描述"'  # missing closing
    result = _parse_descriptions(response, _SAMPLE_FRAMES[:1])
    assert "提取到的描述" in result[0]["description"]


def test_parse_raw_text_fallback():
    response = "这不是JSON，只是普通文字描述"
    result = _parse_descriptions(response, _SAMPLE_FRAMES[:1])
    assert response in result[0]["description"]
