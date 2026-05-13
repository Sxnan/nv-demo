import json
from unittest.mock import MagicMock
from nv_demo.commentary.frame_description_udf import (
    SYSTEM_PROMPT, build_batch_messages, parse_descriptions, describe_frames_batch,
    _SYSTEM_PROMPT, _build_batch_messages, _parse_descriptions,
)


def test_public_aliases_match_private():
    assert SYSTEM_PROMPT is _SYSTEM_PROMPT
    assert build_batch_messages is _build_batch_messages
    assert parse_descriptions is _parse_descriptions


def test_describe_frames_batch_splits_into_sub_batches_and_calls_in_parallel():
    frames = [
        {"frame_seq": i, "frame_offset_ms": i * 500, "frame_bytes": "", "mime_type": "image/jpeg"}
        for i in range(4)
    ]
    mock_client = MagicMock()

    def fake_create(model, messages, **kw):
        idx = int("frame 0" in messages[1]["content"][1]["text"] or "frame 2" in messages[1]["content"][1]["text"])
        first_seq = frames[0 if idx == 1 else 2]["frame_seq"]
        payload = [
            {"frame_seq": first_seq, "description": f"d{first_seq}", "event_type": None,
             "event_confidence": None, "scene_type": "live", "score": None, "match_time": None},
            {"frame_seq": first_seq + 1, "description": f"d{first_seq+1}", "event_type": None,
             "event_confidence": None, "scene_type": "live", "score": None, "match_time": None},
        ]
        resp = MagicMock()
        resp.choices = [MagicMock(message=MagicMock(content=json.dumps(payload)))]
        return resp

    mock_client.chat.completions.create.side_effect = fake_create

    result = describe_frames_batch(mock_client, "test-model", frames, {}, parallelism=2)
    assert len(result) == 4
    assert mock_client.chat.completions.create.call_count == 2
    assert [r["frame_seq"] for r in result] == [0, 1, 2, 3]


def test_describe_frames_batch_empty_returns_empty():
    mock_client = MagicMock()
    result = describe_frames_batch(mock_client, "test-model", [], {})
    assert result == []
    mock_client.chat.completions.create.assert_not_called()
