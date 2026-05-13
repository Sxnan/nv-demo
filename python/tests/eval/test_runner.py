from unittest.mock import MagicMock, patch
from pathlib import Path
from eval.cache import VLMCache
from eval.segment_builder import EvalSegment
from eval.runner import EvalRunConfig, evaluate_segment


def _seg(half=1, start=10_000, end=20_000):
    return EvalSegment(half=half, start_ms=start, end_ms=end,
                       video_path=Path("/fake/1_720p.mp4"), category="event")


def test_evaluate_segment_uses_cache_on_second_call(tmp_path):
    cache = VLMCache(tmp_path)
    cfg = EvalRunConfig(name="t", model="m")
    frames = [{"frame_seq": 0, "frame_offset_ms": 10_000, "frame_bytes": b"a"},
              {"frame_seq": 1, "frame_offset_ms": 10_500, "frame_bytes": b"b"}]
    fake_result = [{"frame_seq": 0, "description": "x", "event_type": None,
                    "event_confidence": None, "scene_type": "live",
                    "score": None, "match_time": None, "offset_ms": 10_000},
                   {"frame_seq": 1, "description": "y", "event_type": None,
                    "event_confidence": None, "scene_type": "live",
                    "score": None, "match_time": None, "offset_ms": 10_500}]

    with patch("eval.runner.describe_frames_batch", return_value=fake_result) as mock:
        out1 = evaluate_segment(_seg(), frames, client=MagicMock(),
                                config=cfg, cache=cache)
        out2 = evaluate_segment(_seg(), frames, client=MagicMock(),
                                config=cfg, cache=cache)
        assert out1 == out2 == fake_result
        assert mock.call_count == 1   # second call hits cache


def test_evaluate_segment_empty_frames_returns_empty(tmp_path):
    cache = VLMCache(tmp_path)
    cfg = EvalRunConfig(name="t", model="m")
    out = evaluate_segment(_seg(), [], client=MagicMock(), config=cfg, cache=cache)
    assert out == []
