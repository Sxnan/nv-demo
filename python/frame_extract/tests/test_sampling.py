"""Tests for sampling strategies — RED phase (tests written before implementation)."""

from unittest.mock import MagicMock, patch

import pytest

from frame_extract.common.config import ExtractionConfig
from frame_extract.common.sampling import compute_sample_indices


# ---------------------------------------------------------------------------
# Edge cases common to all strategies
# ---------------------------------------------------------------------------

class TestCommonEdgeCases:

    def test_zero_frames_returns_empty(self):
        cfg = ExtractionConfig(strategy="uniform_fps", sample_fps=2.0)
        assert compute_sample_indices(0, 30.0, cfg) == []

    def test_one_frame_returns_frame_zero(self):
        cfg = ExtractionConfig(strategy="uniform_fps", sample_fps=2.0)
        assert compute_sample_indices(1, 30.0, cfg) == [0]

    def test_result_is_sorted(self):
        cfg = ExtractionConfig(strategy="uniform_fps", sample_fps=2.0)
        indices = compute_sample_indices(300, 30.0, cfg)
        assert indices == sorted(indices)

    def test_result_has_no_duplicates(self):
        cfg = ExtractionConfig(strategy="uniform_fps", sample_fps=2.0)
        indices = compute_sample_indices(300, 30.0, cfg)
        assert len(indices) == len(set(indices))

    def test_first_frame_always_included(self):
        """Frame 0 should always be included for temporal context."""
        cfg = ExtractionConfig(strategy="uniform_fps", sample_fps=0.5)
        indices = compute_sample_indices(300, 30.0, cfg)
        assert 0 in indices

    def test_indices_within_bounds(self):
        cfg = ExtractionConfig(strategy="uniform_fps", sample_fps=2.0)
        total = 300
        indices = compute_sample_indices(total, 30.0, cfg)
        assert all(0 <= i < total for i in indices)


# ---------------------------------------------------------------------------
# Strategy: uniform_n
# ---------------------------------------------------------------------------

class TestUniformN:

    def test_basic_10_frames_from_300(self):
        cfg = ExtractionConfig(strategy="uniform_n", sample_n=10)
        indices = compute_sample_indices(300, 30.0, cfg)
        assert len(indices) == 10

    def test_sample_n_exceeds_total_clamps(self):
        """If sample_n > total_frames, return all frames."""
        cfg = ExtractionConfig(strategy="uniform_n", sample_n=100)
        indices = compute_sample_indices(10, 30.0, cfg)
        assert len(indices) == 10
        assert indices == list(range(10))

    def test_sample_n_equals_total(self):
        cfg = ExtractionConfig(strategy="uniform_n", sample_n=5)
        indices = compute_sample_indices(5, 30.0, cfg)
        assert indices == [0, 1, 2, 3, 4]

    def test_sample_1_returns_frame_zero(self):
        cfg = ExtractionConfig(strategy="uniform_n", sample_n=1)
        indices = compute_sample_indices(300, 30.0, cfg)
        assert indices == [0]

    def test_evenly_spaced(self):
        """10 frames from 100 should be roughly every 10th frame."""
        cfg = ExtractionConfig(strategy="uniform_n", sample_n=10)
        indices = compute_sample_indices(100, 30.0, cfg)
        assert len(indices) == 10
        # First and last should be near boundaries
        assert indices[0] == 0
        assert indices[-1] >= 89  # near end


# ---------------------------------------------------------------------------
# Strategy: uniform_fps
# ---------------------------------------------------------------------------

class TestUniformFPS:

    def test_2fps_from_30fps_10sec(self):
        """30fps * 10s = 300 frames, 2fps target -> ~20 frames."""
        cfg = ExtractionConfig(strategy="uniform_fps", sample_fps=2.0)
        indices = compute_sample_indices(300, 30.0, cfg)
        assert 18 <= len(indices) <= 22  # approximately 20

    def test_1fps_from_30fps_5sec(self):
        """30fps * 5s = 150 frames, 1fps target -> ~5 frames."""
        cfg = ExtractionConfig(strategy="uniform_fps", sample_fps=1.0)
        indices = compute_sample_indices(150, 30.0, cfg)
        assert 4 <= len(indices) <= 6

    def test_fps_higher_than_source_clamps(self):
        """If sample_fps >= source_fps, should return every frame."""
        cfg = ExtractionConfig(strategy="uniform_fps", sample_fps=60.0)
        indices = compute_sample_indices(10, 30.0, cfg)
        assert indices == list(range(10))

    def test_very_low_fps(self):
        """0.5fps from 30fps 10sec = ~5 frames."""
        cfg = ExtractionConfig(strategy="uniform_fps", sample_fps=0.5)
        indices = compute_sample_indices(300, 30.0, cfg)
        assert 4 <= len(indices) <= 6

    def test_step_calculation(self):
        """30fps / 2fps = step of 15."""
        cfg = ExtractionConfig(strategy="uniform_fps", sample_fps=2.0)
        indices = compute_sample_indices(300, 30.0, cfg)
        # Check approximate step between consecutive indices
        steps = [indices[i + 1] - indices[i] for i in range(len(indices) - 1)]
        assert all(14 <= s <= 16 for s in steps)


# ---------------------------------------------------------------------------
# Strategy: interval
# ---------------------------------------------------------------------------

class TestInterval:

    def test_1sec_interval_from_10sec_video(self):
        """10 seconds, 1 sec interval -> ~10 frames."""
        cfg = ExtractionConfig(strategy="interval", sample_interval_sec=1.0)
        indices = compute_sample_indices(300, 30.0, cfg)  # 10 sec at 30fps
        assert 9 <= len(indices) <= 11

    def test_2sec_interval(self):
        """10 seconds, 2 sec interval -> ~5 frames."""
        cfg = ExtractionConfig(strategy="interval", sample_interval_sec=2.0)
        indices = compute_sample_indices(300, 30.0, cfg)
        assert 4 <= len(indices) <= 6

    def test_interval_longer_than_video(self):
        """Interval exceeds video duration -> only frame 0."""
        cfg = ExtractionConfig(strategy="interval", sample_interval_sec=100.0)
        indices = compute_sample_indices(150, 30.0, cfg)  # 5 sec video
        assert indices == [0]

    def test_half_sec_interval(self):
        """0.5 sec interval from 30fps = step of 15 frames, same as 2fps."""
        cfg = ExtractionConfig(strategy="interval", sample_interval_sec=0.5)
        indices = compute_sample_indices(300, 30.0, cfg)
        assert 18 <= len(indices) <= 22


# ---------------------------------------------------------------------------
# Strategy: keyframe (I-frame extraction via PyAV)
# ---------------------------------------------------------------------------

def _make_mock_av(keyframe_indices):
    """Create a mock av module that returns packets with specified keyframe positions."""
    mock_av = MagicMock()
    mock_container = MagicMock()
    mock_av.open.return_value.__enter__ = MagicMock(return_value=mock_container)
    mock_av.open.return_value.__exit__ = MagicMock(return_value=False)

    mock_stream = MagicMock()
    mock_stream.average_rate = 30  # 30fps
    mock_stream.time_base = MagicMock()
    mock_stream.time_base.__float__ = MagicMock(return_value=1 / 30.0)
    mock_container.streams.video = [mock_stream]

    # Build packets: keyframe at specified indices
    packets = []
    for i in range(max(keyframe_indices) + 50 if keyframe_indices else 10):
        pkt = MagicMock()
        pkt.is_keyframe = i in keyframe_indices
        pkt.pts = i
        pkt.dts = i
        pkt.stream = mock_stream
        packets.append(pkt)

    mock_container.demux.return_value = packets
    return mock_av


class TestKeyframe:

    def test_returns_keyframe_indices(self):
        """Should return only I-frame positions."""
        mock_av = _make_mock_av(keyframe_indices=[0, 30, 60, 90, 120])
        cfg = ExtractionConfig(strategy="keyframe")

        with patch("frame_extract.common.sampling.av", mock_av):
            indices = compute_sample_indices(150, 30.0, cfg, video_path="/fake/video.mp4")

        assert 0 in indices
        assert 30 in indices
        assert 60 in indices
        # Should not contain non-keyframe indices
        assert 15 not in indices
        assert 45 not in indices

    def test_requires_video_path(self):
        """keyframe strategy needs video_path to read I-frame positions."""
        cfg = ExtractionConfig(strategy="keyframe")
        with pytest.raises(ValueError, match="video_path"):
            compute_sample_indices(150, 30.0, cfg)  # no video_path

    def test_no_keyframes_returns_frame_zero(self):
        """If no keyframes detected, should still return frame 0."""
        mock_av = _make_mock_av(keyframe_indices=[])
        cfg = ExtractionConfig(strategy="keyframe")

        with patch("frame_extract.common.sampling.av", mock_av):
            indices = compute_sample_indices(150, 30.0, cfg, video_path="/fake/video.mp4")

        assert indices == [0]

    def test_keyframes_within_bounds(self):
        """Keyframe indices beyond total_frames should be excluded."""
        mock_av = _make_mock_av(keyframe_indices=[0, 30, 60, 200])
        cfg = ExtractionConfig(strategy="keyframe")

        with patch("frame_extract.common.sampling.av", mock_av):
            indices = compute_sample_indices(100, 30.0, cfg, video_path="/fake/video.mp4")

        assert all(0 <= i < 100 for i in indices)
        assert 200 not in indices

    def test_result_sorted_deduped(self):
        """Should return sorted, deduplicated indices."""
        mock_av = _make_mock_av(keyframe_indices=[60, 0, 30, 0])
        cfg = ExtractionConfig(strategy="keyframe")

        with patch("frame_extract.common.sampling.av", mock_av):
            indices = compute_sample_indices(150, 30.0, cfg, video_path="/fake/video.mp4")

        assert indices == sorted(set(indices))


# ---------------------------------------------------------------------------
# Reserved strategies
# ---------------------------------------------------------------------------

class TestReservedStrategies:

    @pytest.mark.parametrize("strategy", [
        "scene", "motion", "hash_dedup", "cluster", "maxinfo", "hybrid",
    ])
    def test_reserved_raises_not_implemented(self, strategy):
        cfg = ExtractionConfig(strategy=strategy)
        with pytest.raises(NotImplementedError, match=strategy):
            compute_sample_indices(300, 30.0, cfg)

    def test_unknown_strategy_raises_value_error(self):
        cfg = ExtractionConfig(strategy="totally_invalid")
        cfg.strategy = "totally_invalid"  # bypass validate
        with pytest.raises(ValueError, match="Unknown strategy"):
            compute_sample_indices(300, 30.0, cfg)
