"""Tests for ExtractionConfig — RED phase (tests written before implementation)."""

import pytest

from frame_extract.common.config import ExtractionConfig


class TestExtractionConfigDefaults:
    """Default values should match the plan."""

    def test_default_strategy(self):
        cfg = ExtractionConfig()
        assert cfg.strategy == "uniform_fps"

    def test_default_sample_fps(self):
        cfg = ExtractionConfig()
        assert cfg.sample_fps == 2.0

    def test_default_sample_n(self):
        cfg = ExtractionConfig()
        assert cfg.sample_n == 10

    def test_default_interval(self):
        cfg = ExtractionConfig()
        assert cfg.sample_interval_sec == 1.0

    def test_default_resize(self):
        cfg = ExtractionConfig()
        assert cfg.target_width == 1280
        assert cfg.target_height == 720
        assert cfg.keep_aspect_ratio is True

    def test_default_jpeg(self):
        cfg = ExtractionConfig()
        assert cfg.jpeg_quality == 85
        assert cfg.max_frame_bytes == 7_500_000
        assert cfg.quality_step_down == 5

    def test_default_gpu(self):
        cfg = ExtractionConfig()
        assert cfg.gpu_id == 0
        assert cfg.batch_size == 32


class TestExtractionConfigCustom:
    """Custom values should be accepted."""

    def test_custom_strategy(self):
        cfg = ExtractionConfig(strategy="uniform_n")
        assert cfg.strategy == "uniform_n"

    def test_custom_sample_fps(self):
        cfg = ExtractionConfig(sample_fps=1.0)
        assert cfg.sample_fps == 1.0

    def test_custom_resize(self):
        cfg = ExtractionConfig(target_width=640, target_height=480)
        assert cfg.target_width == 640
        assert cfg.target_height == 480


class TestExtractionConfigValidate:
    """validate() should catch invalid configs."""

    def test_valid_config_passes(self):
        cfg = ExtractionConfig()
        cfg.validate()  # should not raise

    def test_invalid_strategy_raises(self):
        cfg = ExtractionConfig(strategy="nonexistent")
        with pytest.raises(ValueError, match="strategy"):
            cfg.validate()

    def test_negative_sample_n_raises(self):
        cfg = ExtractionConfig(strategy="uniform_n", sample_n=0)
        with pytest.raises(ValueError, match="sample_n"):
            cfg.validate()

    def test_negative_sample_fps_raises(self):
        cfg = ExtractionConfig(strategy="uniform_fps", sample_fps=0)
        with pytest.raises(ValueError, match="sample_fps"):
            cfg.validate()

    def test_negative_interval_raises(self):
        cfg = ExtractionConfig(strategy="interval", sample_interval_sec=0)
        with pytest.raises(ValueError, match="sample_interval_sec"):
            cfg.validate()

    def test_quality_out_of_range_raises(self):
        cfg = ExtractionConfig(jpeg_quality=101)
        with pytest.raises(ValueError, match="jpeg_quality"):
            cfg.validate()

    def test_quality_negative_raises(self):
        cfg = ExtractionConfig(jpeg_quality=-1)
        with pytest.raises(ValueError, match="jpeg_quality"):
            cfg.validate()

    def test_zero_width_raises(self):
        cfg = ExtractionConfig(target_width=0)
        with pytest.raises(ValueError, match="target_width"):
            cfg.validate()

    def test_zero_height_raises(self):
        cfg = ExtractionConfig(target_height=0)
        with pytest.raises(ValueError, match="target_height"):
            cfg.validate()

    def test_zero_max_frame_bytes_raises(self):
        cfg = ExtractionConfig(max_frame_bytes=0)
        with pytest.raises(ValueError, match="max_frame_bytes"):
            cfg.validate()

    def test_zero_batch_size_raises(self):
        cfg = ExtractionConfig(batch_size=0)
        with pytest.raises(ValueError, match="batch_size"):
            cfg.validate()

    def test_reserved_strategy_accepted(self):
        """Reserved strategies should pass validate (they exist, just not implemented)."""
        for s in ("keyframe", "scene", "motion", "hash_dedup", "cluster", "maxinfo", "hybrid"):
            cfg = ExtractionConfig(strategy=s)
            cfg.validate()  # should not raise
