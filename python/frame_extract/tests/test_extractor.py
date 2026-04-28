"""Tests for extractor — decode + chain + decode-only.

GPU libs (PyNvVideoCodec, cvcuda, nvimgcodec) are not available locally,
so we mock the GPU pipeline and test the logic flow.

All decode paths go through CreateDemuxer + CreateDecoder (streaming).
File-path APIs internally read file to bytes.
"""

import base64
from contextlib import contextmanager
from io import BytesIO
from unittest.mock import MagicMock, patch, mock_open

import pytest

from frame_extract.common.config import ExtractionConfig


# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------

def _make_mock_av(fps=30.0, width=1920, height=1080, total_frames=150):
    """Create a mock PyAV module that returns the given metadata."""
    mock_av = MagicMock()
    mock_stream = MagicMock()
    mock_stream.average_rate = fps
    mock_stream.width = width
    mock_stream.height = height
    mock_stream.frames = total_frames
    mock_stream.time_base = None
    mock_stream.duration = None
    mock_container = MagicMock()
    mock_container.streams.video = [mock_stream]
    mock_container.__enter__ = MagicMock(return_value=mock_container)
    mock_container.__exit__ = MagicMock(return_value=False)
    mock_av.open.return_value = mock_container
    return mock_av


def _setup_gpu_mocks(n_frames=5):
    """Set up all GPU library mocks for CreateDemuxer pipeline."""
    mock_nvc = MagicMock()
    mock_nvc.OutputColorType.RGB = "RGB"

    # CreateDemuxer + CreateDecoder
    mock_demuxer = MagicMock()
    mock_demuxer.GetNvCodecId.return_value = 1
    mock_demuxer.__iter__ = MagicMock(return_value=iter([MagicMock()]))
    mock_decoder = MagicMock()
    decoded_frames = [MagicMock() for _ in range(n_frames)]
    mock_decoder.Decode.return_value = decoded_frames
    mock_nvc.CreateDemuxer.return_value = mock_demuxer
    mock_nvc.CreateDecoder.return_value = mock_decoder

    # torch
    mock_torch = MagicMock()
    fake_tensors = []
    for _ in decoded_frames:
        t = MagicMock()
        t.shape = (1080, 1920, 3)
        t.clone.return_value = t
        cpu_t = MagicMock()
        cpu_t.numpy.return_value = bytearray(100 * 100 * 3)
        t.cpu.return_value = cpu_t
        fake_tensors.append(t)
    mock_torch.from_dlpack.side_effect = fake_tensors
    mock_torch.as_tensor.side_effect = fake_tensors

    # cvcuda
    mock_cvcuda = MagicMock()
    mock_cvcuda_tensors = [MagicMock() for _ in decoded_frames]
    mock_cvcuda.as_tensor.side_effect = mock_cvcuda_tensors
    resized_tensors = [MagicMock() for _ in decoded_frames]
    mock_cvcuda.resize.side_effect = resized_tensors
    mock_cvcuda.Interp.LINEAR = "LINEAR"

    # nvimgcodec
    mock_nvimgcodec = MagicMock()
    mock_encoder = MagicMock()
    fake_jpeg = b"\xff\xd8\xff\xe0" + b"\x00" * 100

    class FakeCodeStream:
        def __init__(self):
            self.size = len(fake_jpeg)
        def __bytes__(self):
            return fake_jpeg

    mock_encoder.encode.side_effect = [FakeCodeStream() for _ in decoded_frames]
    mock_nvimgcodec.Encoder.return_value = mock_encoder
    mock_nvimgcodec.QualityType.QUALITY = "QUALITY"

    mock_av = _make_mock_av()

    return {
        "nvc": mock_nvc,
        "torch": mock_torch,
        "cvcuda": mock_cvcuda,
        "nvimgcodec": mock_nvimgcodec,
        "av": mock_av,
        "demuxer": mock_demuxer,
        "decoder": mock_decoder,
        "encoder": mock_encoder,
        "fake_jpeg": fake_jpeg,
    }


@contextmanager
def gpu_mocks():
    """Context manager that patches GPU libs in extractor and compressor."""
    mocks = _setup_gpu_mocks()
    with patch("frame_extract.common.extractor.nvc", mocks["nvc"]), \
         patch("frame_extract.common.extractor.torch", mocks["torch"]), \
         patch("frame_extract.common.extractor.av", mocks["av"]), \
         patch("frame_extract.common.compressor.torch", mocks["torch"]), \
         patch("frame_extract.common.compressor.cvcuda", mocks["cvcuda"]), \
         patch("frame_extract.common.compressor.nvimgcodec", mocks["nvimgcodec"]):
        yield mocks


@contextmanager
def gpu_mocks_reusable():
    """Like gpu_mocks but with reusable side_effects (for multi-call tests)."""
    mocks = _setup_gpu_mocks()

    fake_jpeg = mocks["fake_jpeg"]
    def make_cs(*args, **kwargs):
        cs = MagicMock()
        cs.__bytes__ = MagicMock(return_value=fake_jpeg)
        cs.size = len(fake_jpeg)
        return cs
    mocks["encoder"].encode.side_effect = None
    mocks["encoder"].encode.return_value = make_cs()

    def make_tensor(*args, **kwargs):
        t = MagicMock()
        t.shape = (720, 1280, 3)
        t.clone.return_value = t
        cpu_t = MagicMock()
        cpu_t.numpy.return_value = bytearray(100)
        t.cpu.return_value = cpu_t
        return t
    mocks["torch"].from_dlpack.side_effect = None
    mocks["torch"].from_dlpack.return_value = make_tensor()
    mocks["torch"].as_tensor.side_effect = None
    mocks["torch"].as_tensor.return_value = make_tensor()
    mocks["cvcuda"].as_tensor.side_effect = None
    mocks["cvcuda"].as_tensor.return_value = MagicMock()
    mocks["cvcuda"].resize.side_effect = None
    mocks["cvcuda"].resize.return_value = MagicMock()

    # CreateDemuxer returns fresh iterator each time
    def make_demuxer(*args, **kwargs):
        d = MagicMock()
        d.GetNvCodecId.return_value = 1
        d.__iter__ = MagicMock(return_value=iter([MagicMock()]))
        return d
    mocks["nvc"].CreateDemuxer.side_effect = make_demuxer

    decoded = [MagicMock() for _ in range(3)]
    mocks["decoder"].Decode.side_effect = None
    mocks["decoder"].Decode.return_value = decoded

    with patch("frame_extract.common.extractor.nvc", mocks["nvc"]), \
         patch("frame_extract.common.extractor.torch", mocks["torch"]), \
         patch("frame_extract.common.extractor.av", mocks["av"]), \
         patch("frame_extract.common.compressor.torch", mocks["torch"]), \
         patch("frame_extract.common.compressor.cvcuda", mocks["cvcuda"]), \
         patch("frame_extract.common.compressor.nvimgcodec", mocks["nvimgcodec"]):
        yield mocks


FAKE_VIDEO_BYTES = b"\x00" * 100


# ---------------------------------------------------------------------------
# Tests: extract_frames (chain, file path)
# ---------------------------------------------------------------------------

class TestExtractFrames:

    def test_returns_extraction_result(self):
        with gpu_mocks() as mocks:
            from frame_extract.common.extractor import extract_frames
            cfg = ExtractionConfig(strategy="uniform_fps", sample_fps=1.0)
            m = mock_open(read_data=FAKE_VIDEO_BYTES)
            with patch("builtins.open", m):
                result = extract_frames("/fake/video.mp4", cfg)

            assert result.video_path == "/fake/video.mp4"
            assert result.fps == 30.0
            assert result.total_frames == 150
            assert result.frames_sampled == len(result.frames)
            assert result.frames_sampled > 0

    def test_frames_have_base64(self):
        with gpu_mocks() as mocks:
            from frame_extract.common.extractor import extract_frames
            cfg = ExtractionConfig(strategy="uniform_fps", sample_fps=1.0)
            m = mock_open(read_data=FAKE_VIDEO_BYTES)
            with patch("builtins.open", m):
                result = extract_frames("/fake/video.mp4", cfg)

            for fr in result.frames:
                decoded = base64.b64decode(fr.base64_str)
                assert decoded == mocks["fake_jpeg"]

    def test_uses_create_demuxer(self):
        with gpu_mocks() as mocks:
            from frame_extract.common.extractor import extract_frames
            m = mock_open(read_data=FAKE_VIDEO_BYTES)
            with patch("builtins.open", m):
                extract_frames("/fake/video.mp4")
            mocks["nvc"].CreateDemuxer.assert_called_once()
            mocks["nvc"].CreateDecoder.assert_called_once()

    def test_default_config_used_when_none(self):
        with gpu_mocks():
            from frame_extract.common.extractor import extract_frames
            m = mock_open(read_data=FAKE_VIDEO_BYTES)
            with patch("builtins.open", m):
                result = extract_frames("/fake/video.mp4")
            assert result.frames_sampled > 0


# ---------------------------------------------------------------------------
# Tests: extract_frames_from_bytes (chain, bytes input)
# ---------------------------------------------------------------------------

class TestExtractFramesFromBytes:

    def test_returns_extraction_result(self):
        with gpu_mocks():
            from frame_extract.common.extractor import extract_frames_from_bytes
            result = extract_frames_from_bytes(FAKE_VIDEO_BYTES)
            assert result.frames_sampled > 0
            assert result.fps == 30

    def test_empty_bytes_raises(self):
        from frame_extract.common.extractor import extract_frames_from_bytes
        with pytest.raises(ValueError, match="empty"):
            extract_frames_from_bytes(b"")

    def test_custom_config_passed_through(self):
        with gpu_mocks():
            from frame_extract.common.extractor import extract_frames_from_bytes
            cfg = ExtractionConfig(strategy="uniform_n", sample_n=3)
            result = extract_frames_from_bytes(FAKE_VIDEO_BYTES, cfg)
            assert result.frames_sampled > 0

    def test_uses_create_demuxer(self):
        with gpu_mocks() as mocks:
            from frame_extract.common.extractor import extract_frames_from_bytes
            extract_frames_from_bytes(FAKE_VIDEO_BYTES)
            mocks["nvc"].CreateDemuxer.assert_called_once()


# ---------------------------------------------------------------------------
# Tests: FrameExtractor (pooled encoder)
# ---------------------------------------------------------------------------

class TestFrameExtractor:

    def test_context_manager(self):
        with gpu_mocks_reusable():
            from frame_extract.common.extractor import FrameExtractor
            m = mock_open(read_data=FAKE_VIDEO_BYTES)
            with patch("builtins.open", m):
                with FrameExtractor() as ext:
                    result = ext.process("/fake/video.mp4")
                    assert result.frames_sampled > 0

    def test_process_multiple_videos(self):
        with gpu_mocks_reusable():
            from frame_extract.common.extractor import FrameExtractor
            m = mock_open(read_data=FAKE_VIDEO_BYTES)
            with patch("builtins.open", m):
                with FrameExtractor() as ext:
                    r1 = ext.process("/fake/video1.mp4")
                    r2 = ext.process("/fake/video2.mp4")
                    assert r1.frames_sampled > 0
                    assert r2.frames_sampled > 0

    def test_process_bytes(self):
        with gpu_mocks_reusable():
            from frame_extract.common.extractor import FrameExtractor
            with FrameExtractor() as ext:
                result = ext.process_bytes(FAKE_VIDEO_BYTES)
                assert result.frames_sampled > 0

    def test_process_bytes_empty_raises(self):
        with gpu_mocks_reusable():
            from frame_extract.common.extractor import FrameExtractor
            with FrameExtractor() as ext:
                with pytest.raises(ValueError, match="empty"):
                    ext.process_bytes(b"")


# ---------------------------------------------------------------------------
# Tests: decode_frames (decode-only, Scene 2)
# ---------------------------------------------------------------------------

class TestDecodeFrames:

    def test_returns_decode_result(self):
        with gpu_mocks():
            from frame_extract.common.extractor import decode_frames, DecodeResult, RawFrame
            cfg = ExtractionConfig(strategy="uniform_fps", sample_fps=1.0)
            m = mock_open(read_data=FAKE_VIDEO_BYTES)
            with patch("builtins.open", m):
                result = decode_frames("/fake/video.mp4", cfg)

            assert isinstance(result, DecodeResult)
            assert result.video_path == "/fake/video.mp4"
            assert result.fps == 30.0
            assert result.total_frames == 150
            assert result.width == 1920
            assert result.height == 1080
            assert len(result.frames) > 0
            assert all(isinstance(f, RawFrame) for f in result.frames)

    def test_no_compress_called(self):
        """Decode-only should NOT call any compression functions."""
        with gpu_mocks() as mocks:
            from frame_extract.common.extractor import decode_frames
            cfg = ExtractionConfig(strategy="uniform_fps", sample_fps=1.0)
            m = mock_open(read_data=FAKE_VIDEO_BYTES)
            with patch("builtins.open", m):
                decode_frames("/fake/video.mp4", cfg)
            mocks["cvcuda"].resize.assert_not_called()

    def test_raw_frame_has_tensor(self):
        with gpu_mocks():
            from frame_extract.common.extractor import decode_frames
            m = mock_open(read_data=FAKE_VIDEO_BYTES)
            with patch("builtins.open", m):
                result = decode_frames("/fake/video.mp4")
            for f in result.frames:
                assert f.tensor is not None
                assert f.index >= 0

    def test_default_config(self):
        with gpu_mocks():
            from frame_extract.common.extractor import decode_frames
            m = mock_open(read_data=FAKE_VIDEO_BYTES)
            with patch("builtins.open", m):
                result = decode_frames("/fake/video.mp4")
            assert len(result.frames) > 0


class TestDecodeFramesFromBytes:

    def test_empty_bytes_raises(self):
        from frame_extract.common.extractor import decode_frames_from_bytes
        with pytest.raises(ValueError, match="empty"):
            decode_frames_from_bytes(b"")

    def test_returns_decode_result(self):
        with gpu_mocks():
            from frame_extract.common.extractor import decode_frames_from_bytes, DecodeResult
            result = decode_frames_from_bytes(FAKE_VIDEO_BYTES)
            assert isinstance(result, DecodeResult)
            assert len(result.frames) > 0


# ---------------------------------------------------------------------------
# Tests: FrameExtractor decode (Scene 2, pooled)
# ---------------------------------------------------------------------------

class TestFrameExtractorDecode:

    def test_decode_from_path(self):
        with gpu_mocks_reusable():
            from frame_extract.common.extractor import FrameExtractor, DecodeResult
            m = mock_open(read_data=FAKE_VIDEO_BYTES)
            with patch("builtins.open", m):
                with FrameExtractor() as ext:
                    result = ext.decode("/fake/video.mp4")
                    assert isinstance(result, DecodeResult)
                    assert len(result.frames) > 0

    def test_decode_from_bytes(self):
        with gpu_mocks_reusable():
            from frame_extract.common.extractor import FrameExtractor, DecodeResult
            with FrameExtractor() as ext:
                result = ext.decode_bytes(FAKE_VIDEO_BYTES)
                assert isinstance(result, DecodeResult)
                assert len(result.frames) > 0

    def test_decode_bytes_empty_raises(self):
        with gpu_mocks_reusable():
            from frame_extract.common.extractor import FrameExtractor
            with FrameExtractor() as ext:
                with pytest.raises(ValueError, match="empty"):
                    ext.decode_bytes(b"")
