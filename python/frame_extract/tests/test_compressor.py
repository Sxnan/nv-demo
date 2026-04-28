"""Tests for compressor — resize + JPEG encode pipeline."""

from unittest.mock import MagicMock, patch

import pytest

from frame_extract.common.config import ExtractionConfig
from frame_extract.common.compressor import (
    compute_resize_dims,
    _to_cuda_tensor,
    FrameResult,
)


class TestComputeResizeDims:

    def test_no_upscale(self):
        assert compute_resize_dims(720, 1280, 1080, 1920, True) == (720, 1280)

    def test_downscale_keep_aspect_16_9(self):
        h, w = compute_resize_dims(1080, 1920, 720, 1280, True)
        assert (h, w) == (720, 1280)

    def test_downscale_keep_aspect_ultrawide(self):
        h, w = compute_resize_dims(800, 1920, 720, 1280, True)
        assert w == 1280
        assert h < 720  # ultrawide: height limited by width scale

    def test_downscale_no_aspect(self):
        h, w = compute_resize_dims(1080, 1920, 640, 640, False)
        assert (h, w) == (640, 640)

    def test_exact_match(self):
        assert compute_resize_dims(720, 1280, 720, 1280, True) == (720, 1280)


class TestToCudaTensor:

    def test_cuda_tensor_passthrough(self):
        """CUDA tensor with __cuda_array_interface__ should be returned as-is."""
        mock_tensor = MagicMock()
        mock_tensor.__cuda_array_interface__ = {}
        result = _to_cuda_tensor(mock_tensor)
        assert result is mock_tensor

    def test_cpu_tensor_calls_cuda(self):
        """CPU tensor with .cuda() method should be transferred."""
        mock_tensor = MagicMock(spec=["cuda"])
        del mock_tensor.__cuda_array_interface__  # ensure not CUDA
        mock_cuda = MagicMock()
        mock_tensor.cuda.return_value = mock_cuda
        result = _to_cuda_tensor(mock_tensor)
        mock_tensor.cuda.assert_called_once()
        assert result is mock_cuda

    def test_ndarray_calls_from_numpy(self):
        """numpy ndarray should be converted via torch.from_numpy().cuda()."""
        mock_ndarray = MagicMock(spec=["shape", "dtype"])  # no cuda, no __cuda_array_interface__
        del mock_ndarray.__cuda_array_interface__
        mock_cuda = MagicMock()
        mock_cpu = MagicMock()
        mock_cpu.cuda.return_value = mock_cuda

        with patch("frame_extract.common.compressor.torch") as mock_torch:
            mock_torch.from_numpy.return_value = mock_cpu
            result = _to_cuda_tensor(mock_ndarray)
            mock_torch.from_numpy.assert_called_once_with(mock_ndarray)
            mock_cpu.cuda.assert_called_once()
            assert result is mock_cuda


class TestCompressFrame:

    def test_compress_returns_frame_result(self):
        mock_torch = MagicMock()
        mock_cvcuda = MagicMock()
        mock_nvimgcodec = MagicMock()

        fake_jpeg = b"\xff\xd8\xff\xe0" + b"\x00" * 100

        class FakeCodeStream:
            def __bytes__(self):
                return fake_jpeg

        mock_encoder = MagicMock()
        mock_encoder.encode.return_value = FakeCodeStream()

        mock_input = MagicMock()
        mock_input.__cuda_array_interface__ = {}
        mock_input.shape = (1080, 1920, 3)

        with patch("frame_extract.common.compressor.torch", mock_torch), \
             patch("frame_extract.common.compressor.cvcuda", mock_cvcuda), \
             patch("frame_extract.common.compressor.nvimgcodec", mock_nvimgcodec):
            from frame_extract.common.compressor import compress_frame
            cfg = ExtractionConfig()
            result = compress_frame(
                mock_input, cfg, index=42, timestamp_ms=1500.0,
                encoder=mock_encoder, out_h=720, out_w=1280,
            )

            assert isinstance(result, FrameResult)
            assert result.index == 42
            assert result.timestamp_ms == 1500.0
            assert result.jpeg_bytes == fake_jpeg
            assert result.jpeg_size == len(fake_jpeg)


class TestFrameCompressor:

    def test_pooled_compress(self):
        mock_torch = MagicMock()
        mock_cvcuda = MagicMock()
        mock_nvimgcodec = MagicMock()

        fake_jpeg = b"\xff\xd8" + b"\x00" * 50

        class FakeCodeStream:
            def __bytes__(self):
                return fake_jpeg

        mock_encoder = MagicMock()
        mock_encoder.encode.return_value = FakeCodeStream()
        mock_nvimgcodec.Encoder.return_value = mock_encoder

        mock_input = MagicMock()
        mock_input.__cuda_array_interface__ = {}
        mock_input.shape = (1080, 1920, 3)

        with patch("frame_extract.common.compressor.torch", mock_torch), \
             patch("frame_extract.common.compressor.cvcuda", mock_cvcuda), \
             patch("frame_extract.common.compressor.nvimgcodec", mock_nvimgcodec):
            from frame_extract.common.compressor import FrameCompressor
            with FrameCompressor() as comp:
                r1 = comp.compress(mock_input, index=0)
                r2 = comp.compress(mock_input, index=1)
                assert r1.index == 0
                assert r2.index == 1
                # Encoder should be created only once (pooled)
                mock_nvimgcodec.Encoder.assert_called_once()

    def test_compress_after_close_raises(self):
        mock_nvimgcodec = MagicMock()
        with patch("frame_extract.common.compressor.nvimgcodec", mock_nvimgcodec):
            from frame_extract.common.compressor import FrameCompressor
            comp = FrameCompressor()
            comp.close()
            with pytest.raises(RuntimeError, match="closed"):
                comp.compress(MagicMock())
