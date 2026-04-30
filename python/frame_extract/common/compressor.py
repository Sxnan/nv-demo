"""GPU image compression pipeline: resize + JPEG encode.

Decoupled from extractor.py so that compression can run independently
(Scene 2: split operators, ndarray input from cross-process).

Pipeline: input tensor/ndarray → CV-CUDA resize → nvImageCodec JPEG encode → base64
"""

import base64
import io as _io
import logging
from dataclasses import dataclass
from typing import Optional, Tuple

try:
    import torch
except ImportError:
    torch = None

try:
    import cvcuda
except ImportError:
    cvcuda = None

try:
    from nvidia import nvimgcodec
except ImportError:
    nvimgcodec = None

try:
    from PIL import Image as _PILImage
except ImportError:
    _PILImage = None

from frame_extract.common.config import ExtractionConfig

logger = logging.getLogger(__name__)


def compute_resize_dims(
    src_h: int, src_w: int,
    tgt_h: int, tgt_w: int,
    keep_aspect: bool,
) -> Tuple[int, int]:
    """Compute target (h, w) respecting aspect ratio. Never upscale."""
    if src_h <= tgt_h and src_w <= tgt_w:
        return src_h, src_w

    if not keep_aspect:
        return tgt_h, tgt_w

    scale = min(tgt_w / src_w, tgt_h / src_h)
    return int(src_h * scale), int(src_w * scale)


def _encode_frame_jpeg(
    frame_tensor,
    encoder,
    quality: int,
    max_bytes: int,
    quality_step: int,
) -> Tuple[bytes, int]:
    """Encode a torch tensor to JPEG, retrying with lower quality if oversized."""
    jpeg_bytes: bytes = b""
    current_quality = max(quality, 1)

    while current_quality >= 1:
        params = nvimgcodec.EncodeParams(
            quality_type=nvimgcodec.QualityType.QUALITY,
            quality_value=current_quality,
        )

        try:
            img = nvimgcodec.as_image(frame_tensor)
        except (TypeError, RuntimeError):
            img = nvimgcodec.as_image(frame_tensor.cpu().numpy())

        code_stream = encoder.encode(img, "jpeg", params=params)
        jpeg_bytes = bytes(code_stream)

        if len(jpeg_bytes) <= max_bytes:
            return jpeg_bytes, current_quality

        current_quality -= quality_step
        logger.warning(
            "Frame exceeds %d bytes (%d), retrying at quality=%d",
            max_bytes, len(jpeg_bytes), max(current_quality, 1),
        )

    logger.warning("Frame still exceeds limit after all retries, returning anyway")
    return jpeg_bytes, 1


def _to_cuda_tensor(input_data):
    """Convert input to CUDA torch.Tensor if not already.

    Accepts:
      - CUDA torch.Tensor (passthrough, zero-copy)
      - numpy.ndarray (H2D copy via torch.from_numpy().cuda())
      - CPU torch.Tensor (.cuda() copy)
    """
    if hasattr(input_data, "__cuda_array_interface__"):
        return input_data  # already on CUDA

    if hasattr(input_data, "cuda"):
        # CPU torch.Tensor
        return input_data.cuda()

    # numpy.ndarray
    return torch.from_numpy(input_data).cuda()


@dataclass
class FrameResult:
    """Single frame compression result."""

    index: int
    jpeg_bytes: bytes
    base64_str: str
    jpeg_size: int
    jpeg_quality: int
    timestamp_ms: float = 0.0


def _compress_frame_cpu(
    ndarray,
    config: ExtractionConfig,
    index: int,
    timestamp_ms: float,
    out_h: int,
    out_w: int,
) -> FrameResult:
    """CPU compression: Pillow resize (LANCZOS) + libjpeg JPEG encode.

    No CUDA / cvcuda / nvimgcodec / torch dependency at runtime on this path.
    """
    if _PILImage is None:
        raise ImportError("Pillow is required for backend='cpu'. Install with: pip install pillow")

    img = _PILImage.fromarray(ndarray, mode="RGB")
    if (out_h, out_w) != (ndarray.shape[0], ndarray.shape[1]):
        img = img.resize((out_w, out_h), _PILImage.LANCZOS)

    quality = max(config.jpeg_quality, 1)
    while quality >= 1:
        buf = _io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=False)
        jpeg_bytes = buf.getvalue()
        if len(jpeg_bytes) <= config.max_frame_bytes:
            break
        logger.warning(
            "CPU frame exceeds %d bytes (%d), retrying at quality=%d",
            config.max_frame_bytes, len(jpeg_bytes), max(quality - config.quality_step_down, 1),
        )
        quality -= config.quality_step_down

    return FrameResult(
        index=index,
        jpeg_bytes=jpeg_bytes,
        base64_str=base64.b64encode(jpeg_bytes).decode("ascii"),
        jpeg_size=len(jpeg_bytes),
        jpeg_quality=max(quality, 1),
        timestamp_ms=timestamp_ms,
    )


def compress_frame(
    input_data,
    config: ExtractionConfig,
    index: int = 0,
    timestamp_ms: float = 0.0,
    *,
    encoder=None,
    out_h: Optional[int] = None,
    out_w: Optional[int] = None,
) -> FrameResult:
    """Compress a single frame: resize + JPEG encode + base64.

    Args:
        input_data: CUDA tensor (H,W,3) or numpy ndarray (H,W,3).
            CUDA tensor → zero-copy to CV-CUDA (Scene 1, GPU backend).
            ndarray (gpu) → H2D copy then CV-CUDA.
            ndarray (cpu) → Pillow resize + JPEG (CPU backend).
        config: Extraction config (resize + JPEG params).
        index: Original frame index in video.
        timestamp_ms: Frame timestamp in milliseconds.
        encoder: Pooled nvimgcodec.Encoder (gpu only), or None to create transient.
        out_h, out_w: Pre-computed output dimensions. If None, computed
            from input shape + config.
    """
    # ── CPU dispatch: happens before any CUDA/cvcuda/nvimgcodec touch ──
    if config.backend == "cpu":
        if out_h is None or out_w is None:
            src_h, src_w = input_data.shape[0], input_data.shape[1]
            out_h, out_w = compute_resize_dims(
                src_h, src_w,
                config.target_height, config.target_width,
                config.keep_aspect_ratio,
            )
        return _compress_frame_cpu(input_data, config, index, timestamp_ms, out_h, out_w)

    # ── GPU path (default) ──
    if encoder is None:
        encoder = nvimgcodec.Encoder()

    cuda_tensor = _to_cuda_tensor(input_data)

    if out_h is None or out_w is None:
        src_h, src_w = cuda_tensor.shape[0], cuda_tensor.shape[1]
        out_h, out_w = compute_resize_dims(
            src_h, src_w,
            config.target_height, config.target_width,
            config.keep_aspect_ratio,
        )

    src_tensor = cvcuda.as_tensor(cuda_tensor, layout="HWC")
    resized = cvcuda.resize(src_tensor, (out_h, out_w, 3), cvcuda.Interp.LINEAR)
    out_tensor = torch.as_tensor(resized.cuda(), device="cuda")

    jpeg_bytes, actual_quality = _encode_frame_jpeg(
        out_tensor, encoder,
        config.jpeg_quality, config.max_frame_bytes,
        config.quality_step_down,
    )

    b64_str = base64.b64encode(jpeg_bytes).decode("ascii")

    return FrameResult(
        index=index,
        jpeg_bytes=jpeg_bytes,
        base64_str=b64_str,
        jpeg_size=len(jpeg_bytes),
        jpeg_quality=actual_quality,
        timestamp_ms=timestamp_ms,
    )


class FrameCompressor:
    """Pooled compressor for batch/repeated use. Reuses encoder instance."""

    def __init__(self, config: Optional[ExtractionConfig] = None) -> None:
        self._config = config or ExtractionConfig()
        # CPU backend: no pooled encoder needed (Pillow has no reusable handle).
        if self._config.backend == "cpu":
            self._encoder = None
        else:
            self._encoder = nvimgcodec.Encoder()

    @property
    def encoder(self):
        """Expose encoder for external use (e.g. FrameExtractor chain mode)."""
        return self._encoder

    def compress(
        self,
        input_data,
        index: int = 0,
        timestamp_ms: float = 0.0,
        *,
        out_h: Optional[int] = None,
        out_w: Optional[int] = None,
    ) -> FrameResult:
        """Compress a single frame with pooled encoder (gpu) or per-call (cpu)."""
        if self._config.backend != "cpu" and self._encoder is None:
            raise RuntimeError("FrameCompressor is closed")
        return compress_frame(
            input_data, self._config, index, timestamp_ms,
            encoder=self._encoder, out_h=out_h, out_w=out_w,
        )

    def close(self) -> None:
        self._encoder = None

    def __enter__(self) -> "FrameCompressor":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
