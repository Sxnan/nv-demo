"""Core GPU frame extraction pipeline.

Decode and compress are decoupled:
- Decode: PyNvVideoCodec CreateDemuxer + CreateDecoder (streaming callback, zero file IO)
- Compress: CV-CUDA resize + nvImageCodec JPEG encode (see compressor.py)

Two consumption patterns:
- Scene 1 (chain): extract_frames() — decode + compress in one call, all-GPU zero-copy
- Scene 2 (split): decode_frames() → RawFrame tensors → .cpu().numpy() → compress_frame(ndarray)

All APIs accept both file paths and bytes. File-path APIs internally read to bytes
and feed through the CreateDemuxer streaming pipeline.
"""

import io
import logging
import struct
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

try:
    import PyNvVideoCodec as nvc
except Exception:
    nvc = None

try:
    import av
except ImportError:
    av = None

try:
    import torch
except Exception:
    torch = None

try:
    import numpy as _np
except ImportError:
    _np = None

from frame_extract.common.config import ExtractionConfig
from frame_extract.common.sampling import compute_sample_indices
from frame_extract.common.compressor import (
    FrameResult,
    FrameCompressor,
    compress_frame,
    compute_resize_dims,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ExtractionResult:
    """Chain mode result: decode + compress combined."""

    video_path: str
    fps: float
    total_frames: int
    width: int
    height: int
    frames_sampled: int
    frames: List[FrameResult] = field(default_factory=list)
    total_payload_bytes: int = 0


@dataclass
class RawFrame:
    """Single decoded frame (Scene 2: decode-only output).

    tensor is a torch.Tensor on CUDA (from DLPack).
    Caller does .cpu().numpy() to get ndarray for cross-process passing.
    """

    index: int
    tensor: object  # torch.Tensor on CUDA
    timestamp_ms: float = 0.0


@dataclass
class DecodeResult:
    """Decode-only result: raw CUDA tensors, no compression."""

    video_path: str
    fps: float
    total_frames: int
    width: int   # source width (pre-resize)
    height: int  # source height (pre-resize)
    frames: List[RawFrame] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Private helpers — metadata
# ---------------------------------------------------------------------------

def _get_metadata_from_bytes(
    video_bytes: bytes,
) -> Tuple[float, int, int, int, float, float]:
    """Extract metadata (fps, width, height, total_frames, duration_sec, time_base) via PyAV."""
    if av is None:
        raise ImportError(
            "PyAV is required for streaming decode metadata. "
            "Install with: pip install av"
        )

    with av.open(io.BytesIO(video_bytes)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else 0.0
        width = stream.width
        height = stream.height
        total_frames = stream.frames or 0
        time_base = float(stream.time_base) if stream.time_base else 0.0
        duration_sec = (
            float(stream.duration * stream.time_base)
            if stream.duration and stream.time_base else 0.0
        )
        if total_frames == 0 and duration_sec > 0 and fps > 0:
            total_frames = int(duration_sec * fps)

    return fps, width, height, total_frames, duration_sec, time_base


# ---------------------------------------------------------------------------
# Private helpers — decode pipeline
# ---------------------------------------------------------------------------

def _mp4_faststart(data: bytes) -> bytes:
    """Move moov atom before mdat in-memory (qt-faststart algorithm).

    CreateDemuxer callback-based AVIO context has no seek support, so
    moov-at-end containers cannot be demuxed. This function rearranges
    atoms to ftyp + moov + mdat order and adjusts stco/co64 offsets.
    Lossless byte rearrangement — encoded data is unchanged.
    Returns input unchanged if already faststart.
    """
    if len(data) < 16:
        return data

    atoms = []
    pos = 0
    while pos < len(data) - 8:
        size = struct.unpack(">I", data[pos:pos + 4])[0]
        atype = data[pos + 4:pos + 8]
        if size < 8 or pos + size > len(data):
            break
        atoms.append((atype, pos, size))
        pos += size

    # Find first occurrence of moov and mdat (dict would overwrite on multi-mdat)
    moov_off = moov_size = mdat_off = mdat_size = None
    for atype, apos, asize in atoms:
        if atype == b"moov" and moov_off is None:
            moov_off, moov_size = apos, asize
        elif atype == b"mdat" and mdat_off is None:
            mdat_off, mdat_size = apos, asize
    if moov_off is None or mdat_off is None:
        return data
    if moov_off < mdat_off:
        return data  # already faststart

    moov_bytes = _adjust_stco(bytearray(data[moov_off:moov_off + moov_size]), moov_size)
    return data[:mdat_off] + moov_bytes + data[mdat_off:mdat_off + mdat_size]


def _adjust_stco(moov: bytearray, delta: int) -> bytes:
    """Adjust stco/co64 chunk offsets inside moov by delta bytes."""
    pos = 0
    while pos < len(moov) - 8:
        size = struct.unpack(">I", moov[pos:pos + 4])[0]
        atype = moov[pos + 4:pos + 8]
        if size < 8:
            break
        if atype in (b"moov", b"trak", b"mdia", b"minf", b"stbl", b"udta", b"edts"):
            _adjust_stco(memoryview(moov)[pos + 8:pos + size], delta)  # type: ignore[arg-type]
            pos += size
            continue
        if atype == b"stco":
            for i in range(struct.unpack(">I", moov[pos + 12:pos + 16])[0]):
                o = pos + 16 + i * 4
                struct.pack_into(">I", moov, o, struct.unpack(">I", moov[o:o + 4])[0] + delta)
        elif atype == b"co64":
            for i in range(struct.unpack(">I", moov[pos + 12:pos + 16])[0]):
                o = pos + 16 + i * 8
                struct.pack_into(">Q", moov, o, struct.unpack(">Q", moov[o:o + 8])[0] + delta)
        pos += size
    return bytes(moov)


class _VideoStreamFeeder:
    """Feed in-memory video bytes to CreateDemuxer via callback."""

    def __init__(self, video_bytes: bytes) -> None:
        self._buffer = bytearray(video_bytes)
        self._pos = 0

    def feed_chunk(self, demuxer_buffer) -> int:
        remaining = len(self._buffer) - self._pos
        chunk_size = min(remaining, len(demuxer_buffer))
        if chunk_size == 0:
            return 0
        demuxer_buffer[:chunk_size] = self._buffer[self._pos:self._pos + chunk_size]
        self._pos += chunk_size
        return chunk_size


def _decode_pipeline_streaming(
    video_bytes: bytes,
    config: ExtractionConfig,
    video_path: str = "<bytes>",
) -> DecodeResult:
    """CreateDemuxer callback decode pipeline: zero file IO, sequential decode."""
    fps, src_w, src_h, total_frames, duration_sec, time_base = _get_metadata_from_bytes(video_bytes)

    if fps <= 0:
        raise ValueError(f"Video reports fps={fps}, cannot sample from bytes")
    if total_frames <= 0:
        return DecodeResult(
            video_path=video_path, fps=fps,
            total_frames=0, width=src_w, height=src_h,
        )

    indices_set = set(
        compute_sample_indices(
            total_frames, fps, config, video_bytes=video_bytes,
            duration_sec=duration_sec,
        )
    )

    video_bytes = _mp4_faststart(video_bytes)
    feeder = _VideoStreamFeeder(video_bytes)
    demuxer = nvc.CreateDemuxer(feeder.feed_chunk)
    decoder = nvc.CreateDecoder(
        gpuid=config.gpu_id,
        codec=demuxer.GetNvCodecId(),
        cudacontext=0, cudastream=0,
        usedevicememory=True,
        outputColorType=nvc.OutputColorType.RGB,
    )

    raw_frames: List[RawFrame] = []
    frame_idx = 0
    base_pts = None

    for packet in demuxer:
        for frame in decoder.Decode(packet):
            if frame_idx in indices_set:
                pts = frame.getPTS() if hasattr(frame, "getPTS") else 0
                if base_pts is None:
                    base_pts = pts
                timestamp_ms = (pts - base_pts) * time_base * 1000 if time_base > 0 else 0.0
                # Clone: CreateDecoder reuses internal buffers, so the
                # DLPack tensor becomes invalid after the next Decode call.
                t = torch.from_dlpack(frame).clone()
                raw_frames.append(RawFrame(index=frame_idx, tensor=t, timestamp_ms=timestamp_ms))
            frame_idx += 1

    if not raw_frames and total_frames > 0:
        raise RuntimeError(
            f"Streaming decode produced 0 frames from {total_frames} expected. "
            "The container may be incompatible with CreateDemuxer callback."
        )

    return DecodeResult(
        video_path=video_path, fps=fps,
        total_frames=total_frames, width=src_w, height=src_h,
        frames=raw_frames,
    )


# ---------------------------------------------------------------------------
# Private helpers — CPU decode pipeline (PyAV + numpy)
# ---------------------------------------------------------------------------

def _decode_pipeline_cpu(
    video_bytes: bytes,
    config: ExtractionConfig,
    video_path: str = "<bytes>",
) -> DecodeResult:
    """Pure-CPU decode via PyAV. Output frames as numpy ndarray (H,W,3) uint8 RGB.

    No CUDA / PyNvVideoCodec / torch dependency at runtime on this path.
    """
    if av is None:
        raise ImportError("PyAV is required for backend='cpu'. Install with: pip install av")
    if _np is None:
        raise ImportError("numpy is required for backend='cpu'.")

    fps, src_w, src_h, total_frames, duration_sec, time_base = _get_metadata_from_bytes(video_bytes)

    if fps <= 0:
        raise ValueError(f"Video reports fps={fps}, cannot sample from bytes")
    if total_frames <= 0:
        return DecodeResult(
            video_path=video_path, fps=fps,
            total_frames=0, width=src_w, height=src_h,
        )

    indices_set = set(
        compute_sample_indices(
            total_frames, fps, config, video_bytes=video_bytes,
            duration_sec=duration_sec,
        )
    )
    # Hoist max() out of the decode loop: indices_set is immutable here, and
    # `max()` on a set is O(n). Recomputing it per frame turned the loop into
    # O(frames × len(indices_set)).
    max_index = max(indices_set) if indices_set else -1

    raw_frames: List[RawFrame] = []
    base_pts = None
    with av.open(io.BytesIO(video_bytes)) as container:
        stream = container.streams.video[0]
        try:
            stream.thread_type = "AUTO"
        except Exception:
            pass

        frame_idx = 0
        for frame in container.decode(stream):
            if frame_idx in indices_set:
                arr = frame.to_ndarray(format="rgb24")
                pts = frame.pts if frame.pts is not None else 0
                if base_pts is None:
                    base_pts = pts
                ts_ms = float(pts - base_pts) * time_base * 1000.0 if time_base > 0 else 0.0
                raw_frames.append(RawFrame(index=frame_idx, tensor=arr, timestamp_ms=ts_ms))
            frame_idx += 1
            if frame_idx > max_index:
                break

    if not raw_frames and total_frames > 0:
        raise RuntimeError(
            f"CPU decode produced 0 frames from {total_frames} expected "
            "(container metadata may overstate frame count for VBR sources)"
        )

    return DecodeResult(
        video_path=video_path, fps=fps,
        total_frames=total_frames, width=src_w, height=src_h,
        frames=raw_frames,
    )


def _decode_pipeline(
    video_bytes: bytes,
    config: ExtractionConfig,
    video_path: str = "<bytes>",
) -> DecodeResult:
    """Backend-dispatching decode. GPU → _decode_pipeline_streaming; CPU → _decode_pipeline_cpu."""
    if config.backend == "cpu":
        return _decode_pipeline_cpu(video_bytes, config, video_path)
    return _decode_pipeline_streaming(video_bytes, config, video_path)


# ---------------------------------------------------------------------------
# Private helper — chain (decode + compress)
# ---------------------------------------------------------------------------

def _chain_pipeline(decode_result: DecodeResult, config: ExtractionConfig, encoder=None) -> ExtractionResult:
    """Compress decoded frames and assemble ExtractionResult (Scene 1 chain)."""
    out_h, out_w = compute_resize_dims(
        decode_result.height, decode_result.width,
        config.target_height, config.target_width,
        config.keep_aspect_ratio,
    )

    if not decode_result.frames:
        return ExtractionResult(
            video_path=decode_result.video_path,
            fps=decode_result.fps,
            total_frames=decode_result.total_frames,
            width=out_w,
            height=out_h,
            frames_sampled=0,
        )

    frame_results: List[FrameResult] = []
    for raw in decode_result.frames:
        fr = compress_frame(
            raw.tensor, config, raw.index, raw.timestamp_ms,
            encoder=encoder, out_h=out_h, out_w=out_w,
        )
        frame_results.append(fr)

    return ExtractionResult(
        video_path=decode_result.video_path,
        fps=decode_result.fps,
        total_frames=decode_result.total_frames,
        width=out_w,
        height=out_h,
        frames_sampled=len(frame_results),
        frames=frame_results,
        total_payload_bytes=sum(fr.jpeg_size for fr in frame_results),
    )


# ---------------------------------------------------------------------------
# Public API: decode-only (Scene 2)
# ---------------------------------------------------------------------------

def decode_frames(
    video_path: str,
    config: Optional[ExtractionConfig] = None,
) -> DecodeResult:
    """Decode-only from file path: returns CUDA tensors, no compression.

    Scene 2 usage: decode → raw.tensor.cpu().numpy() → cross-process → compress_frame(ndarray)
    """
    if config is None:
        config = ExtractionConfig()

    with open(video_path, "rb") as f:
        video_bytes = f.read()

    return _decode_pipeline(video_bytes, config, video_path=video_path)


def decode_frames_from_bytes(
    video_bytes: bytes,
    config: Optional[ExtractionConfig] = None,
) -> DecodeResult:
    """Decode-only from bytes: returns CUDA tensors (gpu) or numpy ndarray (cpu)."""
    if not video_bytes:
        raise ValueError("video_bytes is empty")
    if config is None:
        config = ExtractionConfig()

    return _decode_pipeline(video_bytes, config)


# ---------------------------------------------------------------------------
# Public API: chain mode (Scene 1)
# ---------------------------------------------------------------------------

def extract_frames(
    video_path: str,
    config: Optional[ExtractionConfig] = None,
) -> ExtractionResult:
    """Chain mode from file path: decode + compress in one call."""
    if config is None:
        config = ExtractionConfig()

    with open(video_path, "rb") as f:
        video_bytes = f.read()

    decode_result = _decode_pipeline(video_bytes, config, video_path=video_path)
    return _chain_pipeline(decode_result, config)


def extract_frames_from_bytes(
    video_bytes: bytes,
    config: Optional[ExtractionConfig] = None,
) -> ExtractionResult:
    """Chain mode from bytes: decode + compress."""
    if not video_bytes:
        raise ValueError("video_bytes is empty")
    if config is None:
        config = ExtractionConfig()

    decode_result = _decode_pipeline(video_bytes, config)
    return _chain_pipeline(decode_result, config)


# ---------------------------------------------------------------------------
# Public API: pooled mode (Flink workers)
# ---------------------------------------------------------------------------

class FrameExtractor:
    """Pooled compressor for processing multiple videos.

    Reuses the nvImageCodec encoder across calls. CreateDemuxer is stateless
    (one-shot per video), so only the encoder is pooled.
    NOT thread-safe. Each Flink task slot should have its own instance.
    """

    def __init__(self, config: Optional[ExtractionConfig] = None) -> None:
        self._config = config or ExtractionConfig()
        self._compressor = FrameCompressor(self._config)

    def process(self, video_path: str) -> ExtractionResult:
        """Chain mode from file path with pooled encoder."""
        with open(video_path, "rb") as f:
            video_bytes = f.read()
        return self.process_bytes(video_bytes)

    def process_bytes(self, video_bytes: bytes) -> ExtractionResult:
        """Chain mode from bytes with pooled encoder.

        Backend dispatched via _decode_pipeline so backend='cpu' takes the PyAV
        path without ever touching PyNvVideoCodec / cvcuda / nvimgcodec.
        """
        if not video_bytes:
            raise ValueError("video_bytes is empty")
        decode_result = _decode_pipeline(video_bytes, self._config)
        return _chain_pipeline(decode_result, self._config, encoder=self._compressor.encoder)

    def decode(self, video_path: str) -> DecodeResult:
        """Decode-only from file path."""
        with open(video_path, "rb") as f:
            video_bytes = f.read()
        return self.decode_bytes(video_bytes)

    def decode_bytes(self, video_bytes: bytes) -> DecodeResult:
        """Decode-only from bytes. Backend dispatched via _decode_pipeline."""
        if not video_bytes:
            raise ValueError("video_bytes is empty")
        return _decode_pipeline(video_bytes, self._config)

    def close(self) -> None:
        self._compressor.close()

    def __enter__(self) -> "FrameExtractor":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
