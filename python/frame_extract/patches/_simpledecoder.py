"""Opt C: SimpleDecoder + ``reconfigure_decoder`` cross-clip reuse.

Replaces :meth:`FrameExtractor.process_bytes` and :meth:`FrameExtractor.close`
on the production extractor so that:

1. Each clip's H.264 SPS VUI is pre-scanned (~1 ms pure Python). If the
   ``num_units_in_tick`` / ``time_scale`` pair would crash NVDEC's
   ``SimpleDecoder`` ctor, the clip falls back to the original streaming
   decoder path. See :mod:`frame_extract.common.sps_vui` for the bug
   details.
2. The first safe clip lazily constructs one ``SimpleDecoder`` and reuses
   the underlying NVDEC session for every subsequent clip via
   ``reconfigure_decoder(new_path)``. This is the headline optimization
   (median 1.5× speedup vs the streaming demuxer on healthy clips).
3. Bytes inputs are written to a per-worker tempfile and then fed to
   ``SimpleDecoder`` (which only accepts file paths). The same tempfile is
   overwritten across clips to avoid inode churn.

Sub-flags
---------
* ``safe_mode``: when ``True``, every clip skips ``SimpleDecoder`` and goes
  through the original ``process_bytes``. Use as a runtime circuit-breaker
  (toggle with ``patches.set_flag('safe_mode', True)`` without restarting
  the worker).

Routing observability
---------------------
Each patched ``FrameExtractor`` instance exposes ``self._patches_state``
with a ``"routing"`` dict (``sd``, ``fallback``, ``total``, ``last``).
Process-wide counters live in :data:`_GLOBAL_STATS` and are surfaced via
:func:`get_routing_stats` / :func:`reset_routing_stats`.

State injection is done lazily inside the patched method
(:func:`_ensure_state`) instead of patching ``__init__`` so that user
subclasses that omit ``super().__init__`` still work.
"""

from __future__ import annotations

import io
import logging
import os
import tempfile
from typing import Any, Dict, Optional, Tuple

try:
    import PyNvVideoCodec as nvc
except ImportError:
    nvc = None  # type: ignore[assignment]

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

try:
    import av
except ImportError:
    av = None  # type: ignore[assignment]

from frame_extract.common import extractor as _ext
from frame_extract.common.sampling import compute_sample_indices
from frame_extract.common.sps_vui import is_sps_vui_safe_for_simpledecoder

from ._flags import FLAGS

logger = logging.getLogger(__name__)


_state: Dict[str, Any] = {
    "applied": False,
    "orig_process_bytes": None,
    "orig_close": None,
}


_GLOBAL_STATS: Dict[str, int] = {
    "sd": 0,
    "fallback": 0,
    "keyframe_fallback": 0,  # subset of fallback: keyframe_acceleration off
    "total": 0,
}


# One-shot warning when keyframe_acceleration is engaged for the first time
# in this process. Avoids spamming the log on every clip.
_KEYFRAME_ACCEL_WARNING_EMITTED = False


def get_routing_stats() -> Dict[str, int]:
    """Return a copy of the process-wide routing counters."""
    return dict(_GLOBAL_STATS)


def reset_routing_stats() -> None:
    """Zero the routing counters (does NOT touch per-instance state)."""
    _GLOBAL_STATS["sd"] = 0
    _GLOBAL_STATS["fallback"] = 0
    _GLOBAL_STATS["keyframe_fallback"] = 0
    _GLOBAL_STATS["total"] = 0
    # Re-arm the one-shot warning so a subsequent run can log it again.
    global _KEYFRAME_ACCEL_WARNING_EMITTED
    _KEYFRAME_ACCEL_WARNING_EMITTED = False


def _maybe_warn_keyframe_acceleration() -> None:
    """Emit a one-shot WARNING when keyframe_acceleration is first engaged.

    The keyframe sampling strategy returns one frame per upstream IDR;
    long-GOP content (250+ frames between IDRs in our test set) yields
    extremely sparse coverage that may not be enough for video-to-text
    or multimodal LLM downstream tasks. See :mod:`._flags` docstring.
    """
    global _KEYFRAME_ACCEL_WARNING_EMITTED
    if _KEYFRAME_ACCEL_WARNING_EMITTED:
        return
    _KEYFRAME_ACCEL_WARNING_EMITTED = True
    logger.warning(
        "patches: keyframe_acceleration=True is engaged for "
        "strategy='keyframe'. Frame count per clip is now dictated by the "
        "upstream encoder's GOP structure — clips with very long GOPs "
        "(>= 250 frames between IDRs in the bundled test samples) yield "
        "<= 1 keyframe per ~8 seconds, which is typically too sparse for "
        "downstream video-to-text or multimodal LLM tasks. Verify your "
        "upstream GOP assumption matches what your downstream needs."
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ensure_state(self) -> None:
    """Lazy-init the per-extractor patch state.

    Avoids patching ``__init__`` (which would break subclasses that omit
    ``super().__init__()``).
    """
    if not hasattr(self, "_patches_state"):
        self._patches_state = {
            "sd": None,
            "tempfile_path": None,
            "routing": {
                "sd": 0,
                "fallback": 0,
                "keyframe_fallback": 0,
                "total": 0,
                "last": "",
            },
        }


def _probe_with_extradata(
    video_bytes: bytes,
) -> Tuple[float, int, int, int, float, float, Optional[bytes], Optional[str]]:
    """Same metadata six-tuple as the baseline helper, plus avcC + codec name.

    When the ``fast_mp4_probe`` flag is on, the pure-Python MP4 atom
    parser in :mod:`._fast_mp4_probe` is tried first (~15 µs vs ~13 ms
    for PyAV). Falls back to a single PyAV open on any parse error.
    """
    if FLAGS["fast_mp4_probe"]:
        try:
            from . import _fast_mp4_probe
            return _fast_mp4_probe.fast_probe_with_extradata(video_bytes)
        except Exception as exc:
            logger.debug(
                "fast_mp4_probe fast parse failed (%s); falling back to PyAV",
                type(exc).__name__,
            )
    if av is None:
        raise ImportError("PyAV is required for SPS-gated SimpleDecoder routing")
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
        cc = stream.codec_context
        extradata = bytes(cc.extradata) if cc.extradata else None
        codec_name = cc.name if cc.name else None
    return (
        fps, width, height, total_frames, duration_sec, time_base,
        extradata, codec_name,
    )


def _decode_via_simpledecoder(
    self,
    video_bytes: bytes,
    fps: float,
    width: int,
    height: int,
    total_frames: int,
    duration_sec: float,
) -> _ext.DecodeResult:
    """Materialize the clip into the per-worker tempfile, ctor-or-reconfigure
    the cached ``SimpleDecoder``, and decode the sampled frame indices."""
    # Per-worker tempfile (single inode, overwritten each clip).
    if self._patches_state["tempfile_path"] is None:
        fd, path = tempfile.mkstemp(prefix="patches_extractor_", suffix=".mp4")
        os.close(fd)
        self._patches_state["tempfile_path"] = path
    with open(self._patches_state["tempfile_path"], "wb") as f:
        f.write(video_bytes)

    if self._patches_state["sd"] is None:
        self._patches_state["sd"] = nvc.SimpleDecoder(
            enc_file_path=self._patches_state["tempfile_path"],
            gpu_id=self._config.gpu_id,
            use_device_memory=True,
            output_color_type=nvc.OutputColorType.RGB,
        )
    else:
        self._patches_state["sd"].reconfigure_decoder(
            self._patches_state["tempfile_path"]
        )

    if total_frames <= 0:
        return _ext.DecodeResult(
            video_path="<bytes>", fps=fps,
            total_frames=0, width=width, height=height,
        )

    # Pass ``video_bytes`` so that ``strategy='keyframe'`` works — that
    # strategy needs to PyAV-demux the input to locate IDR positions.
    indices = compute_sample_indices(
        total_frames, fps, self._config,
        video_bytes=video_bytes,
        duration_sec=duration_sec,
    )
    if not indices:
        return _ext.DecodeResult(
            video_path="<bytes>", fps=fps,
            total_frames=total_frames,
            width=width, height=height,
        )

    sd = self._patches_state["sd"]
    # Prefer the SDK's batch-by-index API where available (single C call
    # instead of N round trips through the Python __getitem__). For
    # ``strategy='keyframe'`` every index is an IDR so the SDK can decode
    # each one independently — no GOP back-traversal — yielding the
    # headline speedup over the streaming demuxer (which always decodes
    # the full timeline).
    sd_frames = _get_frames_by_index_patches(sd, indices)
    raw_frames = []
    for idx, frame in zip(indices, sd_frames):
        t = torch.from_dlpack(frame).clone()
        timestamp_ms = (idx / fps * 1000.0) if fps > 0 else 0.0
        raw_frames.append(_ext.RawFrame(
            index=idx, tensor=t, timestamp_ms=timestamp_ms,
        ))
    return _ext.DecodeResult(
        video_path="<bytes>", fps=fps,
        total_frames=total_frames,
        width=width, height=height, frames=raw_frames,
    )


def _get_frames_by_index_patches(sd, indices):
    """Decode an explicit list of frame indices via the SDK's batched API.

    Tries the SDK's batched API first (outer wrapper, then inner C++
    object), falls back to a per-index loop. Self-contained so the patches
    package has no extra runtime dependency beyond ``PyNvVideoCodec``.
    """
    if hasattr(sd, "get_batch_frames_by_index"):
        try:
            return list(sd.get_batch_frames_by_index(indices))
        except Exception:
            pass
    inner = getattr(sd, "simple_decoder", None)
    if inner is not None and hasattr(inner, "get_batch_frames_by_index"):
        try:
            return list(inner.get_batch_frames_by_index(indices))
        except Exception:
            pass
    return [sd[i] for i in indices]


# ---------------------------------------------------------------------------
# Patched methods
# ---------------------------------------------------------------------------

def _patched_process_bytes(self, video_bytes):
    _ensure_state(self)
    routing = self._patches_state["routing"]

    # Patch is effectively off → fully transparent passthrough, no counters.
    if not FLAGS["simpledecoder_reuse"]:
        return _state["orig_process_bytes"](self, video_bytes)
    if not video_bytes:
        raise ValueError("video_bytes is empty")

    # safe_mode is the runtime circuit-breaker. We still count these as
    # fallbacks so operators can monitor how often the breaker fires.
    if FLAGS["safe_mode"]:
        routing["fallback"] += 1
        routing["total"] += 1
        routing["last"] = "streaming"
        _GLOBAL_STATS["fallback"] += 1
        _GLOBAL_STATS["total"] += 1
        return _state["orig_process_bytes"](self, video_bytes)

    # ``strategy='keyframe'`` is gated by ``keyframe_acceleration``: by
    # default the patch refuses the SimpleDecoder fast path and falls back
    # to the streaming decoder so the user gets the same frame coverage as
    # the vanilla baseline. The fast path is correct (byte-identical to the
    # baseline) but the resulting frame count depends on upstream GOP —
    # see ``_flags.py`` docstring for the trade-off.
    strategy = getattr(self._config, "strategy", None)
    if strategy == "keyframe" and not FLAGS["keyframe_acceleration"]:
        routing["fallback"] += 1
        routing["keyframe_fallback"] += 1
        routing["total"] += 1
        routing["last"] = "streaming_keyframe"
        _GLOBAL_STATS["fallback"] += 1
        _GLOBAL_STATS["keyframe_fallback"] += 1
        _GLOBAL_STATS["total"] += 1
        return _state["orig_process_bytes"](self, video_bytes)

    if strategy == "keyframe":
        # Acceleration explicitly opted in — emit the one-shot warning so
        # the operator sees they are accepting potentially sparse output.
        _maybe_warn_keyframe_acceleration()

    if nvc is None or torch is None:
        return _state["orig_process_bytes"](self, video_bytes)

    fps, w, h, total, dur, tb, extradata, codec = _probe_with_extradata(video_bytes)

    if not is_sps_vui_safe_for_simpledecoder(extradata, codec):
        routing["fallback"] += 1
        routing["total"] += 1
        routing["last"] = "streaming"
        _GLOBAL_STATS["fallback"] += 1
        _GLOBAL_STATS["total"] += 1
        logger.debug("SimpleDecoder routing: SPS unsafe → streaming fallback")
        return _state["orig_process_bytes"](self, video_bytes)

    try:
        decode_result = _decode_via_simpledecoder(
            self, video_bytes, fps, w, h, total, dur,
        )
    except Exception as exc:
        # SIGFPE can't be caught from Python, but any Python-level exception
        # (e.g. unexpected SDK errors) lands here. Fall back to streaming so
        # the clip still gets processed.
        logger.warning(
            "SimpleDecoder path raised %s; falling back to streaming for "
            "this clip", type(exc).__name__,
        )
        # Drop the (possibly corrupt) cached decoder so the next safe clip
        # gets a fresh ctor.
        self._patches_state["sd"] = None
        routing["fallback"] += 1
        routing["total"] += 1
        routing["last"] = "streaming"
        _GLOBAL_STATS["fallback"] += 1
        _GLOBAL_STATS["total"] += 1
        return _state["orig_process_bytes"](self, video_bytes)

    routing["sd"] += 1
    routing["total"] += 1
    routing["last"] = "simpledecoder"
    _GLOBAL_STATS["sd"] += 1
    _GLOBAL_STATS["total"] += 1
    return _ext._chain_pipeline(
        decode_result, self._config, encoder=self._compressor.encoder,
    )


def _patched_close(self):
    if hasattr(self, "_patches_state"):
        self._patches_state["sd"] = None
        path = self._patches_state["tempfile_path"]
        if path and os.path.exists(path):
            try:
                os.unlink(path)
            except OSError:
                pass
        self._patches_state["tempfile_path"] = None
    _state["orig_close"](self)


# ---------------------------------------------------------------------------
# apply / revert
# ---------------------------------------------------------------------------

def is_applied() -> bool:
    return bool(_state["applied"])


def apply() -> None:
    """Install the wrapper (idempotent)."""
    if _state["applied"]:
        return
    _state["orig_process_bytes"] = _ext.FrameExtractor.process_bytes
    _state["orig_close"] = _ext.FrameExtractor.close
    _patched_process_bytes._nv_patches_orig = _state["orig_process_bytes"]  # type: ignore[attr-defined]
    _patched_close._nv_patches_orig = _state["orig_close"]  # type: ignore[attr-defined]
    _ext.FrameExtractor.process_bytes = _patched_process_bytes
    _ext.FrameExtractor.close = _patched_close
    _state["applied"] = True


def revert() -> None:
    """Restore the originals (idempotent)."""
    if not _state["applied"]:
        return
    _ext.FrameExtractor.process_bytes = _state["orig_process_bytes"]
    _ext.FrameExtractor.close = _state["orig_close"]
    _state["applied"] = False
    _state["orig_process_bytes"] = None
    _state["orig_close"] = None
