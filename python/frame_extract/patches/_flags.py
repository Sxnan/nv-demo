"""Process-wide patch flags backing the :mod:`frame_extract.patches` API.

Each flag gates one optimization. Defaults are loaded from environment
variables at import time so the patches package can be activated without
code changes (handy for Flink workers that read env from job submission).

Environment variable mapping
----------------------------
* ``NV_PATCH_LOW_LATENCY``         → ``low_latency``             (opt A)
* ``NV_PATCH_CACHED_PARAMS``       → ``cached_encode_params``    (opt B)
* ``NV_PATCH_SD_REUSE``            → ``simpledecoder_reuse``     (opt C)
* ``NV_PATCH_SAFE_MODE``           → ``safe_mode``               (runtime
                                                                  circuit-breaker
                                                                  for opt C)
* ``NV_PATCH_KEYFRAME_ACCEL``      → ``keyframe_acceleration``   (sub-flag of
                                                                  opt C, see
                                                                  warning
                                                                  below)
* ``NV_PATCH_FAST_MP4``            → ``fast_mp4_probe``          (opt D —
                                                                  skip 13 ms
                                                                  PyAV probe)

All values are evaluated as ``"1" → True`` / anything else → ``False``.

The flags are runtime-mutable via :func:`set_flag`. Patches always intercept
calls (cheap pass-through when the flag is off), so toggling a flag at any
time changes behavior on the very next call.

⚠️  ``keyframe_acceleration``: opt-in fast path
-----------------------------------------------
``strategy='keyframe'`` is a *sampling* choice (only IDR positions). Combined
with the ``simpledecoder_reuse`` patch, ``SimpleDecoder.get_batch_frames_by_index``
can decode just the requested IDRs and skip everything else, yielding a
9-20× wall-clock speedup vs the streaming demuxer. This is correct
(byte-identical to the vanilla baseline) **but the resulting frame count
is dictated by the upstream encoder's GOP structure**:

* GOP=30 (typical broadcast):  ~1 keyframe / second → usable for many
                                 downstream tasks
* GOP=60-90 (HLS / WebRTC):    ~0.3-0.5 keyframe / second → marginal
* GOP=250+ (some VoD / Pexels samples in our test set):
                                 ≤ 1 keyframe per ~8 s → **probably too
                                 sparse for video-to-text / multimodal LLM
                                 captioning**

Because of this trade-off the patches refuse the fast path by default —
``strategy='keyframe'`` clips fall back to the vanilla streaming decoder
(slower, but the same frames you would have got without patches). To opt in
to the speedup, set ``keyframe_acceleration=True`` (or env
``NV_PATCH_KEYFRAME_ACCEL=1``) **and ensure your upstream GOP is small
enough to give the frame coverage your downstream tasks need.**
"""

from __future__ import annotations

import os
from typing import Dict


def _envbool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip() == "1"


FLAGS: Dict[str, bool] = {
    "low_latency": _envbool("NV_PATCH_LOW_LATENCY"),
    "cached_encode_params": _envbool("NV_PATCH_CACHED_PARAMS"),
    "simpledecoder_reuse": _envbool("NV_PATCH_SD_REUSE"),
    "safe_mode": _envbool("NV_PATCH_SAFE_MODE"),
    # opt-in fast path for ``strategy='keyframe'`` — see module docstring
    # for the GOP-coverage trade-off. Default OFF on purpose.
    "keyframe_acceleration": _envbool("NV_PATCH_KEYFRAME_ACCEL"),
    # Pure-Python MP4 atom parser to skip the ~13 ms PyAV ``av.open()``
    # cost on every clip. Verified byte-identical to PyAV across H.264 +
    # HEVC samples; falls back to PyAV on any parse error. See
    # :mod:`._fast_mp4_probe`.
    "fast_mp4_probe": _envbool("NV_PATCH_FAST_MP4"),
}


_KNOWN_FLAGS = frozenset(FLAGS.keys())


def set_flag(name: str, value: bool) -> None:
    """Toggle a single flag at runtime."""
    if name not in _KNOWN_FLAGS:
        raise KeyError(
            f"Unknown patch flag: {name!r}. Known flags: {sorted(_KNOWN_FLAGS)}"
        )
    FLAGS[name] = bool(value)


def get_flags() -> Dict[str, bool]:
    """Return a copy of the current flag values."""
    return dict(FLAGS)


def reset_flags() -> None:
    """Reset every flag to ``False`` (does NOT touch monkey-patch state)."""
    for k in FLAGS:
        FLAGS[k] = False
