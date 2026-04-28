"""Opt B: cache ``nvimgcodec.EncodeParams`` instances per ``quality`` level.

Baseline ``compressor._encode_frame_jpeg`` constructs a fresh
``nvimgcodec.EncodeParams(quality_type=..., quality_value=...)`` on every
quality retry. With this patch, identical ``(quality_type, quality_value)``
pairs return a shared singleton instance via an LRU cache.

Per-clip savings on the reference workload are small (a handful of object
ctors per 18 frames, ~1-2 ms / clip) but cumulative across long-lived
extractors and trivially safe.

Caveat
------
Patching the module attribute means ``isinstance(x, nvimgcodec.EncodeParams)``
becomes ``isinstance(x, _patched_EncodeParams)``. Since the wrapper is a
function rather than a class, such isinstance checks always return False
under the patch. Audited: the production codebase does not perform these
checks. **External users that do should disable this flag.**
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict

try:
    from nvidia import nvimgcodec
except ImportError:
    nvimgcodec = None  # type: ignore[assignment]

from ._flags import FLAGS


_state: Dict[str, Any] = {
    "applied": False,
    "orig": None,
    "cache": None,
}


def _patched_EncodeParams(*args, **kwargs):
    # Bypass cache when the flag is off, when there are positional args, or
    # when required kwargs are missing — preserves original behaviour for
    # exotic call sites.
    if (
        not FLAGS["cached_encode_params"]
        or args
        or "quality_type" not in kwargs
        or "quality_value" not in kwargs
    ):
        return _state["orig"](*args, **kwargs)
    qt = kwargs["quality_type"]
    qv = kwargs["quality_value"]
    extra = {k: v for k, v in kwargs.items()
             if k not in ("quality_type", "quality_value")}
    if extra:
        # Don't cache calls that pass additional kwargs (avoids accidentally
        # sharing an instance configured differently).
        return _state["orig"](*args, **kwargs)
    return _state["cache"](qt, qv)


def is_applied() -> bool:
    return bool(_state["applied"])


def cache_info():
    """Expose the underlying ``functools.lru_cache`` stats for debugging."""
    if _state["cache"] is None:
        return None
    return _state["cache"].cache_info()


def apply() -> None:
    """Install the wrapper (idempotent)."""
    if _state["applied"] or nvimgcodec is None:
        return
    orig = nvimgcodec.EncodeParams
    _state["orig"] = orig

    @lru_cache(maxsize=128)
    def _cached(qt, qv):
        return orig(quality_type=qt, quality_value=qv)

    _state["cache"] = _cached
    _patched_EncodeParams._nv_patches_orig = orig  # type: ignore[attr-defined]
    nvimgcodec.EncodeParams = _patched_EncodeParams
    _state["applied"] = True


def revert() -> None:
    """Restore the original ``nvimgcodec.EncodeParams`` (idempotent)."""
    if not _state["applied"] or nvimgcodec is None:
        return
    nvimgcodec.EncodeParams = _state["orig"]
    _state["applied"] = False
    _state["orig"] = None
    _state["cache"] = None
