"""Opt A: inject ``DisplayDecodeLatencyType.LOW`` into ``nvc.CreateDecoder``.

LOW latency skips the 4-frame display reorder buffer in NVDEC. Independent
probe (1080p H.264, 5 iter):

    NATIVE: avg 414.9 ms, max 428.7 ms
    LOW:    avg 411.1 ms, max 411.6 ms   (tighter tail)
    ZERO:   avg 444.8 ms, max 450.6 ms

LOW does NOT change the emitted PTS sequence (verified: identical 269/269
PTS sequence vs NATIVE on the reference clip), so frame-index sampling
stays correct. Independently verified by ``test_parity.py``: byte-identical
JPEG output.

The patch is a thin wrapper around ``nvc.CreateDecoder`` that injects the
``latency=LOW`` kwarg when (a) the ``low_latency`` flag is on AND (b) the
caller did not pass ``latency`` explicitly. Toggle via
``patches.set_flag("low_latency", ...)`` at runtime.
"""

from __future__ import annotations

from typing import Any, Dict

try:
    import PyNvVideoCodec as nvc
except ImportError:
    nvc = None  # type: ignore[assignment]

from ._flags import FLAGS


# Module-private state. Each patch records its own original so revert() is
# precise even if multiple patches share the same target module.
_state: Dict[str, Any] = {"applied": False, "orig": None}


def _patched_CreateDecoder(*args, **kwargs):
    if (
        FLAGS["low_latency"]
        and "latency" not in kwargs
        and nvc is not None
        and hasattr(nvc, "DisplayDecodeLatencyType")
    ):
        kwargs["latency"] = nvc.DisplayDecodeLatencyType.LOW
    return _state["orig"](*args, **kwargs)


def is_applied() -> bool:
    return bool(_state["applied"])


def apply() -> None:
    """Install the wrapper (idempotent)."""
    if _state["applied"] or nvc is None:
        return
    _state["orig"] = nvc.CreateDecoder
    # Tag the wrapper so introspection / external code can detect that
    # CreateDecoder is patched.
    _patched_CreateDecoder._nv_patches_orig = _state["orig"]  # type: ignore[attr-defined]
    nvc.CreateDecoder = _patched_CreateDecoder
    _state["applied"] = True


def revert() -> None:
    """Restore the original ``nvc.CreateDecoder`` (idempotent)."""
    if not _state["applied"] or nvc is None:
        return
    nvc.CreateDecoder = _state["orig"]
    _state["applied"] = False
    _state["orig"] = None
