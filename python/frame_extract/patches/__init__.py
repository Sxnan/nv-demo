"""Switchable, reversible monkey-patch layer for the production extractor.

This package selectively turns on a set of NVDEC / nvJPEG / MP4-parser
optimizations **without modifying the original production extractor** in
:mod:`frame_extract.common.extractor`.

Designed for ablation studies: enable any subset of patches, run the
unmodified ``FrameExtractor`` API, observe the per-flag impact on output
parity (:mod:`tests.test_patches_parity`) and per-clip latency.

Patches inventory
-----------------

============================  ========================================  =====================
flag                          target attribute                          implementation
============================  ========================================  =====================
``low_latency``               ``nvc.CreateDecoder``                     :mod:`._low_latency`
``cached_encode_params``      ``nvimgcodec.EncodeParams``               :mod:`._cached_params`
``simpledecoder_reuse``       ``FrameExtractor``                        :mod:`._simpledecoder`
``safe_mode``                 (sub-flag of #3)                          :mod:`._simpledecoder`
``keyframe_acceleration``     (sub-flag of #3)                          :mod:`._simpledecoder`
``fast_mp4_probe``            ``extractor._get_metadata_from_bytes``    :mod:`._fast_mp4_probe`
============================  ========================================  =====================

Quick start
-----------
.. code-block:: python

    import frame_extract.patches as patches
    from frame_extract.common import create_extractor
    from frame_extract.common.config import ExtractionConfig

    # Recommended production set
    patches.apply(low_latency=True, cached_encode_params=True,
                  simpledecoder_reuse=True)

    cfg = ExtractionConfig(strategy="uniform_fps", sample_fps=2.0)
    with create_extractor(cfg) as ex:
        for clip in incoming_clips:
            ex.process_bytes(clip)

    # Production circuit-breaker (no restart needed)
    patches.set_flag("safe_mode", True)

    # Routing observability
    print(patches.get_routing_stats())   # {'sd': 9847, 'fallback': 12, ...}

    # Tear it all down
    patches.revert()

Ablation
--------
Each flag can be enabled / disabled independently. Patches are always
installed by :func:`apply`; the runtime ``FLAGS`` dict gates the patched
behavior on a per-call basis. So to compare ``baseline+A`` against
``baseline+A+B``, just toggle the relevant flags between runs without
re-importing.

.. code-block:: python

    patches.apply()                           # installs patches, all flags off

    for combo in [
        {"low_latency": True},
        {"low_latency": True, "cached_encode_params": True},
        {"low_latency": True, "cached_encode_params": True,
         "simpledecoder_reuse": True},
    ]:
        for k, v in combo.items():
            patches.set_flag(k, v)
        # ... run benchmark / ablation ...
        for k in combo:
            patches.set_flag(k, False)

Caveats
-------
* ``cached_encode_params`` replaces ``nvimgcodec.EncodeParams`` with a
  function. ``isinstance(x, nvimgcodec.EncodeParams)`` therefore returns
  ``False`` under the patch. Audited: the production codebase does not
  perform this check. External code that does should disable this flag.
* ``simpledecoder_reuse`` patches ``FrameExtractor.process_bytes`` and
  ``close`` on the **base class**. Subclasses that override these methods
  bypass the patch.
* ``simpledecoder_reuse`` only benefits the pooled ``FrameExtractor``
  (cross-clip session reuse). One-shot helpers like ``extract_frames()``
  build a fresh extractor per call and are unaffected.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

from . import _cached_params, _fast_mp4_probe, _low_latency, _simpledecoder
from ._flags import FLAGS, get_flags, reset_flags, set_flag
from ._simpledecoder import get_routing_stats, reset_routing_stats


_PATCH_MODULES = (_low_latency, _cached_params, _simpledecoder, _fast_mp4_probe)


def install() -> None:
    """Install every monkey patch (idempotent). Does NOT touch flags."""
    for m in _PATCH_MODULES:
        m.apply()


def uninstall() -> None:
    """Remove every monkey patch (idempotent). Does NOT touch flags."""
    for m in _PATCH_MODULES:
        m.revert()


def apply(
    *,
    low_latency: Optional[bool] = None,
    cached_encode_params: Optional[bool] = None,
    simpledecoder_reuse: Optional[bool] = None,
    safe_mode: Optional[bool] = None,
    keyframe_acceleration: Optional[bool] = None,
    fast_mp4_probe: Optional[bool] = None,
) -> None:
    """Install patches and (optionally) set flags in one call.

    Any flag passed as ``None`` is left at its current value (so you can
    toggle a single flag without disturbing the others). Patches are
    always installed by this call — the FLAGS dict alone gates behavior.

    See :mod:`._flags` for the ``keyframe_acceleration`` trade-off
    (default OFF on purpose — opt in only if your upstream GOP is small
    enough for downstream frame coverage).
    """
    install()
    if low_latency is not None:
        set_flag("low_latency", low_latency)
    if cached_encode_params is not None:
        set_flag("cached_encode_params", cached_encode_params)
    if simpledecoder_reuse is not None:
        set_flag("simpledecoder_reuse", simpledecoder_reuse)
    if safe_mode is not None:
        set_flag("safe_mode", safe_mode)
    if keyframe_acceleration is not None:
        set_flag("keyframe_acceleration", keyframe_acceleration)
    if fast_mp4_probe is not None:
        set_flag("fast_mp4_probe", fast_mp4_probe)


def enable_all() -> None:
    """Convenience: install patches + turn every "safe-by-default" flag on.

    Engages ``low_latency``, ``cached_encode_params``,
    ``simpledecoder_reuse`` and ``fast_mp4_probe`` — all of which are
    byte-identical to vanilla output and meaningful wall-clock wins.

    Does **not** enable ``keyframe_acceleration`` — that's an explicit
    opt-in because of the GOP-coverage trade-off (see :mod:`._flags`).
    Pass ``keyframe_acceleration=True`` to :func:`apply` if you want it.
    """
    apply(
        low_latency=True,
        cached_encode_params=True,
        simpledecoder_reuse=True,
        fast_mp4_probe=True,
    )


def disable_all() -> None:
    """Set every flag to ``False`` but keep patches installed.

    Useful for ablation: install once, then iterate flag combinations.
    """
    reset_flags()


def revert() -> None:
    """Remove all monkey patches AND reset all flags to ``False``.

    Returns the process to a clean state equivalent to never having
    imported this package.
    """
    uninstall()
    reset_flags()
    reset_routing_stats()


def status() -> Dict[str, Any]:
    """Snapshot for debugging/observability."""
    return {
        "flags": get_flags(),
        "patches_applied": {
            "low_latency": _low_latency.is_applied(),
            "cached_encode_params": _cached_params.is_applied(),
            "simpledecoder_reuse": _simpledecoder.is_applied(),
            "fast_mp4_probe": _fast_mp4_probe.is_applied(),
        },
        "routing_stats": get_routing_stats(),
        "encode_params_cache": _cached_params.cache_info(),
    }


def iter_flag_names() -> Iterable[str]:
    """Convenience for tests / CLI: known flag names."""
    yield "low_latency"
    yield "cached_encode_params"
    yield "simpledecoder_reuse"
    yield "safe_mode"
    yield "keyframe_acceleration"
    yield "fast_mp4_probe"


__all__ = [
    "apply",
    "install",
    "uninstall",
    "revert",
    "enable_all",
    "disable_all",
    "set_flag",
    "get_flags",
    "reset_flags",
    "get_routing_stats",
    "reset_routing_stats",
    "status",
    "iter_flag_names",
    "FLAGS",
]
