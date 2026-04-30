"""Test-suite fixtures shared across frame_extract tests."""

from __future__ import annotations

import pathlib

import pytest


@pytest.fixture(params=["gpu", "cpu"])
def backend(request):
    """Parametrize a test across both backends. GPU requires NVIDIA libs."""
    if request.param == "gpu":
        pytest.importorskip("PyNvVideoCodec")
        pytest.importorskip("cvcuda")
    return request.param


@pytest.fixture
def sample_video_path():
    """Return a small demo mp4 if present; else skip."""
    candidates = [
        pathlib.Path(__file__).parent.parent.parent / "demo_assets/frame_extract/input/bbb_10s_1080p.mp4",
        pathlib.Path(__file__).parent.parent.parent / "demo_assets/frame_extract/input/futsal_30s_1080p.mp4",
    ]
    for p in candidates:
        if p.exists():
            return p
    pytest.skip(f"demo asset not found in {candidates}")


@pytest.fixture
def sample_video_bytes(sample_video_path):
    return sample_video_path.read_bytes()


@pytest.fixture(autouse=True)
def _clear_encode_params_cache():
    """Ensure the patches' ``EncodeParams`` lru_cache is reset between tests.

    Mock-based tests substitute ``nvimgcodec.EncodeParams`` with a
    ``MagicMock`` whose return value can end up in the cache underlying the
    ``cached_encode_params`` patch. Real GPU tests that follow then hit the
    cache and feed the real ``Encoder.encode()`` a ``MagicMock`` argument,
    which raises ``TypeError``.

    This autouse fixture is a defensive belt-and-braces. The patches'
    ``revert()`` in ``_cached_params.py`` already drops the cache when
    monkey-patches are uninstalled.
    """
    try:
        from frame_extract.patches import _cached_params
    except ImportError:
        yield
        return
    try:
        cache = getattr(_cached_params._state, "get", lambda *_: None)("cache")
        if cache is not None and hasattr(cache, "cache_clear"):
            cache.cache_clear()
    except Exception:
        pass
    yield
    try:
        cache = getattr(_cached_params._state, "get", lambda *_: None)("cache")
        if cache is not None and hasattr(cache, "cache_clear"):
            cache.cache_clear()
    except Exception:
        pass
