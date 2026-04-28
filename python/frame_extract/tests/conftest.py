"""Test-suite fixtures shared across frame_extract tests."""

from __future__ import annotations

import pytest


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
