# -*- coding: utf-8 -*-
"""Tests root conftest.

Local dev venv has pyflink (skeleton) but lacks the alibaba-internal
``pyflink.dataframe`` submodule that nv_demo.* modules import at top level.
Stub the minimum surface (``pf.udf``, ``pf.DataType.binary``) when missing so
pure-Python core tests can import nv_demo modules without the full Flink
runtime. On the build server with real pyflink.dataframe this is a no-op.
"""

from __future__ import annotations

import sys
import types


def _ensure_pyflink_dataframe_stub() -> None:
    try:
        import pyflink.dataframe  # noqa: F401
        return
    except ImportError:
        pass

    pf = types.ModuleType("pyflink.dataframe")
    pf.udf = lambda **kw: (lambda f: f)
    pf.DataType = type(
        "DataType",
        (),
        {
            "binary": staticmethod(lambda: None),
            "string": staticmethod(lambda: None),
        },
    )
    pf.DataFrame = type("DataFrame", (), {})
    pf.col = lambda name: name
    pf.from_table = lambda *a, **kw: None
    sys.modules.setdefault("pyflink", types.ModuleType("pyflink"))
    sys.modules["pyflink.dataframe"] = pf


_ensure_pyflink_dataframe_stub()
