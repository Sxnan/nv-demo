import sys
import types


def _ensure_pyflink_stub():
    try:
        import pyflink.dataframe  # noqa
        return
    except ImportError:
        pass
    pf = types.ModuleType("pyflink.dataframe")
    pf.udf = lambda **kw: (lambda f: f)
    pf.DataType = type("DataType", (), {"binary": staticmethod(lambda: None), "string": staticmethod(lambda: None)})
    sys.modules.setdefault("pyflink", types.ModuleType("pyflink"))
    sys.modules["pyflink.dataframe"] = pf


_ensure_pyflink_stub()
