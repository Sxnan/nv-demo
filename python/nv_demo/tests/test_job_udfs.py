from pyflink.common import Row

from nv_demo.job import _ExtractAndCollectUDF


def test_extract_and_collect_udf_empty_input():
    """_ExtractAndCollectUDF.eval returns empty list for empty input."""
    from frame_extract.common.config import ExtractionConfig

    udf_instance = _ExtractAndCollectUDF(ExtractionConfig())
    result = udf_instance.eval(b"")
    assert result == []

    result_none = udf_instance.eval(None)
    assert result_none == []
