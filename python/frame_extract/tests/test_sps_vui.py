"""Tests for the SPS VUI pre-scan that gates SimpleDecoder routing."""

import pytest

from frame_extract.common.sps_vui import (
    is_sps_vui_safe_for_simpledecoder,
    _extract_first_sps_nal_from_avcc,
    _strip_emulation_prevention,
    _parse_sps_until_vui_timing,
)


# Real-world avcC bytes captured from the production sample set.
# Both are valid H.264 High @ 1080p / 720p, 29.97 fps containers.
_HEALTHY_AVCC_720P = bytes.fromhex(
    # sample_720p.mp4: num_units_in_tick=1001, time_scale=60000 -> 29.97 fps
    "0164001fffe1001a6764001facd9405005ba6a020202800001f480007530"
    "078c18cb01000668ebe132c8b0fdf8f800"
)
_BROKEN_AVCC_7624652 = bytes.fromhex(
    # 7624652-hd_*.mp4: num_units_in_tick=1, time_scale=60000 -> 30000 fps (bug)
    "01640028ffe1001d67640028acd980780227e59a808080a00000030020"
    "001d4c01e306334001000568e97b2c8bfdf8f800"
)


def test_extract_first_sps_nal_from_healthy_avcc():
    sps_nal = _extract_first_sps_nal_from_avcc(_HEALTHY_AVCC_720P)
    assert sps_nal is not None and len(sps_nal) >= 4
    assert sps_nal[0] & 0x1F == 7  # SPS NAL unit type


def test_extract_first_sps_nal_from_broken_avcc():
    sps_nal = _extract_first_sps_nal_from_avcc(_BROKEN_AVCC_7624652)
    assert sps_nal is not None and len(sps_nal) >= 4
    assert sps_nal[0] & 0x1F == 7


def test_extract_first_sps_nal_handles_empty_or_invalid():
    assert _extract_first_sps_nal_from_avcc(b"") is None
    assert _extract_first_sps_nal_from_avcc(b"\x02\x00\x00\x00\x00\x00\x00") is None  # bad version
    assert _extract_first_sps_nal_from_avcc(None) is None


def test_strip_emulation_prevention_basic():
    # The 0x03 is removed only when preceded by 0x00 0x00 (the H.264 rule).
    # Here the first 0x03 (at pos 2) is preceded by 0x00 0x00 and gets stripped;
    # the second 0x03 (at pos 5) is preceded by 0x01 0x02 and stays.
    src = bytes.fromhex("00000301020304")
    assert _strip_emulation_prevention(src) == bytes.fromhex("000001020304")


def test_strip_emulation_prevention_no_op():
    src = bytes.fromhex("aabbccddeeff")
    assert _strip_emulation_prevention(src) == src


def test_parse_healthy_vui_timing_matches_fps():
    sps_nal = _extract_first_sps_nal_from_avcc(_HEALTHY_AVCC_720P)
    rbsp = _strip_emulation_prevention(sps_nal[1:])
    info = _parse_sps_until_vui_timing(rbsp)
    assert info is not None
    assert info["vui_present"]
    assert info["timing_info_present"]
    assert info["num_units_in_tick"] == 1001
    assert info["time_scale"] == 60000


def test_parse_broken_vui_timing_matches_bug_signature():
    sps_nal = _extract_first_sps_nal_from_avcc(_BROKEN_AVCC_7624652)
    rbsp = _strip_emulation_prevention(sps_nal[1:])
    info = _parse_sps_until_vui_timing(rbsp)
    assert info is not None
    assert info["vui_present"]
    assert info["timing_info_present"]
    assert info["num_units_in_tick"] == 1, "Bug signature: nuit must be 1"
    assert info["time_scale"] == 60000


def test_is_safe_returns_true_for_healthy_h264():
    assert is_sps_vui_safe_for_simpledecoder(
        _HEALTHY_AVCC_720P, codec_name="h264"
    ) is True


def test_is_safe_returns_false_for_broken_h264():
    assert is_sps_vui_safe_for_simpledecoder(
        _BROKEN_AVCC_7624652, codec_name="h264"
    ) is False


def test_is_safe_returns_true_for_non_h264_codec():
    """HEVC/AV1 don't share the H.264 SPS VUI bug signature."""
    assert is_sps_vui_safe_for_simpledecoder(
        b"\x01anything", codec_name="hevc"
    ) is True
    assert is_sps_vui_safe_for_simpledecoder(
        b"\x01anything", codec_name="av1"
    ) is True


def test_is_safe_returns_true_for_missing_extradata():
    assert is_sps_vui_safe_for_simpledecoder(None, codec_name="h264") is True
    assert is_sps_vui_safe_for_simpledecoder(b"", codec_name="h264") is True


def test_is_safe_returns_true_for_unparseable_avcc_pre_vui():
    # Truncated avcC (only header, no SPS) -> we can't extract; treat as safe
    truncated = b"\x01\x64\x00\x28\xff\xe0"  # NumOfSPS=0
    assert is_sps_vui_safe_for_simpledecoder(truncated, codec_name="h264") is True


def test_is_safe_rejects_zero_nuit():
    """num_units_in_tick=0 would div-by-0 in our own check; reject."""
    # Synthesize a minimal SPS where nuit will parse to 0. Easier: monkeypatch
    # the parser path. Here we just exercise the explicit guard via the helper.
    from frame_extract.common.sps_vui import _MIN_SANE_FPS
    # Direct guard: an extradata-equivalent path with nuit=0 should yield unsafe
    # via the fps range check. We synthesize the broken case at the API level
    # by mocking `_parse_sps_until_vui_timing` instead of building a SPS by hand.
    import frame_extract.common.sps_vui as mod
    original = mod._parse_sps_until_vui_timing
    try:
        mod._parse_sps_until_vui_timing = lambda _rbsp: {
            "vui_present": True,
            "timing_info_present": True,
            "num_units_in_tick": 0,
            "time_scale": 60000,
        }
        assert mod.is_sps_vui_safe_for_simpledecoder(
            _HEALTHY_AVCC_720P, codec_name="h264"
        ) is False
    finally:
        mod._parse_sps_until_vui_timing = original


def test_is_safe_accepts_no_vui_timing():
    """Streams without VUI timing don't carry the failure mode."""
    import frame_extract.common.sps_vui as mod
    original = mod._parse_sps_until_vui_timing
    try:
        mod._parse_sps_until_vui_timing = lambda _rbsp: {
            "vui_present": True,
            "timing_info_present": False,
        }
        assert mod.is_sps_vui_safe_for_simpledecoder(
            _HEALTHY_AVCC_720P, codec_name="h264"
        ) is True
    finally:
        mod._parse_sps_until_vui_timing = original
