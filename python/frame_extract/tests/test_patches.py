"""Unit tests for the monkey-patch package (mocks only, no GPU)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch as mock_patch

import pytest

from frame_extract.common.config import ExtractionConfig


# Fresh patches state per test — `revert()` clears patches AND flags.
@pytest.fixture(autouse=True)
def _patches_isolation():
    import frame_extract.patches as patches
    patches.revert()
    yield
    patches.revert()


# ---------------------------------------------------------------------------
# install / uninstall / revert lifecycle
# ---------------------------------------------------------------------------

class TestLifecycle:
    def test_apply_installs_all_patches(self):
        import frame_extract.patches as patches

        patches.apply()
        st = patches.status()
        assert st["patches_applied"] == {
            "low_latency": True,
            "cached_encode_params": True,
            "simpledecoder_reuse": True,
            "fast_mp4_probe": True,
        }

    def test_apply_with_flags_sets_flags(self):
        import frame_extract.patches as patches

        patches.apply(low_latency=True, simpledecoder_reuse=True)
        flags = patches.get_flags()
        assert flags["low_latency"] is True
        assert flags["simpledecoder_reuse"] is True
        assert flags["cached_encode_params"] is False  # unchanged
        assert flags["safe_mode"] is False             # unchanged

    def test_apply_is_idempotent(self):
        import frame_extract.patches as patches
        import PyNvVideoCodec as nvc

        patches.apply()
        once = nvc.CreateDecoder
        patches.apply()
        twice = nvc.CreateDecoder
        # Same wrapper, not double-wrapped.
        assert once is twice

    def test_revert_restores_originals(self):
        import frame_extract.patches as patches
        import PyNvVideoCodec as nvc
        from nvidia import nvimgcodec
        from frame_extract.common import extractor as ext

        orig_create_decoder = nvc.CreateDecoder
        orig_encode_params = nvimgcodec.EncodeParams
        orig_process_bytes = ext.FrameExtractor.process_bytes
        orig_close = ext.FrameExtractor.close

        patches.apply()
        assert nvc.CreateDecoder is not orig_create_decoder
        assert nvimgcodec.EncodeParams is not orig_encode_params

        patches.revert()
        assert nvc.CreateDecoder is orig_create_decoder
        assert nvimgcodec.EncodeParams is orig_encode_params
        assert ext.FrameExtractor.process_bytes is orig_process_bytes
        assert ext.FrameExtractor.close is orig_close

    def test_revert_resets_all_flags(self):
        import frame_extract.patches as patches
        patches.apply(low_latency=True, simpledecoder_reuse=True, safe_mode=True)
        patches.revert()
        flags = patches.get_flags()
        assert all(v is False for v in flags.values())

    def test_enable_all_disable_all(self):
        import frame_extract.patches as patches

        patches.enable_all()
        flags = patches.get_flags()
        assert flags["low_latency"]
        assert flags["cached_encode_params"]
        assert flags["simpledecoder_reuse"]
        assert flags["fast_mp4_probe"]

        patches.disable_all()
        flags = patches.get_flags()
        assert not any(v for v in flags.values())

    def test_set_flag_unknown_raises(self):
        import frame_extract.patches as patches
        with pytest.raises(KeyError):
            patches.set_flag("not_a_real_flag", True)


# ---------------------------------------------------------------------------
# Opt A: low_latency
# ---------------------------------------------------------------------------

class TestLowLatencyPatch:
    """Tests use ``mock_patch.dict`` to scope the spy injection — the
    ``_state["orig"]`` modification is auto-restored at exit so the real
    ``nvc.CreateDecoder`` reference doesn't leak into subsequent tests."""

    def test_low_latency_kwarg_injected_when_flag_on(self):
        import PyNvVideoCodec as nvc
        import frame_extract.patches as patches
        from frame_extract.patches import _low_latency

        captured = {}

        def fake_orig(*args, **kwargs):
            captured.update(kwargs)
            return MagicMock(name="decoder")

        patches.apply(low_latency=True)
        with mock_patch.dict(_low_latency._state, {"orig": fake_orig}):
            nvc.CreateDecoder(gpuid=0, codec=1)
        assert captured.get("latency") == nvc.DisplayDecodeLatencyType.LOW

    def test_low_latency_kwarg_not_injected_when_flag_off(self):
        import PyNvVideoCodec as nvc
        import frame_extract.patches as patches
        from frame_extract.patches import _low_latency

        captured = {}

        def fake_orig(*args, **kwargs):
            captured.update(kwargs)

        patches.install()  # patches present, all flags off
        with mock_patch.dict(_low_latency._state, {"orig": fake_orig}):
            nvc.CreateDecoder(gpuid=0)
        assert "latency" not in captured

    def test_low_latency_respects_explicit_user_kwarg(self):
        """If the caller already passed ``latency=...``, don't overwrite it."""
        import PyNvVideoCodec as nvc
        from frame_extract.patches import _low_latency
        import frame_extract.patches as patches
        patches.apply(low_latency=True)

        captured = {}

        def fake_orig(*args, **kwargs):
            captured.update(kwargs)

        with mock_patch.dict(_low_latency._state, {"orig": fake_orig}):
            nvc.CreateDecoder(gpuid=0, latency="USER_VALUE")
        assert captured["latency"] == "USER_VALUE"


# ---------------------------------------------------------------------------
# Opt B: cached_encode_params
# ---------------------------------------------------------------------------

class TestCachedEncodeParamsPatch:
    def test_same_quality_returns_same_instance(self):
        import frame_extract.patches as patches
        from nvidia import nvimgcodec

        patches.apply(cached_encode_params=True)

        a = nvimgcodec.EncodeParams(
            quality_type=nvimgcodec.QualityType.QUALITY,
            quality_value=85,
        )
        b = nvimgcodec.EncodeParams(
            quality_type=nvimgcodec.QualityType.QUALITY,
            quality_value=85,
        )
        assert a is b, "Same (quality_type, quality_value) must reuse instance"

    def test_different_quality_returns_different_instance(self):
        import frame_extract.patches as patches
        from nvidia import nvimgcodec

        patches.apply(cached_encode_params=True)

        a = nvimgcodec.EncodeParams(
            quality_type=nvimgcodec.QualityType.QUALITY,
            quality_value=85,
        )
        b = nvimgcodec.EncodeParams(
            quality_type=nvimgcodec.QualityType.QUALITY,
            quality_value=70,
        )
        assert a is not b

    def test_flag_off_falls_back_to_original(self):
        """With the flag off, every call constructs a fresh EncodeParams."""
        import frame_extract.patches as patches
        from nvidia import nvimgcodec

        patches.install()  # patches present, all flags off
        a = nvimgcodec.EncodeParams(
            quality_type=nvimgcodec.QualityType.QUALITY,
            quality_value=85,
        )
        b = nvimgcodec.EncodeParams(
            quality_type=nvimgcodec.QualityType.QUALITY,
            quality_value=85,
        )
        assert a is not b

    def test_cache_info_exposes_lru_stats(self):
        import frame_extract.patches as patches
        from nvidia import nvimgcodec

        patches.apply(cached_encode_params=True)
        nvimgcodec.EncodeParams(
            quality_type=nvimgcodec.QualityType.QUALITY,
            quality_value=85,
        )
        nvimgcodec.EncodeParams(
            quality_type=nvimgcodec.QualityType.QUALITY,
            quality_value=85,
        )
        info = patches.status()["encode_params_cache"]
        assert info is not None
        assert info.hits >= 1


# ---------------------------------------------------------------------------
# Opt C: simpledecoder_reuse + safe_mode + SPS gating + routing stats
# ---------------------------------------------------------------------------

# Real-world avcC bytes used by test_sps_vui.py — same fixtures.
_HEALTHY_AVCC = bytes.fromhex(
    "0164001fffe1001a6764001facd9405005ba6a020202800001f480007530"
    "078c18cb01000668ebe132c8b0fdf8f800"
)
_BROKEN_AVCC = bytes.fromhex(
    "01640028ffe1001d67640028acd980780227e59a808080a00000030020"
    "001d4c01e306334001000568e97b2c8bfdf8f800"
)


def _make_av_mock(extradata: bytes, codec: str = "h264", total_frames: int = 100):
    """Build an ``av.open(...)`` mock returning a single-stream container."""
    mock_av = MagicMock()
    stream = MagicMock()
    stream.average_rate = 30.0
    stream.width = 1920
    stream.height = 1080
    stream.frames = total_frames
    stream.time_base = None
    stream.duration = None
    stream.codec_context.extradata = extradata
    stream.codec_context.name = codec
    container = MagicMock()
    container.streams.video = [stream]
    container.__enter__ = MagicMock(return_value=container)
    container.__exit__ = MagicMock(return_value=False)
    mock_av.open.return_value = container
    return mock_av


def _patched_extractor_with_mocks(av_mock):
    """Build a ``FrameExtractor`` with all GPU/IO dependencies mocked.

    Returns ``(extractor, mocks)`` where ``mocks`` is a tuple of patch
    objects so the caller can inspect calls.
    """
    import frame_extract.patches as patches
    from frame_extract.common.extractor import FrameExtractor
    from frame_extract.patches import _simpledecoder

    nvc_mock = MagicMock()
    nvc_mock.OutputColorType.RGB = "RGB"
    nvc_mock.DisplayDecodeLatencyType.LOW = "LOW_LATENCY"

    sd_instance = MagicMock(spec=["reconfigure_decoder", "__getitem__"])
    sd_instance.__getitem__ = MagicMock(return_value=MagicMock())
    nvc_mock.SimpleDecoder.return_value = sd_instance

    demuxer = MagicMock()
    demuxer.GetNvCodecId.return_value = 1
    demuxer.__iter__ = MagicMock(return_value=iter([MagicMock()]))
    decoder = MagicMock(spec=["Decode"])
    decoder.Decode.return_value = [MagicMock()]
    nvc_mock.CreateDemuxer.return_value = demuxer
    nvc_mock.CreateDecoder.return_value = decoder

    torch_mock = MagicMock()
    ft = MagicMock()
    ft.shape = (1080, 1920, 3)
    ft.clone.return_value = ft
    torch_mock.from_dlpack.return_value = ft

    cvcuda_mock = MagicMock()
    cvcuda_mock.Interp.LINEAR = "LINEAR"

    nvimg_mock = MagicMock()

    class FakeCS:
        size = 10

        def __bytes__(self):
            return b"\xff\xd8" + b"\x00" * 8

    def _fake_encode(image_or_list, *args, **kwargs):
        if isinstance(image_or_list, list):
            return [FakeCS() for _ in image_or_list]
        return FakeCS()

    encoder_mock = MagicMock()
    encoder_mock.encode.side_effect = _fake_encode
    nvimg_mock.Encoder.return_value = encoder_mock
    nvimg_mock.QualityType.QUALITY = "QUALITY"

    patches.apply(simpledecoder_reuse=True)

    cfg = ExtractionConfig(strategy="uniform_n", sample_n=3)
    ctx_managers = [
        mock_patch("frame_extract.patches._simpledecoder.nvc", nvc_mock),
        mock_patch("frame_extract.patches._simpledecoder.torch", torch_mock),
        mock_patch("frame_extract.patches._simpledecoder.av", av_mock),
        mock_patch("frame_extract.common.extractor.nvc", nvc_mock),
        mock_patch("frame_extract.common.extractor.torch", torch_mock),
        mock_patch("frame_extract.common.extractor.av", av_mock),
        mock_patch("frame_extract.common.compressor.cvcuda", cvcuda_mock),
        mock_patch("frame_extract.common.compressor.nvimgcodec", nvimg_mock),
        mock_patch("frame_extract.common.compressor.torch", torch_mock),
    ]
    for cm in ctx_managers:
        cm.start()

    return FrameExtractor(cfg), ctx_managers, sd_instance, nvc_mock


class TestSimpleDecoderPatch:
    def test_healthy_clip_routes_to_simpledecoder(self):
        import frame_extract.patches as patches
        av_mock = _make_av_mock(_HEALTHY_AVCC)
        ex, ctx, sd, nvc_mock = _patched_extractor_with_mocks(av_mock)
        try:
            ex.process_bytes(b"healthy_clip_bytes")
            assert nvc_mock.SimpleDecoder.called
            assert ex._patches_state["routing"]["sd"] == 1
            assert ex._patches_state["routing"]["fallback"] == 0
            assert ex._patches_state["routing"]["last"] == "simpledecoder"
            stats = patches.get_routing_stats()
            assert stats["sd"] == 1
            assert stats["total"] == 1
        finally:
            ex.close()
            for cm in ctx:
                cm.stop()

    def test_broken_clip_routes_to_streaming_fallback(self):
        import frame_extract.patches as patches
        av_mock = _make_av_mock(_BROKEN_AVCC)
        ex, ctx, sd, nvc_mock = _patched_extractor_with_mocks(av_mock)
        try:
            ex.process_bytes(b"broken_clip_bytes")
            assert not nvc_mock.SimpleDecoder.called
            # The streaming fallback path uses CreateDemuxer + CreateDecoder
            assert nvc_mock.CreateDemuxer.called
            assert nvc_mock.CreateDecoder.called
            assert ex._patches_state["routing"]["fallback"] == 1
            assert ex._patches_state["routing"]["sd"] == 0
            assert ex._patches_state["routing"]["last"] == "streaming"
        finally:
            ex.close()
            for cm in ctx:
                cm.stop()

    def test_second_healthy_clip_calls_reconfigure(self):
        av_mock = _make_av_mock(_HEALTHY_AVCC)
        ex, ctx, sd, nvc_mock = _patched_extractor_with_mocks(av_mock)
        try:
            ex.process_bytes(b"clip_1")
            ex.process_bytes(b"clip_2")
            ex.process_bytes(b"clip_3")
            nvc_mock.SimpleDecoder.assert_called_once()
            assert sd.reconfigure_decoder.call_count == 2
        finally:
            ex.close()
            for cm in ctx:
                cm.stop()

    def test_safe_mode_runtime_toggle_skips_simpledecoder(self):
        import frame_extract.patches as patches
        av_mock = _make_av_mock(_HEALTHY_AVCC)
        ex, ctx, sd, nvc_mock = _patched_extractor_with_mocks(av_mock)
        try:
            ex.process_bytes(b"clip_1")  # SD path
            patches.set_flag("safe_mode", True)
            ex.process_bytes(b"clip_2")  # falls back

            assert ex._patches_state["routing"]["sd"] == 1
            assert ex._patches_state["routing"]["fallback"] == 1
        finally:
            ex.close()
            for cm in ctx:
                cm.stop()

    def test_flag_off_skips_simpledecoder_entirely(self):
        """When ``simpledecoder_reuse`` is off, every clip uses the original."""
        import frame_extract.patches as patches
        av_mock = _make_av_mock(_HEALTHY_AVCC)
        ex, ctx, sd, nvc_mock = _patched_extractor_with_mocks(av_mock)
        try:
            patches.set_flag("simpledecoder_reuse", False)
            ex.process_bytes(b"clip_1")
            assert not nvc_mock.SimpleDecoder.called
            # Original streaming path still runs
            assert nvc_mock.CreateDemuxer.called
        finally:
            ex.close()
            for cm in ctx:
                cm.stop()

    def test_close_cleans_up_tempfile(self):
        import os
        av_mock = _make_av_mock(_HEALTHY_AVCC)
        ex, ctx, sd, nvc_mock = _patched_extractor_with_mocks(av_mock)
        try:
            ex.process_bytes(b"clip_1")
            tempfile_path = ex._patches_state["tempfile_path"]
            assert tempfile_path and os.path.exists(tempfile_path)
        finally:
            ex.close()
            for cm in ctx:
                cm.stop()

        # After close: tempfile gone, sd dropped
        assert not os.path.exists(tempfile_path)
        assert ex._patches_state["sd"] is None
        assert ex._patches_state["tempfile_path"] is None

    def _make_keyframe_test_mocks(self):
        """Shared scaffolding for keyframe gating tests."""
        nvc_mock = MagicMock()
        nvc_mock.OutputColorType.RGB = "RGB"
        nvc_mock.DisplayDecodeLatencyType.LOW = "LOW_LATENCY"
        sd_instance = MagicMock(spec=[
            "reconfigure_decoder", "__getitem__",
        ])
        sd_instance.__getitem__ = MagicMock(return_value=MagicMock())
        nvc_mock.SimpleDecoder.return_value = sd_instance

        demuxer = MagicMock()
        demuxer.GetNvCodecId.return_value = 1
        demuxer.__iter__ = MagicMock(return_value=iter([MagicMock()]))
        decoder = MagicMock(spec=["Decode"])
        decoder.Decode.return_value = [MagicMock()]
        nvc_mock.CreateDemuxer.return_value = demuxer
        nvc_mock.CreateDecoder.return_value = decoder

        torch_mock = MagicMock()
        ft = MagicMock()
        ft.shape = (1080, 1920, 3)
        ft.clone.return_value = ft
        torch_mock.from_dlpack.return_value = ft

        cvcuda_mock = MagicMock()
        cvcuda_mock.Interp.LINEAR = "LINEAR"

        nvimg_mock = MagicMock()

        class FakeCS:
            size = 10

            def __bytes__(self):
                return b"\xff\xd8" + b"\x00" * 8

        def _fake_encode(image_or_list, *args, **kwargs):
            if isinstance(image_or_list, list):
                return [FakeCS() for _ in image_or_list]
            return FakeCS()

        encoder_mock = MagicMock()
        encoder_mock.encode.side_effect = _fake_encode
        nvimg_mock.Encoder.return_value = encoder_mock
        nvimg_mock.QualityType.QUALITY = "QUALITY"

        av_mock = _make_av_mock(_HEALTHY_AVCC)

        # Stub compute_sample_indices so the keyframe-PyAV demux step
        # (which would fail on our fake bytes) is bypassed in both the
        # streaming-fallback and SimpleDecoder paths.
        def fake_compute(total, fps, config, **kwargs):
            return [0, 100]

        ctxs = [
            mock_patch("frame_extract.patches._simpledecoder.nvc", nvc_mock),
            mock_patch("frame_extract.patches._simpledecoder.torch", torch_mock),
            mock_patch("frame_extract.patches._simpledecoder.av", av_mock),
            mock_patch(
                "frame_extract.patches._simpledecoder.compute_sample_indices",
                side_effect=fake_compute,
            ),
            mock_patch("frame_extract.common.extractor.nvc", nvc_mock),
            mock_patch("frame_extract.common.extractor.torch", torch_mock),
            mock_patch("frame_extract.common.extractor.av", av_mock),
            mock_patch(
                "frame_extract.common.extractor.compute_sample_indices",
                side_effect=fake_compute,
            ),
            mock_patch("frame_extract.common.compressor.cvcuda", cvcuda_mock),
            mock_patch("frame_extract.common.compressor.nvimgcodec", nvimg_mock),
            mock_patch("frame_extract.common.compressor.torch", torch_mock),
        ]
        return ctxs, nvc_mock, sd_instance

    def test_keyframe_default_off_routes_to_streaming_fallback(self):
        """``keyframe_acceleration=False`` (default) must route keyframe
        clips through the original v1 streaming path, NOT SimpleDecoder.

        Justification: SimpleDecoder + ``get_batch_frames_by_index``
        returns one frame per upstream IDR — long-GOP clips may give
        as few as 2 frames per ~9 s, which is too sparse for downstream
        video-to-text. The trade-off is gated behind an explicit flag.
        """
        import frame_extract.patches as patches
        from frame_extract.common.config import ExtractionConfig as _Cfg
        from frame_extract.common.extractor import FrameExtractor

        cfg = _Cfg(strategy="keyframe", sample_n=3, backend="gpu")
        ctxs, nvc_mock, sd_instance = self._make_keyframe_test_mocks()

        # Engage SimpleDecoder reuse but leave keyframe_acceleration off.
        patches.apply(simpledecoder_reuse=True, keyframe_acceleration=False)

        for cm in ctxs:
            cm.start()
        try:
            ex = FrameExtractor(cfg)
            try:
                ex.process_bytes(b"healthy_with_idrs")
            finally:
                ex.close()
        finally:
            for cm in ctxs:
                cm.stop()

        # SimpleDecoder must NOT be touched on the default-off keyframe path.
        assert not nvc_mock.SimpleDecoder.called
        nvc_mock.CreateDemuxer.assert_called()
        nvc_mock.CreateDecoder.assert_called()
        routing = ex._patches_state["routing"]
        assert routing["sd"] == 0
        assert routing["fallback"] == 1
        assert routing["keyframe_fallback"] == 1
        assert routing["last"] == "streaming_keyframe"

    def test_keyframe_acceleration_on_uses_simpledecoder(self):
        """``keyframe_acceleration=True`` opt-in: keyframe clips DO use
        the SimpleDecoder fast path. Also asserts the one-shot warning
        is emitted exactly once."""
        import logging
        import frame_extract.patches as patches
        from frame_extract.patches import _simpledecoder as _sd
        from frame_extract.common.config import ExtractionConfig as _Cfg
        from frame_extract.common.extractor import FrameExtractor

        cfg = _Cfg(strategy="keyframe", sample_n=3, backend="gpu")
        ctxs, nvc_mock, sd_instance = self._make_keyframe_test_mocks()
        patches.apply(simpledecoder_reuse=True, keyframe_acceleration=True)
        # Reset the one-shot warning state so this test starts fresh.
        _sd._KEYFRAME_ACCEL_WARNING_EMITTED = False

        for cm in ctxs:
            cm.start()
        try:
            ex = FrameExtractor(cfg)
            try:
                with self._capture_warnings(_sd.logger) as records:
                    ex.process_bytes(b"healthy_clip_1")
                    ex.process_bytes(b"healthy_clip_2")
            finally:
                ex.close()
        finally:
            for cm in ctxs:
                cm.stop()

        # SimpleDecoder is constructed (clip 1) and reconfigured (clip 2).
        nvc_mock.SimpleDecoder.assert_called_once()
        assert sd_instance.reconfigure_decoder.call_count == 1
        routing = ex._patches_state["routing"]
        assert routing["sd"] == 2
        assert routing["fallback"] == 0
        assert routing["last"] == "simpledecoder"
        # Warning emitted exactly once across two clips.
        keyframe_warns = [r for r in records
                          if "keyframe_acceleration" in r.getMessage()
                          and r.levelno == logging.WARNING]
        assert len(keyframe_warns) == 1, (
            f"expected exactly 1 one-shot warning, got {len(keyframe_warns)}"
        )

    @staticmethod
    def _capture_warnings(target_logger):
        """Tiny context manager to capture log records on a given logger."""
        import logging

        class _Capture(logging.Handler):
            def __init__(self):
                super().__init__()
                self.records = []

            def emit(self, record):
                self.records.append(record)

        class _Ctx:
            def __init__(self):
                self.handler = _Capture()
                self.target = target_logger

            def __enter__(self):
                self.handler.setLevel(logging.DEBUG)
                self.target.addHandler(self.handler)
                self.target.setLevel(logging.DEBUG)
                return self.handler.records

            def __exit__(self, *exc):
                self.target.removeHandler(self.handler)

        return _Ctx()


# ---------------------------------------------------------------------------
# Opt D: fast_mp4_probe (pure-Python MP4 atom parser)
# ---------------------------------------------------------------------------

def _atom(atype: bytes, payload: bytes) -> bytes:
    """Tiny helper: build a single MP4 atom (4-byte size + 4-byte type + payload)."""
    import struct
    return struct.pack(">I", 8 + len(payload)) + atype + payload


def _build_minimal_mp4(
    *, timescale: int = 30000, duration: int = 90090,
    width: int = 1280, height: int = 720,
    fourcc: bytes = b"avc1", inner_box=(b"avcC", b"\x01\x64\x00\x1f" + b"\xff" * 20),
    stts_entries=((269, 1001),),
) -> bytes:
    """Build the smallest MP4 our parser will accept end-to-end."""
    import struct

    mdhd = _atom(
        b"mdhd",
        b"\x00\x00\x00\x00"          # version + flags
        + b"\x00" * 8                 # creation + modification time
        + struct.pack(">I", timescale)
        + struct.pack(">I", duration)
        + b"\x00" * 4                 # language + pre_defined
    )
    hdlr = _atom(
        b"hdlr",
        b"\x00\x00\x00\x00" + b"\x00" * 4 + b"vide" + b"\x00" * 12 + b"\x00",
    )
    visual = (
        b"\x00" * 6 + b"\x00\x01"                 # reserved + data_reference_index
        + b"\x00" * 16                             # pre_defined / reserved
        + struct.pack(">HH", width, height)
        + b"\x00\x48\x00\x00" + b"\x00\x48\x00\x00"  # horiz/vert res
        + b"\x00" * 4
        + b"\x00\x01"                              # frame_count
        + b"\x00" * 32                             # compressorname
        + b"\x00\x18"                              # depth
        + b"\xff\xff"                              # pre_defined
    )
    inner_atype, inner_payload = inner_box
    sample_entry = _atom(fourcc, visual + _atom(inner_atype, inner_payload))
    stsd = _atom(
        b"stsd",
        b"\x00\x00\x00\x00" + struct.pack(">I", 1) + sample_entry,
    )
    stts_payload = b"\x00\x00\x00\x00" + struct.pack(">I", len(stts_entries))
    for sc, sd in stts_entries:
        stts_payload += struct.pack(">II", sc, sd)
    stts = _atom(b"stts", stts_payload)
    stbl = _atom(b"stbl", stsd + stts)
    minf = _atom(b"minf", stbl)
    mdia = _atom(b"mdia", mdhd + hdlr + minf)
    trak = _atom(b"trak", mdia)
    moov = _atom(b"moov", trak)
    ftyp = _atom(b"ftyp", b"mp42\x00\x00\x00\x00")
    return ftyp + moov


class TestFastMp4ProbeParser:
    """Synthetic-MP4 unit tests for :func:`parse_mp4_metadata`. End-to-end
    correctness on real files is covered by ``test_patches_parity.py``."""

    def test_h264_avcc_parses_round_trip(self):
        from frame_extract.patches import _fast_mp4_probe

        avcc = b"\x01\x64\x00\x1f" + b"\xff\xe1\x00\x10" + b"\x67" * 16 + b"\x01\x00\x06" + b"\x68" * 6
        # duration = 269 * 1001 = 269269 ticks @ 30000 Hz → 8.976s, fps = 29.97
        mp4 = _build_minimal_mp4(
            timescale=30000, duration=269269, width=1280, height=720,
            fourcc=b"avc1", inner_box=(b"avcC", avcc),
            stts_entries=[(269, 1001)],
        )
        m = _fast_mp4_probe.parse_mp4_metadata(mp4)
        assert m["codec"] == "h264"
        assert (m["width"], m["height"]) == (1280, 720)
        assert m["total_frames"] == 269
        assert abs(m["fps"] - 30000 / 1001) < 0.01
        assert m["extradata"] == avcc

    def test_hevc_hvcc_detected(self):
        from frame_extract.patches import _fast_mp4_probe

        # duration = 240 * 512 = 122880 ticks @ 12288 Hz → 10s, fps = 24
        mp4 = _build_minimal_mp4(
            timescale=12288, duration=122880, width=1920, height=1080,
            fourcc=b"hvc1", inner_box=(b"hvcC", b"\x01" + b"\x00" * 30),
            stts_entries=[(240, 512)],
        )
        m = _fast_mp4_probe.parse_mp4_metadata(mp4)
        assert m["codec"] == "hevc"
        assert m["total_frames"] == 240
        assert (m["width"], m["height"]) == (1920, 1080)
        assert abs(m["fps"] - 24.0) < 0.01

    def test_garbage_bytes_raises(self):
        from frame_extract.patches import _fast_mp4_probe
        with pytest.raises(Exception):
            _fast_mp4_probe.parse_mp4_metadata(b"\xde\xad\xbe\xef" * 8)

    def test_no_moov_raises(self):
        from frame_extract.patches import _fast_mp4_probe
        ftyp_only = _atom(b"ftyp", b"mp42\x00\x00\x00\x00")
        with pytest.raises(ValueError, match="moov"):
            _fast_mp4_probe.parse_mp4_metadata(ftyp_only)

    def test_fragmented_mp4_with_empty_stts_falls_back(self):
        """Fragmented MP4 has stts entry_count==0; parser must reject so the
        patch falls back to PyAV (which can read moof/trun)."""
        from frame_extract.patches import _fast_mp4_probe
        mp4 = _build_minimal_mp4(stts_entries=[])
        with pytest.raises(ValueError, match="stts"):
            _fast_mp4_probe.parse_mp4_metadata(mp4)


class TestFastMp4ProbePatch:
    """Test the patched ``extractor._get_metadata_from_bytes`` wrapper."""

    def test_fast_path_returns_metadata_without_calling_pyav_orig(self):
        import frame_extract.patches as patches
        from frame_extract.patches import _fast_mp4_probe
        from frame_extract.common import extractor as _ext

        called = {"orig": 0}

        def fake_orig(_b):
            called["orig"] += 1
            return (0.0, 0, 0, 0, 0.0, 0.0)

        mp4 = _build_minimal_mp4(stts_entries=[(150, 1001)])
        patches.apply(fast_mp4_probe=True)
        try:
            with mock_patch.dict(_fast_mp4_probe._state, {"orig": fake_orig}):
                fps, w, h, frames, dur, tb = _ext._get_metadata_from_bytes(mp4)
            assert called["orig"] == 0, "fast path must not invoke fallback"
            assert (w, h, frames) == (1280, 720, 150)
        finally:
            patches.revert()

    def test_garbage_falls_back_to_orig(self):
        import frame_extract.patches as patches
        from frame_extract.patches import _fast_mp4_probe
        from frame_extract.common import extractor as _ext

        sentinel = (30.0, 1920, 1080, 100, 5.0, 1.0 / 12288)

        def fake_orig(_b):
            return sentinel

        patches.apply(fast_mp4_probe=True)
        try:
            with mock_patch.dict(_fast_mp4_probe._state, {"orig": fake_orig}):
                got = _ext._get_metadata_from_bytes(b"not_an_mp4_at_all")
            assert got == sentinel
        finally:
            patches.revert()

    def test_flag_off_routes_to_original(self):
        """With the flag off, even a valid MP4 must go through the original."""
        import frame_extract.patches as patches
        from frame_extract.patches import _fast_mp4_probe
        from frame_extract.common import extractor as _ext

        called = {"orig": 0}

        def fake_orig(_b):
            called["orig"] += 1
            return (24.0, 100, 100, 1, 0.04, 1.0 / 12288)

        patches.apply(fast_mp4_probe=False)
        try:
            with mock_patch.dict(_fast_mp4_probe._state, {"orig": fake_orig}):
                _ext._get_metadata_from_bytes(_build_minimal_mp4())
            assert called["orig"] == 1
        finally:
            patches.revert()

    def test_revert_restores_original_get_metadata(self):
        import frame_extract.patches as patches
        from frame_extract.common import extractor as _ext

        orig = _ext._get_metadata_from_bytes
        patches.apply(fast_mp4_probe=True)
        assert _ext._get_metadata_from_bytes is not orig
        patches.revert()
        assert _ext._get_metadata_from_bytes is orig
