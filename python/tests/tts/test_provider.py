# -*- coding: utf-8 -*-
"""TTSProvider abstract + factory dispatch tests.

CosyVoice + QwenTTS Provider implementations are tested with mocked HTTP /
dashscope so they don't burn API quota in CI.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from nv_demo.tts.provider import TTSProvider, TTSProviderError, make_provider
from nv_demo.tts.types import Cue, TTSResult


FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"


# ───────────── ABC + factory dispatch ─────────────

class TestMakeProvider:
    def test_dispatch_cosyvoice_v3_flash(self):
        p = make_provider(provider="cosyvoice-v3-flash", api_key="sk-test")
        from nv_demo.tts.cosyvoice_provider import CosyVoiceProvider
        assert isinstance(p, CosyVoiceProvider)
        assert p.name == "cosyvoice-v3-flash"

    def test_dispatch_cosyvoice_v3_plus(self):
        p = make_provider(provider="cosyvoice-v3-plus", api_key="sk-test")
        from nv_demo.tts.cosyvoice_provider import CosyVoiceProvider
        assert isinstance(p, CosyVoiceProvider)
        assert p.name == "cosyvoice-v3-plus"

    def test_dispatch_qwen_tts(self):
        p = make_provider(provider="qwen3-tts-flash", api_key="sk-test")
        from nv_demo.tts.qwen_tts_provider import QwenTTSProvider
        assert isinstance(p, QwenTTSProvider)
        assert p.name == "qwen3-tts-flash"

    def test_unknown_provider_raises(self):
        with pytest.raises(ValueError, match="unknown provider"):
            make_provider(provider="fictional-tts-v9", api_key="sk-test")

    def test_provider_kwargs_forwarded(self):
        p = make_provider(provider="cosyvoice-v3-flash", api_key="sk-test",
                          voice="longanhuan", instruction="你说话的情感是happy。")
        assert p._voice == "longanhuan"
        assert p._instruction == "你说话的情感是happy。"

    def test_missing_api_key_raises(self):
        with pytest.raises(ValueError, match="api_key"):
            make_provider(provider="cosyvoice-v3-flash", api_key="")
        with pytest.raises(ValueError, match="api_key"):
            make_provider(provider="qwen3-tts-flash", api_key="")


# ───────────── CosyVoiceProvider with real-fixture mocked HTTP ─────────────

class _FakeResponse:
    """Minimal stand-in for requests.Response under stream=True usage."""
    def __init__(self, status_code: int, body_bytes: bytes):
        self.status_code = status_code
        self._body = body_bytes
        self.text = body_bytes.decode("utf-8", errors="replace")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_lines(self, decode_unicode=False, delimiter=b"\n"):
        for line in self._body.split(delimiter):
            yield line


class TestCosyVoiceProviderMocked:
    @pytest.fixture
    def fixture_bytes(self):
        path = FIXTURE_DIR / "cosyvoice_sse_happy.bin"
        if not path.exists():
            pytest.skip(f"Fixture not present: {path}")
        return path.read_bytes()

    def test_synthesize_returns_audio_and_cues(self, fixture_bytes):
        from nv_demo.tts.cosyvoice_provider import CosyVoiceProvider

        provider = CosyVoiceProvider(
            model="cosyvoice-v3-flash",
            voice="longanyang",
            api_key="sk-test",
            instruction="你说话的情感是happy。",
        )
        with patch("nv_demo.tts.cosyvoice_provider.requests.post") as mock_post:
            mock_post.return_value = _FakeResponse(200, fixture_bytes)
            result = provider.synthesize("anything", request_id="test-1")

        # Audio: padded WAV ≥ 20s × 24000 × 2 bytes (RTMP V/A drift fix)
        assert isinstance(result, TTSResult)
        assert result.provider_name == "cosyvoice-v3-flash"
        assert result.audio_codec == "pcm_s16le"
        assert result.sample_rate == 24000
        assert result.audio_bytes.startswith(b"RIFF")
        # The fixture audio (~12s) plus 20s padding = at least 30s of PCM
        # Padded length: 24kHz × 1ch × 2 bytes × 30s ≈ 1.44MB minimum
        assert len(result.audio_bytes) > 1_400_000

        # Cues: 3 sentences (fixture text has 3 句号)
        assert result.cues is not None
        assert len(result.cues) == 3
        assert all(isinstance(c, Cue) for c in result.cues)
        # Chronological ordering
        for i in range(len(result.cues) - 1):
            assert result.cues[i].begin_ms <= result.cues[i + 1].begin_ms

    def test_synthesize_request_payload_shape(self, fixture_bytes):
        """Verify CRITICAL: word_timestamp_enabled goes into `input`, not `parameters`.
        (Phase 1 PoC bug: putting it under parameters silently failed.)"""
        from nv_demo.tts.cosyvoice_provider import CosyVoiceProvider

        provider = CosyVoiceProvider(
            model="cosyvoice-v3-flash",
            voice="longanyang",
            api_key="sk-test",
            instruction="你说话的情感是happy。",
        )
        with patch("nv_demo.tts.cosyvoice_provider.requests.post") as mock_post:
            mock_post.return_value = _FakeResponse(200, fixture_bytes)
            provider.synthesize("text", request_id="r1")

        kwargs = mock_post.call_args.kwargs
        sent_json = kwargs["json"]
        assert sent_json["model"] == "cosyvoice-v3-flash"
        # ALL params under input (no top-level "parameters")
        assert "parameters" not in sent_json
        assert sent_json["input"]["word_timestamp_enabled"] is True
        assert sent_json["input"]["voice"] == "longanyang"
        assert sent_json["input"]["instruction"] == "你说话的情感是happy。"
        # Headers — critical for SSE
        headers = kwargs["headers"]
        assert headers["X-DashScope-SSE"] == "enable"
        assert headers["Authorization"] == "Bearer sk-test"

    def test_http_error_raises_provider_error(self):
        from nv_demo.tts.cosyvoice_provider import CosyVoiceProvider

        provider = CosyVoiceProvider(model="cosyvoice-v3-flash", voice="longanyang", api_key="sk-test")
        with patch("nv_demo.tts.cosyvoice_provider.requests.post") as mock_post:
            mock_post.return_value = _FakeResponse(403, b'{"error":"forbidden"}')
            with pytest.raises(TTSProviderError, match="HTTP 403"):
                provider.synthesize("x", request_id="r1")

    def test_server_error_event_raises_provider_error(self):
        """dashscope returns 200 + event=error for InvalidParameter etc.
        Provider must surface this as an exception, not silently return empty audio."""
        from nv_demo.tts.cosyvoice_provider import CosyVoiceProvider

        sse_with_error = (
            b"event:error\n"
            b'data:{"code":"InvalidParameter","message":"bad instruction"}\n'
            b"\n"
        )
        provider = CosyVoiceProvider(model="cosyvoice-v3-flash", voice="longanyang", api_key="sk-test")
        with patch("nv_demo.tts.cosyvoice_provider.requests.post") as mock_post:
            mock_post.return_value = _FakeResponse(200, sse_with_error)
            with pytest.raises(TTSProviderError, match="InvalidParameter"):
                provider.synthesize("x", request_id="r1")

    def test_no_timestamps_when_disabled(self, fixture_bytes):
        """word_timestamp_enabled=False should yield cues=None even if server
        accidentally sent words (defensive programming)."""
        from nv_demo.tts.cosyvoice_provider import CosyVoiceProvider

        provider = CosyVoiceProvider(
            model="cosyvoice-v3-flash", voice="longanyang", api_key="sk-test",
            word_timestamp_enabled=False,
        )
        with patch("nv_demo.tts.cosyvoice_provider.requests.post") as mock_post:
            mock_post.return_value = _FakeResponse(200, fixture_bytes)
            result = provider.synthesize("x", request_id="r1")
        assert result.cues is None


# ───────────── QwenTTSProvider with mocked dashscope ─────────────

class TestQwenTTSProviderMocked:
    def test_synthesize_returns_padded_audio_no_cues(self):
        """QwenTTS must always return cues=None — provider doesn't expose timestamps."""
        from nv_demo.tts.qwen_tts_provider import QwenTTSProvider
        from nv_demo.tts.audio_utils import wrap_pcm_as_wav

        # Fake a dashscope module with the call() entry point
        fake_dashscope = types.ModuleType("dashscope")
        fake_dashscope.base_http_api_url = ""
        fake_dashscope.MultiModalConversation = MagicMock()
        # Simulate call() returning an object with output.audio.url
        fake_response = MagicMock()
        fake_response.output.audio.url = "http://fake-url/test.wav"
        fake_dashscope.MultiModalConversation.call.return_value = fake_response

        # Fake response body: a tiny WAV that pad_audio will extend
        tiny_wav = wrap_pcm_as_wav(b"\x10\x20" * 1000, sample_rate=24000)

        with patch.dict(sys.modules, {"dashscope": fake_dashscope}):
            with patch("nv_demo.tts.qwen_tts_provider.requests.get") as mock_get:
                mock_get.return_value = MagicMock(content=tiny_wav,
                                                  raise_for_status=MagicMock())
                provider = QwenTTSProvider(
                    model="qwen3-tts-flash", voice="Peter", api_key="sk-test",
                )
                result = provider.synthesize("hello", request_id="r1")

        assert result.cues is None
        assert result.provider_name == "qwen3-tts-flash"
        # Padded to ≥ 20s of audio
        assert len(result.audio_bytes) > 900_000
