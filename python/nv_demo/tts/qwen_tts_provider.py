# -*- coding: utf-8 -*-
"""QwenTTS Provider — wrap current dashscope.MultiModalConversation.call() flow.

Behavior-equivalent to tts_udf.py:create_synthesize_audio_udf (commit 1fcef6b)
but exposed via TTSProvider interface. Cues are always None (QwenTTS doesn't
return word-level timestamps; see ../research/qwen_tts_vs_cosyvoice.md for the
architectural reason — unsupervised neural codec tokens have no explicit
char-token alignment).

Used for:
  1. Backward compatibility — feature toggle off subtitle path
  2. M2+ fallback — if CosyVoice has issues, swap provider keeps mux unchanged
  3. M2 future: compose with Qwen3-AsrProvider for post-hoc alignment (plan 方案 2)
"""

from __future__ import annotations

import time
from typing import Optional

import requests

from nv_demo.tts.audio_utils import pad_audio
from nv_demo.tts.provider import TTSProvider, TTSProviderError
from nv_demo.tts.types import TTSResult


class QwenTTSProvider(TTSProvider):
    """QwenTTS via dashscope SDK. Synchronous, full-buffer.

    Construction (per-Worker):

        provider = QwenTTSProvider(
            model="qwen3-tts-flash",
            voice="Peter",
            api_key=os.environ["BAILIAN_APIKEY"],
        )

    Returns TTSResult(cues=None) — provider doesn't support timestamps natively.
    """

    name = "qwen-tts"

    def __init__(self, *,
                 model: str = "qwen3-tts-flash",
                 voice: str = "Peter",
                 api_key: str,
                 base_url: str = "https://dashscope.aliyuncs.com/api/v1",
                 language_type: Optional[str] = None,
                 instructions: Optional[str] = None,
                 download_timeout: int = 30):
        if not api_key:
            raise ValueError("QwenTTSProvider requires api_key")
        self._model = model
        self._voice = voice
        self._api_key = api_key
        self._base_url = base_url
        self._language_type = language_type
        # NOTE: QwenTTS uses "instructions" (plural); CosyVoice uses
        # "instruction" (singular). Field names intentionally differ.
        self._instructions = instructions
        self._download_timeout = download_timeout
        self.name = model

    def synthesize(self, text: str, *, request_id: str) -> TTSResult:
        if not text:
            raise ValueError("text must be non-empty")

        # Lazy import — keep this module importable in test contexts that
        # don't have dashscope installed (matches CosyVoiceProvider pattern).
        import dashscope

        # dashscope SDK uses a global base URL — set per-call to be safe under
        # multi-provider configurations sharing one Beam Worker.
        dashscope.base_http_api_url = self._base_url

        call_params = {
            "api_key": self._api_key,
            "model": self._model,
            "text": text,
            "voice": self._voice,
            "stream": False,
        }
        if self._language_type is not None:
            call_params["language_type"] = self._language_type
        if self._instructions is not None:
            call_params["instructions"] = self._instructions

        try:
            response = dashscope.MultiModalConversation.call(**call_params)
        except Exception as exc:
            raise TTSProviderError(
                f"qwen-tts call failed (req={request_id}): {exc!r}"
            ) from exc

        if not (response.output and response.output.audio):
            raise TTSProviderError(
                f"qwen-tts returned no audio (req={request_id})"
            )

        audio_url = response.output.audio.url
        try:
            audio_response = requests.get(audio_url, timeout=self._download_timeout)
            audio_response.raise_for_status()
        except requests.RequestException as exc:
            raise TTSProviderError(
                f"qwen-tts audio download failed (req={request_id}): {exc!r}"
            ) from exc

        # CRITICAL: same RTMP V/A drift fix as CosyVoiceProvider
        audio_bytes = pad_audio(audio_response.content)

        return TTSResult(
            audio_bytes=audio_bytes,
            cues=None,                  # QwenTTS doesn't expose word timestamps
            sample_rate=24000,          # qwen3-tts-flash default; not authoritative
            audio_codec="pcm_s16le",    # documented; pad_audio also auto-detects
            provider_name=self.name,
        )
