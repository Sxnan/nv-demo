# -*- coding: utf-8 -*-
"""CosyVoice REST + SSE Provider 实现。

Phase 1 PoC 验证的事实（cosyvoice_smoke.py 通过）：
  - REST 端点 POST /api/v1/services/audio/tts/SpeechSynthesizer + X-DashScope-SSE: enable
  - 所有参数（model 除外）在 input.{...}，不分 input/parameters
  - 每 SSE chunk 是 mini-WAV，需剥 RIFF 拼 PCM
  - SSE PCM == audio.url 下载 PCM 字节级一致，无需二次下载
  - sentence-end 单事件含整段 words[]，需按标点切分聚合
  - instruction 必须严格格式 "你说话的情感是<情感值>。"（v3-flash 系统音色）
"""

from __future__ import annotations

from typing import Optional

import requests

from nv_demo.tts.audio_utils import wrap_pcm_as_wav
from nv_demo.tts.provider import TTSProvider, TTSProviderError
from nv_demo.tts.sse_parser import (
    aggregate_to_sentence_cues,
    collect_pcm_chunks,
    find_sentence_end,
    parse_sse_stream,
)
from nv_demo.tts.types import TTSResult, VoiceCatalog, VoiceEntry


# ── CosyVoice 系统音色目录 ────────────────────────────────────────────────────
# 注意：CosyVoice 音色列表不完整，仅包含代码中引用过的音色。
# 如需完整列表，请参考 DashScope 官方文档。

_COSYVOICE_VOICES: list[VoiceEntry] = [
    VoiceEntry("longanyang", "龙阳阳，沉稳有力的中年男声，适合新闻播报和纪录片解说",
               ["male", "calm", "professional"]),
]

_COSYVOICE_CATALOG = VoiceCatalog(
    provider_name="cosyvoice",
    voices=_COSYVOICE_VOICES,
    default_voice="longanyang",
    voice_required=True,
)


_SSE_ENDPOINT_PATH = "/services/audio/tts/SpeechSynthesizer"


class CosyVoiceProvider(TTSProvider):
    """CosyVoice synchronous Provider via REST + SSE.

    Construction (per-Worker, in UDF.open()):

        provider = CosyVoiceProvider(
            model="cosyvoice-v3-flash",
            voice="longanyang",
            api_key=os.environ["BAILIAN_APIKEY"],
            instruction="你说话的情感是happy。",
        )

    Each .synthesize(text) blocks ~3-7s for a typical 100-char input.
    """

    name = "cosyvoice"

    def __init__(self, *,
                 model: str = "cosyvoice-v3-flash",
                 voice: str = "longanyang",
                 api_key: str,
                 base_url: str = "https://dashscope.aliyuncs.com/api/v1",
                 word_timestamp_enabled: bool = True,
                 instruction: Optional[str] = None,
                 sample_rate: int = 24000,
                 audio_format: str = "wav",
                 timeout_sec: int = 60,
                 sentence_split: bool = True):
        if not api_key:
            raise ValueError("CosyVoiceProvider requires api_key")
        self._endpoint = f"{base_url.rstrip('/')}{_SSE_ENDPOINT_PATH}"
        self._model = model
        self._voice = voice
        self._api_key = api_key
        self._timestamps = word_timestamp_enabled
        self._instruction = instruction
        self._sample_rate = sample_rate
        self._format = audio_format
        self._timeout = timeout_sec
        self._sentence_split = sentence_split
        # Diagnostic: name reflects the actual model used (so log lines say
        # "cosyvoice-v3-flash" not "cosyvoice")
        self.name = model

    def synthesize(self, text: str, *, request_id: str) -> TTSResult:
        if not text:
            raise ValueError("text must be non-empty")

        # CosyVoice request shape: ALL params under `input` (Phase 1 PoC: putting
        # word_timestamp_enabled under "parameters" silently fails).
        input_payload = {
            "text": text,
            "voice": self._voice,
            "format": self._format,
            "sample_rate": self._sample_rate,
            "word_timestamp_enabled": self._timestamps,
        }
        if self._instruction:
            input_payload["instruction"] = self._instruction

        payload = {"model": self._model, "input": input_payload}
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "X-DashScope-SSE": "enable",
            "Accept": "text/event-stream",
        }

        try:
            resp = requests.post(self._endpoint, json=payload, headers=headers,
                                 stream=True, timeout=self._timeout)
        except requests.RequestException as exc:
            raise TTSProviderError(
                f"cosyvoice request failed (req={request_id}): {exc!r}"
            ) from exc

        with resp:
            if resp.status_code != 200:
                body_excerpt = resp.text[:500]
                raise TTSProviderError(
                    f"cosyvoice HTTP {resp.status_code} (req={request_id}): {body_excerpt}"
                )
            events = list(parse_sse_stream(resp.iter_lines(decode_unicode=False, delimiter=b"\n")))

        # Surface dashscope server-side errors (event="error" + InvalidParameter etc.)
        error_events = [ev for ev in events if ev.event == "error"]
        if error_events:
            err = error_events[0].data
            code = err.get("code", "?") if isinstance(err, dict) else "?"
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            raise TTSProviderError(
                f"cosyvoice server error (req={request_id}, voice={self._voice}, "
                f"instruction={self._instruction!r}): {code} — {msg}"
            )

        # Audio: concat PCM (RIFF headers stripped per chunk), wrap as one WAV
        pcm = collect_pcm_chunks(events)
        if not pcm:
            raise TTSProviderError(
                f"cosyvoice returned no audio (req={request_id}); {len(events)} events"
            )
        wav = wrap_pcm_as_wav(pcm, sample_rate=self._sample_rate)
        # 返回原始音频，不做 pad_audio（padding 和截断由 mux_udf 负责）

        # Cues: only if word_timestamp_enabled was honored AND sentence_split
        # was requested. Otherwise return None to keep mux on audio-only path.
        cues = None
        if self._timestamps and self._sentence_split:
            sentence_end = find_sentence_end(events)
            if sentence_end is not None:
                words, original_text = sentence_end
                cues = aggregate_to_sentence_cues(words, original_text)
                if not cues:
                    # Word data present but aggregation produced nothing —
                    # likely punctuation-free input. Fall back to None so mux
                    # skips subtitle stream rather than emitting one giant cue.
                    cues = None

        return TTSResult(
            audio_bytes=wav,
            cues=cues,
            sample_rate=self._sample_rate,
            audio_codec="pcm_s16le",
            provider_name=self.name,
            text_used=text,
        )

    def get_voice_catalog(self) -> VoiceCatalog:
        return _COSYVOICE_CATALOG
