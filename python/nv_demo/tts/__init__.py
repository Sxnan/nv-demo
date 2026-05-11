# -*- coding: utf-8 -*-
"""TTS Provider 抽象层 — 解耦 TTS 实现细节与 PyFlink UDF 装饰。

模块职责（pure Python，无 PyFlink 依赖，单测可脱离 Flink 跑）：

  types         — Cue / TTSResult dataclass + PyFlink Schema 工厂
  audio_utils   — WAV header 操作（pad 静音 / 剥 RIFF / wrap PCM）
  sse_parser    — dashscope SSE chunk 解析 + 句级 cue 聚合
  provider      — TTSProvider 抽象基类 + make_provider 工厂
  cosyvoice_provider — REST + SSE 实现，CosyVoice v3-flash/v3-plus
  qwen_tts_provider  — dashscope SDK 实现，QwenTTS（cues 永远 None）

切换 provider 仅需改 make_provider(provider="cosyvoice-v3-flash" | "qwen3-tts-flash")，
下游 mux UDF 不感知。
"""

from nv_demo.tts.types import Cue, TTSResult, VoiceCatalog, VoiceEntry, tts_result_data_type
from nv_demo.tts.provider import TTSProvider, TTSProviderError, make_provider

__all__ = [
    "Cue",
    "TTSResult",
    "VoiceCatalog",
    "VoiceEntry",
    "TTSProvider",
    "TTSProviderError",
    "make_provider",
    "tts_result_data_type",
]
