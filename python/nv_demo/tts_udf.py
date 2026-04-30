# -*- coding: utf-8 -*-
"""TTS 语音合成 UDF — 薄壳，dispatch 到 nv_demo.tts.Provider。

设计:
  - TTSConfig 是 PyFlink 配置入口；model 字段决定 dispatch 到哪个 Provider
    （cosyvoice-* → CosyVoiceProvider，否则 → QwenTTSProvider）
  - Worker 进程内 lazy 实例化 Provider 并缓存，跨 bundle 复用 socket
  - 暴露两个 UDF：synthesize_audio_udf (-> BYTES) 与 synthesize_cues_udf (-> STRING/JSON)；
    它们共享一个按 (segment_id, script_hash) keyed 的 worker-local LRU 结果缓存，
    所以"音频列 + cues 列"在 PyFlink 优化器把同一行展开成两次 UDF 调用时
    只触发一次 TTS provider.synthesize() —— 第二次命中缓存
  - 关字幕(enable_subtitle=False) 或 provider 不返回 cues → cues UDF 返回 ""

下游 mux UDF 通过 cues_json="" 检测是否启用字幕轨/烧录，零耦合。
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

import pyflink.dataframe as pf

from nv_demo.tts import TTSProvider, TTSProviderError, TTSResult, make_provider


@dataclass
class TTSConfig:
    """TTS 语音合成配置。

    必填:
        model:  TTS 模型名（前缀决定 dispatch 到哪个 Provider）
        voice:  音色

    可选:
        api_key:               百炼 API 密钥（默认从 BAILIAN_APIKEY 读）
        base_url:              dashscope API base URL
        enable_subtitle:       是否回传字幕 cues（默认 True；False 时 cues 永远 None）
        word_timestamp_enabled: CosyVoice SSE 字级时间戳开关（默认 True；仅 cosyvoice 系列生效）
        instruction:           CosyVoice 情感/方言指令
        language_type:         QwenTTS 兼容字段
        instructions:          QwenTTS 兼容字段（注意复数）
        download_timeout:      QwenTTS audio.url 下载超时
        timing_log_path:       耗时日志输出路径
    """

    model: str
    voice: str
    api_key: Optional[str] = None
    base_url: str = "https://dashscope.aliyuncs.com/api/v1"
    enable_subtitle: bool = True
    word_timestamp_enabled: bool = True
    instruction: Optional[str] = None
    language_type: Optional[str] = None
    instructions: Optional[str] = None
    download_timeout: int = 30
    timing_log_path: Optional[str] = None

    def __post_init__(self):
        if self.api_key is None:
            self.api_key = os.getenv("BAILIAN_APIKEY")


# ---------------------------------------------------------------------------
# Provider build + per-worker cache
# ---------------------------------------------------------------------------

def _build_provider(config: TTSConfig) -> TTSProvider:
    """Translate TTSConfig → make_provider() kwargs.

    CosyVoice family ignores QwenTTS-only fields and vice versa; each
    Provider __init__ filters its own kwargs.
    """
    if config.model.startswith("cosyvoice"):
        return make_provider(
            provider=config.model,
            voice=config.voice,
            api_key=config.api_key,
            base_url=config.base_url,
            word_timestamp_enabled=config.word_timestamp_enabled,
            instruction=config.instruction,
        )
    return make_provider(
        provider=config.model,
        voice=config.voice,
        api_key=config.api_key,
        base_url=config.base_url,
        language_type=config.language_type,
        instructions=config.instructions,
        download_timeout=config.download_timeout,
    )


_PROVIDER_CACHE: dict[int, TTSProvider] = {}


def _get_provider(config: TTSConfig) -> TTSProvider:
    key = id(config)
    cached = _PROVIDER_CACHE.get(key)
    if cached is None:
        cached = _build_provider(config)
        _PROVIDER_CACHE[key] = cached
    return cached


# ---------------------------------------------------------------------------
# Per-row result cache (so audio + cues UDFs don't double-call provider)
# ---------------------------------------------------------------------------

_RESULT_CACHE: "OrderedDict[str, TTSResult]" = OrderedDict()
_RESULT_CACHE_MAX = 64


def _result_key(segment_id, commentary_script: str) -> str:
    h = hashlib.md5(commentary_script.encode("utf-8")).hexdigest()
    return f"{segment_id}:{h}"


def _call_or_get_cached(
    config: TTSConfig,
    segment_id,
    commentary_script: str,
) -> Optional[TTSResult]:
    """Return TTSResult for (segment_id, script). Caches across UDFs in same worker.

    None on provider error or empty input.
    """
    if not commentary_script:
        return None

    key = _result_key(segment_id, commentary_script)
    cached = _RESULT_CACHE.get(key)
    if cached is not None:
        _RESULT_CACHE.move_to_end(key)
        return cached

    try:
        provider = _get_provider(config)
        result = provider.synthesize(commentary_script, request_id=str(segment_id))
    except TTSProviderError as exc:
        print(f"[tts_udf] provider error (seg={segment_id}, model={config.model}): {exc}")
        return None
    except Exception as exc:  # noqa: BLE001 — defensive on UDF boundary
        print(f"[tts_udf] unexpected error (seg={segment_id}, model={config.model}): {exc!r}")
        return None

    _RESULT_CACHE[key] = result
    if len(_RESULT_CACHE) > _RESULT_CACHE_MAX:
        _RESULT_CACHE.popitem(last=False)
    return result


def _serialize_cues(result: TTSResult, enable_subtitle: bool) -> str:
    """Serialize cues to a compact JSON string for cross-UDF transport.

    Returns "" when subtitles disabled, provider returned no cues, or empty list.
    """
    if not enable_subtitle or not result.cues:
        return ""
    return json.dumps(
        [{"begin_ms": c.begin_ms, "end_ms": c.end_ms, "text": c.text} for c in result.cues],
        ensure_ascii=False,
        separators=(",", ":"),
    )


# ---------------------------------------------------------------------------
# Public UDF builders
# ---------------------------------------------------------------------------

def create_synthesize_audio_udf(config: TTSConfig):
    """Build the audio-bytes UDF (compatible with master's signature)."""
    from nv_demo.timing import log_timing as _log_timing

    @pf.udf(return_dtype=pf.DataType.binary())
    def synthesize_audio_udf(segment_id, commentary_script):
        if not commentary_script:
            return None

        t0 = time.perf_counter()
        result = _call_or_get_cached(config, segment_id, commentary_script)
        elapsed = time.perf_counter() - t0
        if result is None:
            return None
        _log_timing(segment_id, "tts", elapsed, config.timing_log_path or "")
        return result.audio_bytes

    return synthesize_audio_udf


def create_synthesize_cues_udf(config: TTSConfig):
    """Build the cues-JSON UDF. Returns "" when subtitles disabled or unavailable.

    Designed to be invoked alongside synthesize_audio_udf on the same row;
    the underlying provider is called only once per row thanks to the result
    cache keyed on (segment_id, script_hash).
    """

    @pf.udf(return_dtype=pf.DataType.string())
    def synthesize_cues_udf(segment_id, commentary_script):
        if not commentary_script:
            return ""
        result = _call_or_get_cached(config, segment_id, commentary_script)
        if result is None:
            return ""
        return _serialize_cues(result, config.enable_subtitle)

    return synthesize_cues_udf
