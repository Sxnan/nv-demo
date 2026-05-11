# -*- coding: utf-8 -*-
"""TTSProvider 抽象基类 + dispatch 工厂。

设计意图：
  - Pure-Python 接口，无 PyFlink 依赖（per-Worker 实例，Beam bundle 内 thread-bound）
  - Prefix-based dispatch（"cosyvoice-*" → CosyVoiceProvider, "qwen3-*" → QwenTTSProvider）
    省去 register decorator + ClassVar 与 ProviderName key 的同步成本
  - make_provider 接收 kwargs 而非 TTSConfig → 避免循环依赖（Phase 2 期间 tts_udf.py
    保持不动；Phase 3 加 from_config helper 时再挂上去）
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

from nv_demo.tts.types import TTSResult

if TYPE_CHECKING:
    from nv_demo.tts.types import VoiceCatalog


class TTSProviderError(Exception):
    """Raised by Provider.synthesize() on retriable failures.

    Caller (UDF wrapper) decides whether to log + return None or re-raise.
    """


class TTSProvider(ABC):
    """Per-Worker TTS provider. Constructed once in UDF.open(), reused per call."""

    # Subclasses set this for diagnostics. Used as TTSResult.provider_name.
    name: ClassVar[str] = "abstract"

    @abstractmethod
    def synthesize(self, text: str, *, request_id: str) -> TTSResult:
        """Block until full audio + cues (if supported) are available.

        request_id is used for log correlation only; not sent to provider.
        Raises TTSProviderError on retriable failures.
        """

    def get_voice_catalog(self) -> "VoiceCatalog":
        """返回该 Provider 支持的音色目录。

        默认返回空目录（voice_required=False），表示该模型不需要 voice 参数
        或音色目录未知。子类应覆写此方法以支持 LLM 音色选择。
        """
        from nv_demo.tts.types import VoiceCatalog
        return VoiceCatalog(
            provider_name=self.name,
            voices=[],
            default_voice="",
            voice_required=False,
        )


def make_provider(*, provider: str, **kwargs) -> TTSProvider:
    """Dispatch on provider name prefix.

    Supported keys (M1):
      - "cosyvoice-v3-flash" / "cosyvoice-v3-plus" → CosyVoiceProvider(model=provider)
      - "qwen3-tts-flash"                          → QwenTTSProvider(model=provider)

    kwargs are forwarded to the concrete Provider __init__. See each Provider
    docstring for accepted parameters.
    """
    # Late import to avoid circular dep (concrete providers import this module
    # for the ABC + Error class).
    if provider.startswith("cosyvoice"):
        from nv_demo.tts.cosyvoice_provider import CosyVoiceProvider
        return CosyVoiceProvider(model=provider, **kwargs)
    if provider.startswith("qwen") and "tts" in provider:
        from nv_demo.tts.qwen_tts_provider import QwenTTSProvider
        return QwenTTSProvider(model=provider, **kwargs)
    raise ValueError(f"unknown provider: {provider!r}")
