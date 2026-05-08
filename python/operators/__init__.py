# -*- coding: utf-8 -*-
"""
算子模块

包含各种 Flink UDF 算子。
"""

from operators.tts_udf import TTSConfig, create_synthesize_audio_udf

__all__ = [
    "TTSConfig",
    "create_synthesize_audio_udf",
]
