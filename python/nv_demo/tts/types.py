# -*- coding: utf-8 -*-
"""跨 UDF 边界的数据类型定义 + PyFlink Schema 工厂。

设计决策：
  - Cue / TTSResult 用 frozen dataclass，pure Python 无 PyFlink 依赖（单测友好）
  - PyFlink Schema 工厂 tts_result_data_type() 用 lazy import，避免本模块被
    pure-Python 脚本 import 时强依赖 PyFlink
  - cues=None 表示 provider 不支持时间戳 / 用户关字幕开关；与空列表 [] 语义不同
  - sample_rate / audio_codec / provider_name 仅诊断用，不进 Flink Schema
    （Schema 字段越多序列化代价越大 + schema 演进风险）
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass(frozen=True)
class VoiceEntry:
    """TTS 音色目录中的单个条目。

    name:        模型侧的音色标识（传给 provider 的 voice 参数）
    description: 人类可读的风格描述（LLM 音色选择的匹配依据）
    tags:        可选标签，辅助匹配
    """
    name: str
    description: str
    tags: List[str] = field(default_factory=list)


@dataclass
class VoiceCatalog:
    """TTS Provider 支持的音色目录。

    provider_name:  Provider 名称（诊断用）
    voices:         该模型支持的所有音色
    default_voice:  fallback 默认音色
    voice_required: 该模型是否必须有 voice 参数
    """
    provider_name: str
    voices: List[VoiceEntry]
    default_voice: str
    voice_required: bool = True

    def get_voice(self, name: str) -> Optional[VoiceEntry]:
        """按名称查找音色（大小写不敏感）。"""
        for v in self.voices:
            if v.name.lower() == name.lower():
                return v
        return None


@dataclass(frozen=True)
class Cue:
    """单条字幕 cue。时间戳基于音频起点（pts=0），单位毫秒。

    M1 句级粒度（一个 Cue = 一句话）；M2 升级字级时同一类型，aggregate 函数变。
    """
    begin_ms: int
    end_ms: int
    text: str


@dataclass(frozen=True)
class TTSResult:
    """TTS provider 的统一输出。Provider 间内部实现差异完全封装。

    audio_bytes:  完整音频字节（WAV / 编码音频，未 pad 静音）
    cues:         字幕 cue 列表；None = provider 不支持 / 字幕功能关闭
    sample_rate:  音频采样率（诊断 + 给 mux 截断逻辑参考）
    audio_codec:  音频 codec 名（诊断；mux 端会 PyAV 重新探测）
    provider_name: 诊断用，便于 log 排错
    text_used:    实际传给 TTS API 的文本（用于 report 和日志，避免二次调用 adjust）
    """
    audio_bytes: bytes
    cues: Optional[List[Cue]]
    sample_rate: int
    audio_codec: str
    provider_name: str
    text_used: str = ""


def tts_result_data_type():
    """构建 PyFlink Table Schema for TTS UDF 返回类型。

    ROW(audio BYTES, cues ARRAY<ROW(begin_ms BIGINT, end_ms BIGINT, text STRING)>)

    - 字段名 'audio' / 'cues' 与下游 col("tts_result").get("audio") 调用对齐
    - cues 字段允许 NULL（PyFlink ARRAY 默认 nullable）→ 退化路径
    - lazy import pyflink：本模块在 pure-Python 单测/脚本里也能 import
    """
    from pyflink.table import DataTypes
    return DataTypes.ROW([
        DataTypes.FIELD("audio", DataTypes.BYTES()),
        DataTypes.FIELD("cues", DataTypes.ARRAY(
            DataTypes.ROW([
                DataTypes.FIELD("begin_ms", DataTypes.BIGINT()),
                DataTypes.FIELD("end_ms",   DataTypes.BIGINT()),
                DataTypes.FIELD("text",     DataTypes.STRING()),
            ])
        )),
    ])
