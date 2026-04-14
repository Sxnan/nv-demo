# -*- coding: utf-8 -*-
"""TTS语音合成UDF模块"""

import os
import time
from dataclasses import dataclass
from typing import Optional

import dashscope
import requests
from pyflink.table import DataTypes
from pyflink.table.udf import udf


@dataclass
class TTSConfig:
    """
    TTS语音合成配置

    必填参数:
        model: TTS模型名称
        voice: 音色名称

    可选参数:
        api_key: 百炼API密钥（默认从BAILIAN_APIKEY环境变量读取）
        base_url: API服务地址
        language_type: 语言类型，建议与文本语种一致
        instructions: 指令控制，仅配合qwen3-tts-instruct-flash模型使用
        download_timeout: 音频下载超时时间（秒）
        timing_log_path: 耗时日志输出路径
    """
    model: str
    voice: str
    api_key: Optional[str] = None
    base_url: str = "https://dashscope.aliyuncs.com/api/v1"
    language_type: Optional[str] = None
    instructions: Optional[str] = None
    download_timeout: int = 30
    timing_log_path: Optional[str] = None

    def __post_init__(self):
        if self.api_key is None:
            self.api_key = os.getenv("BAILIAN_APIKEY")


def create_synthesize_audio_udf(config: TTSConfig):
    """
    创建TTS语音合成UDF

    Args:
        config: TTS配置对象

    Returns:
        配置好的UDF
    """
    from nv_demo.timing import log_timing as _log_timing

    @udf(result_type=DataTypes.BYTES())
    def synthesize_audio_udf(segment_id, commentary_script):
        """
        调用千问TTS进行语音合成，返回音频字节数据
        """
        if not commentary_script:
            return None

        # 设置API URL
        dashscope.base_http_api_url = config.base_url

        t0 = time.perf_counter()
        try:
            # 构建必填参数
            call_params = {
                "api_key": config.api_key,
                "model": config.model,
                "text": commentary_script,
                "voice": config.voice,
                "stream": False
            }

            # 添加可选参数（仅当有值时才添加）
            if config.language_type is not None:
                call_params["language_type"] = config.language_type
            if config.instructions is not None:
                call_params["instructions"] = config.instructions

            # 调用TTS合成语音
            response = dashscope.MultiModalConversation.call(**call_params)

            # 获取音频URL
            if response.output and response.output.audio:
                audio_url = response.output.audio.url

                # 下载音频数据并返回字节
                audio_response = requests.get(audio_url, timeout=config.download_timeout)
                audio_response.raise_for_status()
                result = audio_response.content

                elapsed = time.perf_counter() - t0
                _log_timing(segment_id, "tts", elapsed, config.timing_log_path or "")
                return result

            return None
        except Exception as e:
            print(f"TTS合成失败: {e}")
            return None

    return synthesize_audio_udf
