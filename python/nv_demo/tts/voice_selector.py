# -*- coding: utf-8 -*-
"""VoiceSelector — 用本地小 LLM 根据风格描述从 VoiceCatalog 中选择最匹配的音色。

设计:
  - 复用 _TextAdjuster 的同一个本地 LLM 实例
  - 输入: style_prompt (自然语言风格描述) + VoiceCatalog
  - 输出: voice_name (在 catalog 中存在的音色名)
  - 用户显式指定 voice 时跳过 LLM 选择
  - LLM 返回不存在的音色时 → fallback 到 default_voice 并警告
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from nv_demo.tts.types import VoiceCatalog

if TYPE_CHECKING:
    from nv_demo.tts_udf import _TextAdjuster


class VoiceSelector:
    """根据风格描述从 VoiceCatalog 中选择最合适的音色。"""

    def __init__(self, adjuster: "_TextAdjuster"):
        self._adjuster = adjuster

    def select(self, style_prompt: str, catalog: VoiceCatalog) -> str:
        """根据风格描述选择音色。

        Args:
            style_prompt: 自然语言风格描述，如 "激情澎湃的解说，适合进球时刻"
            catalog: 当前 TTS 模型的音色目录

        Returns:
            选中的音色名称（一定存在于 catalog.voices 中）
        """
        if not style_prompt or not catalog.voices:
            return catalog.default_voice

        voice_list = "\n".join(
            f"- {v.name}: {v.description}" for v in catalog.voices
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个专业的配音导演。你的任务是根据用户描述的风格，"
                    "从给定的音色列表中选择最合适的一个。"
                    "只输出音色名称（英文或中文，与列表中完全一致），不要输出任何解释或其他内容。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"我需要的风格: {style_prompt}\n\n"
                    f"可选音色:\n{voice_list}\n\n"
                    f"请选择最合适的音色名称:"
                ),
            },
        ]

        result = self._adjuster._generate(messages)
        if result:
            selected = result.strip()
            # 验证返回的音色名是否在目录中
            entry = catalog.get_voice(selected)
            if entry is not None:
                print(
                    f"[VoiceSelector] 风格 '{style_prompt[:40]}...' → "
                    f"音色 '{entry.name}' ({catalog.provider_name})"
                )
                return entry.name

            # LLM 返回了不存在的音色 → 尝试模糊匹配
            selected_lower = selected.lower()
            for v in catalog.voices:
                if v.name.lower() in selected_lower or selected_lower in v.name.lower():
                    print(
                        f"[VoiceSelector] 风格 '{style_prompt[:40]}...' → "
                        f"音色 '{v.name}' (模糊匹配 '{selected}')"
                    )
                    return v.name

            print(
                f"[VoiceSelector] LLM 选择了不存在的音色 '{selected}'，"
                f"使用默认音色 '{catalog.default_voice}'"
            )

        return catalog.default_voice
