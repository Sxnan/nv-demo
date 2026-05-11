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

from nv_demo.tts.provider import TTSProvider, TTSProviderError
from nv_demo.tts.types import TTSResult, VoiceCatalog, VoiceEntry


# ── Qwen-TTS 系统音色目录（来源：官方文档"支持的系统音色"章节） ─────────────────
# description 字段用于 LLM 音色选择的语义匹配。

_QWEN_TTS_VOICES: list[VoiceEntry] = [
    VoiceEntry("Cherry", "阳光积极、亲切自然的小姐姐音色（女性）", ["female", "warm", "friendly"]),
    VoiceEntry("Serena", "温柔小姐姐音色（女性）", ["female", "gentle", "soft"]),
    VoiceEntry("Ethan", "标准普通话，阳光、温暖、活力、朝气的男声（男性）", ["male", "sunny", "energetic"]),
    VoiceEntry("Chelsie", "二次元虚拟女友风格（女性）", ["female", "anime", "cute"]),
    VoiceEntry("Momo", "撒娇搞怪、逗你开心的萝莉音色（女性）", ["female", "playful", "cute"]),
    VoiceEntry("Vivian", "拽拽的、可爱的小暴躁风格（女性）", ["female", "sassy", "cute"]),
    VoiceEntry("Moon", "率性帅气的男声（男性）", ["male", "cool", "handsome"]),
    VoiceEntry("Maia", "知性与温柔碰撞的女声（女性）", ["female", "intellectual", "gentle"]),
    VoiceEntry("Kai", "耳朵SPA般的舒适男声（男性）", ["male", "soothing", "comfortable"]),
    VoiceEntry("Nofish", "不会翘舌音的设计师男声（男性）", ["male", "casual", "quirky"]),
    VoiceEntry("Bella", "喝酒不打醉拳的小萝莉（女性）", ["female", "child", "cute"]),
    VoiceEntry("Jennifer", "品牌级、电影质感般美语女声（女性）", ["female", "professional", "american"]),
    VoiceEntry("Ryan", "节奏拉满、戏感炸裂、真实与张力共舞的男声（男性）", ["male", "dramatic", "expressive"]),
    VoiceEntry("Katerina", "御姐音色，韵律回味十足（女性）", ["female", "mature", "elegant"]),
    VoiceEntry("Aiden", "精通厨艺的美语大男孩（男性）", ["male", "american", "friendly"]),
    VoiceEntry("Eldric Sage", "沉稳睿智的老者，沧桑如松却心明如镜（男性）", ["male", "wise", "elderly"]),
    VoiceEntry("Mia", "温顺如春水、乖巧如初雪的小妹（女性）", ["female", "obedient", "gentle"]),
    VoiceEntry("Mochi", "聪明伶俐的小大人，童真未泯却早慧如禅（男性）", ["male", "child", "smart"]),
    VoiceEntry("Bellona", "声音洪亮、吐字清晰、热血沸腾的江湖女侠（女性）", ["female", "heroic", "loud"]),
    VoiceEntry("Vincent", "独特沙哑烟嗓，一开口便道尽千军万马与江湖豪情（男性）", ["male", "raspy", "heroic"]),
    VoiceEntry("Bunny", "萌属性爆棚的小萝莉（女性）", ["female", "child", "moe"]),
    VoiceEntry("Neil", "平直语调、字正腔圆、最专业的新闻主持人（男性）", ["male", "news", "professional"]),
    VoiceEntry("Elias", "严谨叙事，将复杂知识转化为可消化认知模块的讲师（女性）", ["female", "educational", "clear"]),
    VoiceEntry("Arthur", "被岁月和旱烟浸泡过的质朴嗓音，不疾不徐（男性）", ["male", "rustic", "storyteller"]),
    VoiceEntry("Nini", "糯米糍一样又软又黏的嗓音，甜美的邻家妹妹（女性）", ["female", "sweet", "cute"]),
    VoiceEntry("Seren", "温和舒缓的声线，助眠风格（女性）", ["female", "sleep", "soothing"]),
    VoiceEntry("Pip", "调皮捣蛋却充满童真的小孩（男性）", ["male", "child", "naughty"]),
    VoiceEntry("Stella", "甜到迷糊的少女音，喊口号时充满爱与正义（女性）", ["female", "anime", "heroic"]),
    VoiceEntry("Radio Gol", "足球诗人！激情澎湃的足球解说员（男性）", ["male", "sports", "passionate", "football"]),
    VoiceEntry("Jada", "风风火火的沪上阿姐，上海话风格（女性）", ["female", "shanghai", "dialect"]),
    VoiceEntry("Dylan", "北京胡同里长大的少年，北京话风格（男性）", ["male", "beijing", "dialect"]),
    VoiceEntry("Li", "耐心的瑜伽老师，南京话风格（男性）", ["male", "nanjing", "dialect", "calm"]),
    VoiceEntry("Marcus", "面宽话短、心实声沉的老陕味道，陕西话风格（男性）", ["male", "shaanxi", "dialect"]),
    VoiceEntry("Roy", "诙谐直爽、市井活泼的台湾哥仔，闽南语风格（男性）", ["male", "taiwan", "dialect"]),
    VoiceEntry("Peter", "天津相声，专业捧哏，天津话风格（男性）", ["male", "tianjin", "dialect", "comedy"]),
    VoiceEntry("Sunny", "甜到你心里的川妹子，四川话风格（女性）", ["female", "sichuan", "dialect", "sweet"]),
    VoiceEntry("Eric", "跳脱市井的四川成都男子，四川话风格（男性）", ["male", "sichuan", "dialect"]),
    VoiceEntry("Rocky", "幽默风趣的粤语阿强（男性）", ["male", "cantonese", "dialect", "humorous"]),
    VoiceEntry("Kiki", "甜美的港妹闺蜜，粤语风格（女性）", ["female", "cantonese", "dialect", "sweet"]),
    VoiceEntry("Bodega", "热情的西班牙大叔（男性）", ["male", "spanish", "passionate"]),
    VoiceEntry("Sonrisa", "热情开朗的拉美大姐（女性）", ["female", "latin", "passionate"]),
    VoiceEntry("Alek", "战斗民族的冷与暖，俄罗斯风格男声（男性）", ["male", "russian", "warm"]),
    VoiceEntry("Dolce", "慵懒的意大利大叔（男性）", ["male", "italian", "lazy"]),
    VoiceEntry("Sohee", "温柔开朗、情绪丰富的韩国欧尼（女性）", ["female", "korean", "warm"]),
    VoiceEntry("Ono Anna", "鬼灵精怪的青梅竹马，日本风格（女性）", ["female", "japanese", "playful"]),
    VoiceEntry("Lenn", "理性是底色、叛逆藏在细节里的德国青年（男性）", ["male", "german", "rebellious"]),
    VoiceEntry("Emilien", "浪漫的法国大哥哥（男性）", ["male", "french", "romantic"]),
    VoiceEntry("Andre", "声音磁性、自然舒服、沉稳男生（男性）", ["male", "magnetic", "calm"]),
]


_QWEN_TTS_CATALOG = VoiceCatalog(
    provider_name="qwen-tts",
    voices=_QWEN_TTS_VOICES,
    default_voice="Peter",
    voice_required=True,
)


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

        # 返回原始音频，不做 pad_audio（padding 和截断由 mux_udf 负责）
        return TTSResult(
            audio_bytes=audio_response.content,
            cues=None,                  # QwenTTS doesn't expose word timestamps
            sample_rate=24000,          # qwen3-tts-flash default; not authoritative
            audio_codec="pcm_s16le",    # documented
            provider_name=self.name,
            text_used=text,
        )

    def get_voice_catalog(self) -> VoiceCatalog:
        return _QWEN_TTS_CATALOG
