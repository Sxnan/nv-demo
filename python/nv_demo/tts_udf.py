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

文本调整 + 时长控制（可选）:
  - 启用条件: enable_text_adjust=True 且 target_duration 不为 None
  - 文本调整: 使用本地 LLM（vLLM / transformers）精简解说词以匹配目标时长
  - 负反馈控制: 基于历史合成结果动态校准字数-时长比例
  - 各步骤耗时通过 log_timing 写入 JSONL（stage: tts_text_adjust / tts_synthesize /
    tts_audio_process / tts_total）

音频截断/拼接/静音填充已移至 mux_udf 负责，本算子仅返回 TTS 原始音频。

下游 mux UDF 通过 cues_json="" 检测是否启用字幕轨/烧录，零耦合。
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
import wave
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Optional

import torch
import pyflink.dataframe as pf

from nv_demo.tts import TTSProvider, TTSProviderError, TTSResult, make_provider


# ── WAV 工具函数 ──────────────────────────────────────────────────────────────

_WAV_HEADER_SIZE = 44


# Silent-WAV path padding — adaptive to real cosyvoice synth latency.
#
# Without padding, segments with empty/failed commentary return silent WAV
# in ~0.2-0.5s while real cosyvoice synthesis takes 3-5s. Inter-segment
# tts_end gap variance becomes ~17s — a slow→fast pair produces a 14s+ gap
# downstream at sink, which exceeds player buffer (≈9s) → "画面跳几秒".
#
# We pad the silent path to the rolling average of recent successful TTS
# synthesize times — collapses the bimodal into a single peak. Adaptive
# because cosyvoice latency drifts across hours/days (service load, voice
# changes, text length): a hard-coded constant would mis-target.
#
# Override via env NV_TTS_SILENT_PADDING_SEC for tests/debug (forces fixed
# value, ignores rolling avg). Set to 0 to disable padding entirely.
_TTS_SILENT_PADDING_SEED_SEC = 3.0  # used before first sample arrives
_TTS_SILENT_PADDING_WINDOW = 20  # rolling window size
_TTS_SILENT_PADDING_OVERRIDE_RAW = os.getenv("NV_TTS_SILENT_PADDING_SEC")
_TTS_SILENT_PADDING_OVERRIDE = (
    float(_TTS_SILENT_PADDING_OVERRIDE_RAW)
    if _TTS_SILENT_PADDING_OVERRIDE_RAW is not None
    else None
)
_RECENT_TTS_SYNTH_TIMES: deque = deque(maxlen=_TTS_SILENT_PADDING_WINDOW)


def _record_tts_synth_time(elapsed_s: float) -> None:
    """Record a successful TTS synthesize call's elapsed wallclock time.

    Used to drive adaptive silent-path padding. CPython deque.append is
    GIL-atomic, so this is safe without explicit locking even across the
    multiple beam-worker threads that may share this module's process.
    """
    if elapsed_s > 0:
        _RECENT_TTS_SYNTH_TIMES.append(elapsed_s)


def _current_silent_padding_sec() -> float:
    """Decide silent-path padding for the next _silent_wav() call.

    Returns rolling avg of last N=_TTS_SILENT_PADDING_WINDOW successful TTS
    synth times, or the seed default if no samples yet. Env override
    (NV_TTS_SILENT_PADDING_SEC) wins if set — useful for tests and for
    forcing a fixed value during debugging.
    """
    if _TTS_SILENT_PADDING_OVERRIDE is not None:
        return _TTS_SILENT_PADDING_OVERRIDE
    if not _RECENT_TTS_SYNTH_TIMES:
        return _TTS_SILENT_PADDING_SEED_SEC
    # Snapshot to avoid len()=0 race after iter starts; deque-iter+sum is fine
    # but we want both seen in one moment.
    snapshot = tuple(_RECENT_TTS_SYNTH_TIMES)
    if not snapshot:
        return _TTS_SILENT_PADDING_SEED_SEC
    return sum(snapshot) / len(snapshot)


def _silent_wav() -> bytes:
    """Return a 0-frame WAV; mux pads it to video duration.

    Without this, empty/failed commentary segments would return None and the
    mux UDF's `audio_bytes is None` guard would drop the whole segment from
    the sink → visible 10s blank in the output.

    Sleeps for `_current_silent_padding_sec()` before returning, to match
    the latency of a real cosyvoice synth call. Collapses bimodal TTS time
    distribution into a single peak, smoothing inter-segment gap variance
    downstream at sink.
    """
    pad_s = _current_silent_padding_sec()
    if pad_s > 0:
        time.sleep(pad_s)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"")
    return buf.getvalue()


def _wav_duration(audio_bytes: bytes) -> float:
    """从 WAV 字节计算时长（秒）。"""
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            rate, ch, sw = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
            if rate > 0 and ch > 0 and sw > 0:
                return max(0.0, (len(audio_bytes) - _WAV_HEADER_SIZE) / (rate * ch * sw))
    except Exception:
        pass
    return 0.0


# ── 负反馈时长控制器 ──────────────────────────────────────────────────────────

_DEFAULT_CPS = 3.5


@dataclass
class _DurationRecord:
    char_count: int
    actual_duration: float


class _DurationController:
    """负反馈时长控制器 — 动态校准文本字数与音频时长的关系。"""

    def __init__(
        self,
        target_duration: float,
        chars_per_second: float = _DEFAULT_CPS,
        window_size: int = 10,
        decay: float = 0.8,
        min_duration: float = 3.0,
        max_duration: float = 20.0,
    ) -> None:
        self.target_duration = target_duration
        self.initial_cps = chars_per_second
        self.window_size = window_size
        self.decay = decay
        self.min_duration = min_duration
        self.max_duration = max_duration
        self._history: deque[_DurationRecord] = deque()
        self._cumulative_error: float = 0.0

    @property
    def cumulative_error(self) -> float:
        return self._cumulative_error

    @property
    def estimated_cps(self) -> float:
        if not self._history:
            return self.initial_cps
        total_chars = sum(r.char_count for r in self._history)
        total_duration = sum(r.actual_duration for r in self._history)
        if total_duration < 0.01:
            return self.initial_cps
        return total_chars / total_duration

    def calculate_target_chars(self) -> int:
        compensated = self.target_duration - self._cumulative_error
        compensated = max(self.min_duration, min(self.max_duration, compensated))
        return max(1, int(compensated * self.estimated_cps))

    def record(self, char_count: int, actual_duration: float) -> None:
        self._history.append(_DurationRecord(char_count, actual_duration))
        while len(self._history) > self.window_size:
            self._history.popleft()
        round_error = actual_duration - self.target_duration
        self._cumulative_error = self._cumulative_error * self.decay + round_error


# ── 后端选择枚举 ──────────────────────────────────────────────────────────────

class BackendPreference:
    AUTO = "auto"
    GPU = "gpu"
    VLLM_CPU = "vllm-cpu"
    TRANSFORMERS_CPU = "transformers-cpu"
    _VALID = {AUTO, GPU, VLLM_CPU, TRANSFORMERS_CPU}

    @classmethod
    def validate(cls, value: str) -> str:
        v = value.lower().strip()
        if v not in cls._VALID:
            raise ValueError(
                f"无效的后端选择: {value!r}。可选值: {', '.join(sorted(cls._VALID))}"
            )
        return v


# ── 文本调整器 ────────────────────────────────────────────────────────────────

class _TextAdjuster:
    """基于本地 LLM 的文本精简器。仅做精简、不做扩写。"""

    def __init__(
        self,
        model: str,
        gpu_memory_utilization: float = 0.4,
        max_model_len: int = 2048,
        max_new_tokens: int = 1024,
        backend: str = BackendPreference.AUTO,
        model_path: Optional[str] = None,
    ) -> None:
        self.model_name = model
        self.max_new_tokens = max_new_tokens
        self._backend: str = "unknown"
        self._preference = BackendPreference.validate(backend)

        resolved_path = self._resolve_model_path(model_path) if model_path else None
        model_source = resolved_path or model

        if self._preference == BackendPreference.GPU:
            self._init_vllm_gpu(model_source, gpu_memory_utilization, max_model_len)
        elif self._preference == BackendPreference.VLLM_CPU:
            self._init_vllm_cpu(model_source, max_model_len)
        elif self._preference == BackendPreference.TRANSFORMERS_CPU:
            self._init_transformers_cpu(model_source)
        else:
            if torch.cuda.is_available():
                self._backend = self._try_init_vllm_gpu(
                    model_source, gpu_memory_utilization, max_model_len,
                )
            if self._backend == "unknown":
                self._backend = self._try_init_vllm_cpu(model_source, max_model_len)
            if self._backend == "unknown":
                self._init_transformers_cpu(model_source)

    @staticmethod
    def _resolve_model_path(path: str) -> str:
        import tarfile, tempfile, zipfile
        path = os.path.expanduser(path)
        if os.path.isdir(path):
            return path
        if not os.path.isfile(path):
            raise FileNotFoundError(f"模型路径不存在: {path}")
        if path.endswith(".tar.gz") or path.endswith(".tgz"):
            d = tempfile.mkdtemp(prefix="nv_model_")
            print(f"[_TextAdjuster] 解压模型: {path} → {d}")
            with tarfile.open(path, "r:gz") as t:
                t.extractall(path=d)
            return d
        if path.endswith(".zip"):
            d = tempfile.mkdtemp(prefix="nv_model_")
            print(f"[_TextAdjuster] 解压模型: {path} → {d}")
            with zipfile.ZipFile(path, "r") as z:
                z.extractall(path=d)
            return d
        raise ValueError(f"不支持的模型文件格式: {path}。支持目录、.tar.gz、.tgz、.zip")

    def _init_vllm_gpu(self, model: str, gmu: float, mml: int) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("后端选择为 'gpu' 但当前环境无 CUDA 设备。")
        backend = self._try_init_vllm_gpu(model, gmu, mml)
        if backend == "unknown":
            raise RuntimeError("vLLM GPU 初始化失败。")
        self._backend = backend

    def _try_init_vllm_gpu(self, model: str, gmu: float, mml: int) -> str:
        try:
            import os
            os.environ.setdefault("VLLM_USE_V1", "0")
            from vllm import LLM, SamplingParams
            self._llm = LLM(model=model, trust_remote_code=True, max_model_len=mml,
                            gpu_memory_utilization=gmu, dtype="float16")
            self._sampling_params = SamplingParams(
                temperature=0.7, top_p=0.9, max_tokens=self.max_new_tokens,
                repetition_penalty=1.1,
            )
            print(f"[_TextAdjuster] 使用 vllm-gpu 后端: {model}")
            return "vllm-gpu"
        except Exception as e:
            print(f"[_TextAdjuster] vLLM GPU 初始化失败: {e}")
            return "unknown"

    def _init_vllm_cpu(self, model: str, mml: int) -> None:
        backend = self._try_init_vllm_cpu(model, mml)
        if backend == "unknown":
            raise RuntimeError("vLLM CPU 初始化失败。Intel CPU 请安装 intel-extension-for-pytorch")
        self._backend = backend

    def _try_init_vllm_cpu(self, model: str, mml: int) -> str:
        import os
        _orig_device = os.environ.get("VLLM_TARGET_DEVICE")
        os.environ["VLLM_TARGET_DEVICE"] = "cpu"
        try:
            from vllm import LLM, SamplingParams
            self._llm = LLM(model=model, trust_remote_code=True, max_model_len=mml,
                            dtype="float32")
            self._sampling_params = SamplingParams(
                temperature=0.7, top_p=0.9, max_tokens=self.max_new_tokens,
                repetition_penalty=1.1,
            )
            print(f"[_TextAdjuster] 使用 vllm-cpu 后端: {model}")
            return "vllm-cpu"
        except Exception as e:
            print(f"[_TextAdjuster] vLLM CPU 初始化失败: {e}")
            return "unknown"
        finally:
            if _orig_device is not None:
                os.environ["VLLM_TARGET_DEVICE"] = _orig_device
            else:
                os.environ.pop("VLLM_TARGET_DEVICE", None)

    def _init_transformers_cpu(self, model: str) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            model, trust_remote_code=True, torch_dtype=torch.float32,
        ).to("cpu")
        self._model.eval()
        self._backend = "transformers-cpu"
        print(f"[_TextAdjuster] 使用 transformers-cpu 后端: {model}")

    def adjust(self, text: str, target_chars: int, style_prompt: str = "") -> str:
        original_chars = len(text)

        # 无风格要求且字数不超 → 跳过（纯精简场景的优化）
        if not style_prompt:
            if original_chars <= target_chars:
                return text
            ratio = target_chars / max(original_chars, 1)
            if ratio >= 0.85:
                return text

        # 构建指令
        if original_chars > target_chars:
            # 需要精简
            instruction = (
                f"请将以下解说词精简至约{target_chars}字。"
                f"精简方式：删除冗余句子和修饰词，合并重复表达。"
                f"严格禁止：篡改原文中的事实（比分、时间、人名、事件等），"
                f"不得编造原文中不存在的信息。"
            )
            if style_prompt:
                instruction += f" 风格要求: {style_prompt}。"
            instruction += " 只输出精简后的文本，不要输出解释或其他内容。"
            system_prompt = (
                "你是一个专业的体育解说词编辑。你的任务是精简文本，"
                "通过删除冗余词句来缩短篇幅，绝不改写原文中的事实信息。"
                "原文中的比分、时间、人名、事件必须原样保留，不得编造任何新内容。"
            )
        elif style_prompt:
            # 不需要精简但有风格要求 → 仅做风格改写，保持字数大致不变
            instruction = (
                f"请将以下解说词改写为{style_prompt}的风格。"
                f"保持原文的事实信息不变（比分、时间、人名、事件等），"
                f"仅调整表达方式和用词以匹配目标风格。"
                f"字数尽量与原文接近，不要大幅增减。"
                f" 只输出改写后的文本，不要输出解释或其他内容。"
            )
            system_prompt = (
                "你是一个专业的体育解说词编辑。你的任务是按指定风格改写解说词，"
                "仅调整表达方式和用词，绝不改写原文中的事实信息。"
                "原文中的比分、时间、人名、事件必须原样保留，不得编造任何新内容。"
            )
        else:
            return text

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"{instruction}\n\n原文:\n{text}"},
        ]
        adjusted = self._generate(messages)
        return adjusted if adjusted else text

    def _generate(self, messages: list[dict]) -> Optional[str]:
        if self._backend.startswith("vllm"):
            return self._generate_vllm(messages)
        return self._generate_transformers(messages)

    def _generate_vllm(self, messages: list[dict]) -> Optional[str]:
        try:
            prompt = self._llm.get_tokenizer().apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            outputs = self._llm.generate([prompt], self._sampling_params, use_tqdm=False)
            if outputs and outputs[0].outputs:
                return outputs[0].outputs[0].text.strip()
            return None
        except Exception as e:
            import traceback
            print(f"[_TextAdjuster] vLLM 生成失败: {e}")
            traceback.print_exc()
            return None

    def _generate_transformers(self, messages: list[dict]) -> Optional[str]:
        try:
            text_input = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            inputs = self._tokenizer(text_input, return_tensors="pt").to(self._model.device)
            with torch.no_grad():
                outputs = self._model.generate(
                    **inputs, max_new_tokens=self.max_new_tokens, do_sample=True,
                    temperature=0.7, top_p=0.9, repetition_penalty=1.1,
                )
            generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
            result = self._tokenizer.decode(generated_ids, skip_special_tokens=True)
            return result.strip() if result else None
        except Exception:
            return None


# ── 配置类 ────────────────────────────────────────────────────────────────────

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

    文本调整（可选）:
        adjust_model:          文本调整用的 LLM 模型名称（HuggingFace 模型 ID）
        adjust_model_path:     本地模型路径（目录或 .tar.gz/.zip 压缩包）
        enable_text_adjust:    是否启用文本调整和负反馈机制（默认 True）
        adjust_style:          解说风格描述，传入 LLM 精简 prompt
        target_duration:       目标音频时长（秒），None 表示不控制时长
        chars_per_second:      初始字/秒估算值
        adjust_gpu_memory:     vLLM GPU 显存占用比例
        adjust_max_model_len:  vLLM 最大上下文长度
        adjust_backend:        推理后端选择 ("auto"/"gpu"/"vllm-cpu"/"transformers-cpu")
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

    # 文本调整参数
    adjust_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    adjust_model_path: Optional[str] = None
    enable_text_adjust: bool = True
    adjust_style: str = ""
    target_duration: Optional[float] = None
    chars_per_second: float = _DEFAULT_CPS
    adjust_gpu_memory: float = 0.4
    adjust_max_model_len: int = 2048
    adjust_backend: str = BackendPreference.AUTO

    def __post_init__(self):
        if self.api_key is None:
            self.api_key = os.getenv("BAILIAN_APIKEY")


# ---------------------------------------------------------------------------
# Provider build + per-worker cache
# ---------------------------------------------------------------------------

def _build_provider(config: TTSConfig) -> TTSProvider:
    """Translate TTSConfig → make_provider() kwargs.

    如果用户未显式指定 voice 且配置了风格描述（adjust_style），
    则通过 VoiceSelector 从 Provider 的 VoiceCatalog 中自动选择音色。
    """
    # 音色选择：用户未指定 voice + 有风格描述 → LLM 选择
    if not config.voice and config.adjust_style:
        _resolve_voice_from_style(config)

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


def _resolve_voice_from_style(config: TTSConfig) -> None:
    """根据风格描述自动选择音色，直接修改 config.voice。

    流程:
        1. 构建临时 Provider（用默认 voice）获取 VoiceCatalog
        2. 用 _TextAdjuster 的 LLM 做 VoiceSelector.select()
        3. 将选中的 voice 写入 config.voice
    """
    from nv_demo.tts.voice_selector import VoiceSelector

    # 构建临时 Provider 获取 VoiceCatalog
    temp_provider = make_provider(
        provider=config.model,
        voice="",  # 临时值，只为了获取 catalog
        api_key=config.api_key,
        base_url=config.base_url,
    )
    catalog = temp_provider.get_voice_catalog()

    if not catalog.voices:
        if catalog.voice_required:
            print(
                f"[VoiceSelector] 模型 '{config.model}' 需要 voice 参数但无音色目录可用，"
                f"请通过 NV_TTS_VOICE 环境变量或 --tts-voice 参数显式指定音色。"
            )
            config.voice = catalog.default_voice
        return

    # 复用文本调整的 LLM 做音色选择
    adjuster = _get_adjuster(config)
    if adjuster is None:
        # 文本调整未启用，但仍需要 LLM 做音色选择
        # 创建一个最小化的 _TextAdjuster（仅用于推理）
        adjuster = _TextAdjuster(
            model=config.adjust_model,
            gpu_memory_utilization=config.adjust_gpu_memory,
            max_model_len=config.adjust_max_model_len,
            backend=config.adjust_backend,
            model_path=config.adjust_model_path,
        )
        # 缓存起来供后续文本调整也使用
        _adjuster_cache[id(config)] = adjuster

    selector = VoiceSelector(adjuster)
    selected_voice = selector.select(config.adjust_style, catalog)
    config.voice = selected_voice


_PROVIDER_CACHE: dict[int, TTSProvider] = {}


def _get_provider(config: TTSConfig) -> TTSProvider:
    key = id(config)
    cached = _PROVIDER_CACHE.get(key)
    if cached is None:
        cached = _build_provider(config)
        _PROVIDER_CACHE[key] = cached
    return cached


# ---------------------------------------------------------------------------
# Text adjuster + duration controller (per-worker, lazy init)
# ---------------------------------------------------------------------------

_adjuster_cache: dict[int, _TextAdjuster] = {}
_controller_cache: dict[int, _DurationController] = {}


def _get_adjuster(config: TTSConfig) -> Optional[_TextAdjuster]:
    if not config.enable_text_adjust or config.target_duration is None:
        return None
    key = id(config)
    if key not in _adjuster_cache:
        _adjuster_cache[key] = _TextAdjuster(
            model=config.adjust_model,
            gpu_memory_utilization=config.adjust_gpu_memory,
            max_model_len=config.adjust_max_model_len,
            backend=config.adjust_backend,
            model_path=config.adjust_model_path,
        )
    return _adjuster_cache[key]


def _get_controller(config: TTSConfig) -> Optional[_DurationController]:
    if not config.enable_text_adjust or config.target_duration is None:
        return None
    key = id(config)
    if key not in _controller_cache:
        _controller_cache[key] = _DurationController(
            target_duration=config.target_duration,
            chars_per_second=config.chars_per_second,
        )
    return _controller_cache[key]


# ---------------------------------------------------------------------------
# Per-row result cache (so audio + cues UDFs don't double-call provider)
# ---------------------------------------------------------------------------

_RESULT_CACHE: "OrderedDict[str, TTSResult]" = OrderedDict()
_RESULT_CACHE_MAX = 64

# TTS 错误日志 — 记录 TTSProviderError 的详细信息，供 UDF 写入 timing 日志
# key: segment_id, value: dict with error details
_TTS_ERROR_LOG: dict[str, dict] = {}


def _result_key(segment_id, commentary_script: str) -> str:
    h = hashlib.md5(commentary_script.encode("utf-8")).hexdigest()
    return f"{segment_id}:{h}"


def _call_or_get_cached(
    config: TTSConfig,
    segment_id,
    commentary_script: str,
) -> Optional[TTSResult]:
    """Return TTSResult for (segment_id, script). Caches across UDFs in same worker.

    如果启用了文本调整，则在调用 provider 前先精简文本。

    错误处理策略:
      - 原始文本为空: 由 UDF 入口直接处理，不会走到这里
      - 精简后文本为空: raise RuntimeError（LLM 精简过度，需要人工介入）
      - TTSProviderError: 返回 None，错误详情写入 _TTS_ERROR_LOG
      - 其他异常: 不捕获，直接向上传播
    """
    from nv_demo.timing import log_timing as _log_timing

    key = _result_key(segment_id, commentary_script)
    cached = _RESULT_CACHE.get(key)
    if cached is not None:
        _RESULT_CACHE.move_to_end(key)
        return cached

    # 文本调整（可选）— 精确计时
    text_to_synthesize = commentary_script
    adjuster = _get_adjuster(config)
    controller = _get_controller(config)
    if adjuster is not None and controller is not None:
        target_chars = controller.calculate_target_chars()
        t_adjust = time.perf_counter()
        text_to_synthesize = adjuster.adjust(
            commentary_script, target_chars, config.adjust_style,
        )
        _log_timing(segment_id, "tts_text_adjust",
                     time.perf_counter() - t_adjust, config.timing_log_path or "")
        # 精简后文本为空 → 报错（原始文本非空但 LLM 精简过度）
        if not text_to_synthesize:
            raise RuntimeError(
                f"[tts_udf] seg={segment_id}: 文本精简后为空字符串 "
                f"(原文 {len(commentary_script)} 字, target_chars={target_chars})。"
                f"请检查文本调整模型或增大 target_duration。"
            )

    provider = _get_provider(config)
    _synth_t0 = time.perf_counter()
    try:
        result = provider.synthesize(text_to_synthesize, request_id=str(segment_id))
    except TTSProviderError as exc:
        # TTS 错误：记录详情到全局日志，返回 None。
        # 注意：UDF 层会把 None 兜底成 _silent_wav()，不能直接 return None 让 mux 丢段。
        _TTS_ERROR_LOG[str(segment_id)] = {
            "error": str(exc),
            "original_text": commentary_script,
            "adjusted_text": text_to_synthesize,
            "original_chars": len(commentary_script),
            "adjusted_chars": len(text_to_synthesize),
            "model": config.model,
            "voice": config.voice,
            "request_id": str(segment_id),
        }
        # 打印失败文本前 200 字便于定位 provider 拒绝原因（cosyvoice InvalidParameter 等）
        _preview = (text_to_synthesize or "")[:200].replace("\n", "\\n")
        print(
            f"[tts_udf] TTS 错误 (seg={segment_id}): {exc} | "
            f"text_preview={_preview!r} (orig_chars={len(commentary_script)}, "
            f"adj_chars={len(text_to_synthesize)})"
        )
        return None

    # Feed adaptive silent-path padding: record this successful synth's
    # wallclock latency. Only successful calls — errored ones are fast and
    # would skew the rolling avg downward (defeating the purpose).
    _record_tts_synth_time(time.perf_counter() - _synth_t0)

    # 记录原始时长到负反馈控制器
    if controller is not None and result.audio_bytes:
        original_duration = _wav_duration(result.audio_bytes)
        controller.record(len(text_to_synthesize), original_duration)

    _RESULT_CACHE[key] = result
    if len(_RESULT_CACHE) > _RESULT_CACHE_MAX:
        _RESULT_CACHE.popitem(last=False)
    return result



def _serialize_cues(result: TTSResult, enable_subtitle: bool) -> str:
    """Serialize cues to a compact JSON string for cross-UDF transport."""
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
    """Build the audio-bytes UDF (compatible with master's signature).

    错误处理:
      - 原始文本为空 → 返回 _silent_wav()，mux 把它 pad 到视频时长
      - TTS 错误（TTSProviderError）→ 同样返回 _silent_wav()，避免下游 mux 因 None
        而丢整段视频；错误详情写入 timing 日志
      - 精简后空文本 / 其他异常 → 直接向上传播
    """
    from nv_demo.timing import log_timing as _log_timing

    @pf.udf(return_dtype=pf.DataType.binary())
    def synthesize_audio_udf(segment_id, commentary_script):
        if not commentary_script:
            return _silent_wav()

        t0 = time.perf_counter()

        # TTS 合成（文本调整耗时已在 _call_or_get_cached 中精确记录）
        t2 = time.perf_counter()
        result = _call_or_get_cached(config, segment_id, commentary_script)
        _log_timing(segment_id, "tts_synthesize",
                     time.perf_counter() - t2, config.timing_log_path or "")

        if result is None:
            # TTS 错误：写入错误日志到 timing，并返回静音 WAV 兜底
            # —— mux 端的 `audio_bytes is None` 防御会把整段视频丢掉，
            # 用 _silent_wav() 让视频段照常 sink，只是音轨静音。
            err = _TTS_ERROR_LOG.get(str(segment_id))
            if err:
                _log_timing(segment_id, "tts_error", 0.0,
                            config.timing_log_path or "", extra=err)
            _log_timing(segment_id, "tts_audio_process", 0.0, config.timing_log_path or "")
            _log_timing(segment_id, "tts_total",
                         time.perf_counter() - t0, config.timing_log_path or "")
            return _silent_wav()

        # 返回 TTS 原始音频（截断/拼接/静音填充由 mux_udf 负责）
        _log_timing(segment_id, "tts_audio_process", 0.0, config.timing_log_path or "")
        _log_timing(segment_id, "tts_total",
                     time.perf_counter() - t0, config.timing_log_path or "")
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


# ---------------------------------------------------------------------------
# ROW UDF builder — returns ROW<audio_bytes BYTES, adjusted_text STRING>
# ---------------------------------------------------------------------------

_TTS_ROW_TYPE = pf.DataType.row({
    "audio_bytes": pf.DataType.binary(),
    "adjusted_text": pf.DataType.string(),
})


def create_synthesize_row_udf(config: TTSConfig):
    """Build a UDF that returns ROW<audio_bytes, adjusted_text>.

    This is the primary entry point for the TTS job demo (scripts/tts_job_demo.py)
    and for the main pipeline's Table API SQL that unpacks the row with
    ``r.audio_bytes, r.adjusted_text``.

    The underlying provider is called only once per row; the adjusted text is
    extracted from the result cache so that a second UDF call on the same row
    (e.g. for cues) does not trigger a duplicate TTS request.

    错误处理:
      - 原始文本为空 → 返回 Row(_silent_wav(), "")，mux 把它 pad 到视频时长
      - TTS 错误（TTSProviderError）→ 返回 Row(_silent_wav(), adjusted_text)，
        避免下游 mux 因 audio_bytes 为空 / None 丢段；错误写入 timing
      - 精简后空文本 / 其他异常 → 直接向上传播
    """
    from pyflink.table import Row as _Row
    from nv_demo.timing import log_timing as _log_timing

    @pf.udf(return_dtype=_TTS_ROW_TYPE)
    def synthesize_row_udf(segment_id, commentary_script):
        if not commentary_script:
            return _Row(_silent_wav(), "")

        t0 = time.perf_counter()

        # TTS 合成（文本调整耗时已在 _call_or_get_cached 中精确记录）
        t2 = time.perf_counter()
        result = _call_or_get_cached(config, segment_id, commentary_script)
        _log_timing(segment_id, "tts_synthesize",
                     time.perf_counter() - t2, config.timing_log_path or "")

        # 获取实际用于 TTS 的文本（从 result.text_used，避免二次调用 adjust）
        adjusted = commentary_script
        if result is not None and result.text_used:
            adjusted = result.text_used

        if result is None:
            # TTS 错误：写入错误日志到 timing，返回静音 WAV 兜底防止 mux 丢段
            err = _TTS_ERROR_LOG.get(str(segment_id))
            if err:
                _log_timing(segment_id, "tts_error", 0.0,
                            config.timing_log_path or "", extra=err)
            _log_timing(segment_id, "tts_audio_process", 0.0, config.timing_log_path or "")
            _log_timing(segment_id, "tts_total",
                         time.perf_counter() - t0, config.timing_log_path or "")
            return _Row(_silent_wav(), adjusted)

        # 返回 TTS 原始音频（截断/拼接/静音填充由 mux_udf 负责）
        _log_timing(segment_id, "tts_audio_process", 0.0, config.timing_log_path or "")
        _log_timing(segment_id, "tts_total",
                     time.perf_counter() - t0, config.timing_log_path or "")

        return _Row(result.audio_bytes, adjusted)

    return synthesize_row_udf
