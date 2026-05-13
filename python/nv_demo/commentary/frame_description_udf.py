# -*- coding: utf-8 -*-
"""Frame description UDF: parallel VLM calls via ThreadPoolExecutor."""
from __future__ import annotations

import base64
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Optional

from openai import OpenAI
import pyflink.dataframe as pf
from pyflink.table.udf import ScalarFunction

from nv_demo.timing import log_timing

_SYSTEM_PROMPT = """\
你是一位专业的体育视频分析员。
任务：分析体育比赛画面，输出结构化事实描述。

你将收到一组按时间顺序排列的视频帧截图。请为每一帧输出一个 JSON 对象。

每帧输出字段：
- frame_seq: 帧序号（与输入标签一致）
- match_time: 画面上计时器/记分牌显示的比赛时间（如 "14:00"、"7:36"），看不清填 null
- score: 当前可见比分（如 "1-0"），看不清填 null
- event_type: 事件类型数组（如 ["goal"]、["attack", "foul"]），无明显事件填 null
  可选值：goal, attack, foul, dead_ball, substitution, kickoff, halftime
- event_confidence: 事件识别置信度 "high" / "medium" / "low"
- scene_type: 画面类型 "live" / "replay" / "celebration" / "stats_overlay"
- description: 2-3 句中文描述，重点描述球员位置、球的位置、具体动作

规则：
- 只描述画面中可以直接观察到的内容，不推测、不发挥
- 画面模糊或遮挡时，相关字段填 null，不猜测
- scene_type 非 live 时（回放 / 特效），event_type 填 null
- 后续帧只描述与前帧不同的地方，不要重复已有信息
- 必须输出合法 JSON 数组，不输出任何其他文字

禁止行为：
- 编造看不清的背号或比分
- 把慢动作回放当作新事件处理
- 输出 JSON 以外的任何解释性文字"""

SYSTEM_PROMPT = _SYSTEM_PROMPT


# ── Message building ──────────────────────────────────────────────────────────

def _build_user_message(frames: list[dict[str, Any]]) -> dict[str, Any]:
    """Build the user-role message containing the frame text+image content."""
    vision_content: list[dict[str, Any]] = []
    vision_content.append({"type": "text", "text": f"以下是 {len(frames)} 帧按时间顺序排列的视频截图，请逐帧描述：\n"})

    for frame in frames:
        label = f"\n--- 帧 {frame['frame_seq']} (时间偏移 {frame['frame_offset_ms']}ms) ---"
        vision_content.append({"type": "text", "text": label})

        raw = frame["frame_bytes"]
        b64 = raw if isinstance(raw, str) else base64.b64encode(raw).decode()
        mime = frame.get("mime_type", "image/jpeg")
        vision_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "auto"},
        })

    return {"role": "user", "content": vision_content}


def _build_batch_messages(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build openai-SDK-compatible messages for a batch of frames."""
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        _build_user_message(frames),
    ]

build_batch_messages = _build_batch_messages


# ── Response parsing ──────────────────────────────────────────────────────────

_VALID_EVENT_TYPES = frozenset({
    "goal", "attack", "foul", "dead_ball", "substitution", "kickoff", "halftime",
})
_VALID_CONFIDENCES = frozenset({"high", "medium", "low"})
_VALID_SCENE_TYPES = frozenset({"live", "replay", "celebration", "stats_overlay"})


def _sanitize_structured_fields(entry: dict[str, Any]) -> dict[str, Any]:
    result = dict(entry)
    et = result.get("event_type")
    if et is not None:
        if not isinstance(et, list) or not all(isinstance(e, str) and e in _VALID_EVENT_TYPES for e in et):
            result["event_type"] = None
    ec = result.get("event_confidence")
    if ec is not None and ec not in _VALID_CONFIDENCES:
        result["event_confidence"] = None
    st = result.get("scene_type")
    if st is not None and st not in _VALID_SCENE_TYPES:
        result["scene_type"] = None
    sc = result.get("score")
    if sc is not None and not isinstance(sc, str):
        result["score"] = None
    mt = result.get("match_time")
    if mt is not None and not isinstance(mt, str):
        result["match_time"] = None
    return result


def _map_parsed_to_frames(
    parsed: list[dict[str, Any]], frames: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    result = []
    for i, frame in enumerate(frames):
        if i < len(parsed):
            entry = parsed[i]
            sanitized = _sanitize_structured_fields(entry)
            result.append({
                "frame_seq": frame["frame_seq"],
                "offset_ms": frame["frame_offset_ms"],
                "match_time": sanitized.get("match_time"),
                "score": sanitized.get("score"),
                "event_type": sanitized.get("event_type"),
                "event_confidence": sanitized.get("event_confidence"),
                "scene_type": sanitized.get("scene_type"),
                "description": entry.get("description", str(entry)),
            })
        else:
            result.append({
                "frame_seq": frame["frame_seq"],
                "offset_ms": frame["frame_offset_ms"],
                "match_time": None, "score": None, "event_type": None,
                "event_confidence": None, "scene_type": None,
                "description": "(no description)",
            })
    return result


def _parse_descriptions(
    response_text: str, frames: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Parse the JSON array response into frame_descriptions list (3-level fallback)."""
    text = response_text.strip()
    if text.startswith("```"):
        lines = [l for l in text.split("\n") if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()

    # Strategy 1: strict JSON parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return _map_parsed_to_frames(parsed, frames)
    except (json.JSONDecodeError, AttributeError, KeyError):
        pass

    # Strategy 2: regex extraction
    desc_pattern = re.findall(r'"description"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
    if desc_pattern:
        result = []
        for i, frame in enumerate(frames):
            desc = desc_pattern[i] if i < len(desc_pattern) else "(no description)"
            try:
                desc = json.loads(f'"{desc}"')
            except (json.JSONDecodeError, ValueError):
                pass
            result.append({
                "frame_seq": frame["frame_seq"],
                "offset_ms": frame["frame_offset_ms"],
                "match_time": None, "score": None, "event_type": None,
                "event_confidence": None, "scene_type": None, "description": desc,
            })
        return result

    # Strategy 3: raw text fallback
    return [
        {
            "frame_seq": frame["frame_seq"],
            "offset_ms": frame["frame_offset_ms"],
            "match_time": None, "score": None, "event_type": None,
            "event_confidence": None, "scene_type": None,
            "description": response_text if i == 0 else "(parse error)",
        }
        for i, frame in enumerate(frames)
    ]

parse_descriptions = _parse_descriptions


# ── UDF ───────────────────────────────────────────────────────────────────────

def describe_frames_batch(
    client,
    model: str,
    frames: list[dict[str, Any]],
    additional_kwargs: dict,
    *,
    system_prompt: str = SYSTEM_PROMPT,
    parallelism: int = 2,
) -> list[dict[str, Any]]:
    if not frames:
        return []

    n = len(frames)
    chunk_size = math.ceil(n / parallelism)
    sub_batches = []
    for i in range(parallelism):
        start = i * chunk_size
        end = min(start + chunk_size, n)
        if start >= n:
            break
        sub_batches.append(frames[start:end])

    sub_batch_messages = [
        [{"role": "system", "content": system_prompt}, _build_user_message(b)]
        for b in sub_batches
    ]

    def call_vlm(messages):
        resp = client.chat.completions.create(model=model, messages=messages, **additional_kwargs)
        return resp.choices[0].message.content

    with ThreadPoolExecutor(max_workers=len(sub_batch_messages)) as executor:
        response_texts = list(executor.map(call_vlm, sub_batch_messages))

    out: list[dict[str, Any]] = []
    for i, response_text in enumerate(response_texts):
        out.extend(_parse_descriptions(response_text, sub_batches[i]))
    return out


@dataclass
class FrameDescriptionConfig:
    """Configuration for the frame description UDF."""
    api_key: str
    base_url: str
    model: str
    additional_kwargs: dict
    parallelism: int = 2
    timing_log_path: Optional[str] = None


class _FrameDescriptionUDF(ScalarFunction):
    """Describe video frames via parallel VLM calls."""

    def __init__(self, config: FrameDescriptionConfig):
        self._config = config
        self._client = None

    def open(self, function_context):
        self._client = OpenAI(
            api_key=self._config.api_key,
            base_url=self._config.base_url,
        )

    def eval(self, segment_id, frames_json):
        frames = json.loads(frames_json) if isinstance(frames_json, str) else frames_json
        if not frames:
            return "[]"
        t0 = time.perf_counter()
        descriptions = describe_frames_batch(
            self._client,
            self._config.model,
            frames,
            self._config.additional_kwargs,
            parallelism=self._config.parallelism,
        )
        elapsed = time.perf_counter() - t0
        log_timing(segment_id, "frame_description", elapsed, self._config.timing_log_path or "")
        return json.dumps(descriptions, ensure_ascii=False)

def create_frame_description_udf(config: FrameDescriptionConfig):
    """Create a UDF that generates frame descriptions via parallel VLM calls."""
    return pf.udf(_FrameDescriptionUDF(config), return_dtype=pf.DataType.string())
