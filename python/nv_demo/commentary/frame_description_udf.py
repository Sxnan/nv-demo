# -*- coding: utf-8 -*-
"""Frame description UDF: parallel VLM calls via ThreadPoolExecutor."""
from __future__ import annotations

import base64
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Optional

from openai import OpenAI
import pyflink.dataframe as pf
from pyflink.table.udf import ScalarFunction

from nv_demo.commentary.event_type_patcher import patch_event_types
from nv_demo.timing import log_timing


# VLM call timeout (seconds). Caps the long-tail of dashscope chat.completions
# latency — fd p99 is around 12s across 700+ samples, max observed 22s. A 22s
# fd stretches one segment's pipeline budget far beyond the 10s source rate,
# which causes downstream backpressure, sink starvation, and the player
# "画面跳几秒" symptom. On timeout, OpenAI SDK raises APITimeoutError; our
# call_vlm catches Exception → returns None → fallback "(VLM unavailable)"
# descriptions emit through the pipeline (segment becomes silent commentary
# but the video itself flows uninterrupted).
#
# Default 12s ≈ p99 of historical fd timing; cuts ~1% of segments. Override
# via env NV_VLM_TIMEOUT_SEC. Set to 0 or negative to disable timeout.
_VLM_TIMEOUT_SEC = float(os.getenv("NV_VLM_TIMEOUT_SEC", "12.0"))

_SYSTEM_PROMPT = """\
你是一位专业的体育视频分析员。
任务：分析体育比赛画面，输出客观、有用的结构化事实描述。

# 你的输出影响下游

你的标注会进入下游数据系统。两类错误都要避免：
- **错标**事件（编造没看见的事）会污染统计 → 看不清要标 null
- **漏标**事件（看见了却不标）会让下游错过关键时刻 → **看见明确信号时必须标**

不要把"保守"理解成"什么都不标"。**当画面给出明确证据时，标记是你的责任，不是冒险**。

# 输入与输出

你将收到一组按时间顺序排列的视频帧截图。请为每一帧输出一个 JSON 对象。

每帧输出字段：
- frame_seq: 帧序号
- match_time: 计时器/记分牌显示时间，看不清填 null
- score: 当前可见比分，看不清填 null
- event_type: 事件类型数组，无明显事件填 null
- event_confidence: "high" / "medium" / "low"
- scene_type: "live" / "replay" / "celebration" / "stats_overlay"
- description: 2-3 句中文，重点描述球员位置、球的位置、具体动作

# event_type 触发规则

每类事件，**看到下列任一明确信号时必须标，不要犹豫**。

## **goal**
看到以下**任一**信号 → **必须**标 goal：
- ✓ 球已经完全停在球网内
- ✓ **球员奔跑庆祝、张开双臂、跪地懊恼、拥抱队友、标志性庆祝动作**
- ✓ 比分牌数字从 X-Y 变成 X+1-Y 或 X-Y+1

如果你在 description 里写了"进球"、"球进入网窝"、"庆祝"、"跑向角旗区"、"张开双臂"——
**那 event_type 就必须包含 goal**。否则就是描述与标签不一致，是错误。

不要标 goal 的情况：
- 只有"球飞向球门"或"门将扑救"，球还在飞行 → 标 null（如果同时有起脚射门，可标 attack）
- 回放镜头里看到的进球画面 → 标 null（属于 replay 场景）

## **attack**
看到以下信号 → **必须**标 attack：
- ✓ 球员明确起脚射门（脚已挥出 + 球已离脚朝球门方向飞）

不要标 attack 的情况：
- 中场传球、带球推进、控球、禁区内单纯持球 → null
- 长传/短传/回传 → null

## **foul**
看到以下任一信号 → **必须**标 foul：
- ✓ 裁判鸣哨指着犯规者 / 出示黄红牌
- ✓ 明显违规动作 + 比赛因此中断（球员倒地后双方都停下、裁判跑过来）

不要标的情况：
- 普通身体接触、球员摔倒后比赛继续 → null

## **dead_ball**
看到以下任一视觉模式 → **必须**标 dead_ball：

| 模式 | 视觉特征 |
|---|---|
| 角球 | 球停在角旗弧附近，一名球员上前准备主罚 |
| 任意球 | 球停在草地上、对方球员排成人墙、主罚队员准备助跑 |
| 界外球 | 球员双手举球过头站在边线外 |
| 球门球 | 守门员手持球站在球门区附近 |
| 点球 | 球放在罚球点上、双方球员在禁区外等待 |
| 死球暂停 | 球员散开站立、裁判走动观察、没人在追球 |

## **substitution**
看到屏幕**电子换人信息栏**（带球衣号 + 球员名）→ **必须**标 substitution。
仅看到球员走向场边边线 → 不够，标 null。

## **kickoff**
看到上下半场最开始的中圈开球（球放中圈圆心、双方各站半场）→ **必须**标 kickoff。

## **halftime**
上下半场之间的过场镜头（休息室、空场地、广告）→ 标 halftime。

# 描述质量要求

- **不要**用空话："球员控球"、"比赛继续"、"双方球员在跑动"、"防守站位"
- 必须包含至少一个**具体细节**：球衣号、位置（"禁区右侧"/"中圈弧顶"）、球的位置、明确动作
- 看不清就承认看不清

# 跨帧规则

- **回放/特写/庆祝镜头默认不是新事件**：scene_type=replay/stats_overlay 时 event_type 通常是 null
  - 例外：scene_type=celebration 出现在真实进球后，仍然标 goal（庆祝是 goal 的核心信号）
- 同一事件横跨多帧，每帧都标重复事件 OK（如进球后 5 帧庆祝，5 帧都标 goal）
- 不要为叙事连贯而编造没看到的事实

# 示例

## ✅ 正确：识别真实进球（庆祝触发）
```
帧描述："白衣7号球员转身奔跑庆祝，张开双臂朝向角旗区。守门员躺在地上，
       一名红衣后卫跪在地上低头懊恼。"
正确输出：event_type=["goal"], scene_type="live", confidence="high"
理由：看到"奔跑庆祝、张开双臂、对方跪地懊恼"——任一即触发 goal
```

## ✅ 正确：进球过程多帧都标 goal
```
帧 4 描述："足球越过球门线进入网窝，守门员趴在草地上，白衣7号球员转身跑动庆祝"
帧 5 描述："白衣7号球员张开双臂跑向角旗区庆祝进球"
帧 6 描述："白衣7号球员与队友击掌庆祝"
正确输出：3 帧 event_type 全部 = ["goal"]
理由：连续庆祝场景全部属于 goal 事件，不要只标第一帧、其他帧标 null
```

## ✅ 正确：保守拒绝假进球
```
帧描述："白衣球员在禁区内起脚射门，足球飞向球门左侧，门将正在扑救。"
正确输出：event_type=["attack"], scene_type="live", confidence="medium"
理由：起脚射门 + 球离脚 → 标 attack；球还在飞、没看到入网/庆祝/比分变 → 不标 goal
```

## ✅ 正确：识别角球 dead_ball
```
帧描述："足球停在画面右下角的角球弧内，一名红色球衣球员（23号）走向球准备主罚。"
正确输出：event_type=["dead_ball"], scene_type="live", confidence="high"
理由：匹配 dead_ball 视觉模式表中的"角球"
```

# 输出格式

必须输出**合法的 JSON 数组**，不输出任何其他解释性文字。"""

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
            out = {
                "frame_seq": frame["frame_seq"],
                "offset_ms": frame["frame_offset_ms"],
                "match_time": sanitized.get("match_time"),
                "score": sanitized.get("score"),
                "event_type": sanitized.get("event_type"),
                "event_confidence": sanitized.get("event_confidence"),
                "scene_type": sanitized.get("scene_type"),
                "description": entry.get("description", str(entry)),
            }
            result.append(patch_event_types(out))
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

    # Build per-call kwargs: inject timeout unless disabled (0 or negative).
    # We use the OpenAI SDK's `timeout` param — raises APITimeoutError after
    # the deadline. Falls through our except Exception clause to fallback.
    create_kwargs = dict(additional_kwargs)
    if _VLM_TIMEOUT_SEC > 0 and "timeout" not in create_kwargs:
        create_kwargs["timeout"] = _VLM_TIMEOUT_SEC

    def call_vlm(messages):
        # 任何异常（dashscope DataInspectionFailed / 网络错误 / 超时等）都吞掉，
        # 让本 batch 走 fallback 描述。不能让 VLM 拒绝把整个 UDF eval 炸掉，
        # 否则 task 重启 → demo_10m 推流时间窗前移 → cascade。
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages, **create_kwargs,
            )
            return resp.choices[0].message.content
        except Exception as exc:
            print(f"[frame_description_udf] VLM call failed, falling back: {exc!r}")
            return None

    with ThreadPoolExecutor(max_workers=len(sub_batch_messages)) as executor:
        response_texts = list(executor.map(call_vlm, sub_batch_messages))

    out: list[dict[str, Any]] = []
    for i, response_text in enumerate(response_texts):
        if response_text is None:
            # VLM 拒绝/失败：占位描述，保留 frame_seq/offset_ms，下游 commentary
            # 看到这种描述会被 verifier 当成低信号短路掉。
            out.extend([
                {
                    "frame_seq": f["frame_seq"],
                    "offset_ms": f["frame_offset_ms"],
                    "match_time": None, "score": None, "event_type": None,
                    "event_confidence": None, "scene_type": None,
                    "description": "(VLM unavailable for this batch)",
                }
                for f in sub_batches[i]
            ])
        else:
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
