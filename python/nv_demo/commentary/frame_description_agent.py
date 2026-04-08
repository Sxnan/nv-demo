"""BatchFrameDescriptionAgent: describes all video frames in a single multi-image LLM call."""
from __future__ import annotations

import base64
import json
import re
import time
from typing import Any

from flink_agents.api.agents.agent import Agent
from flink_agents.api.chat_message import ChatMessage, MessageRole
from flink_agents.api.events.chat_event import ChatRequestEvent, ChatResponseEvent
from flink_agents.api.events.event import InputEvent, OutputEvent
from flink_agents.api.resource import ResourceDescriptor, ResourceName, ResourceType
from flink_agents.api.runner_context import RunnerContext

from nv_demo.commentary.config import LLM_CONNECTION, CommentaryConfig

_FRAME_DESC_MODEL = "frame_desc_model"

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


def _build_batch_message(
    frames: list[dict[str, Any]],
    prev_descriptions: list[str] | None = None,
) -> list[ChatMessage]:
    """Build a single chat message containing all frames as images."""
    vision_content: list[dict[str, Any]] = []

    if prev_descriptions:
        history_text = "\n".join(f"- {d}" for d in prev_descriptions)
        vision_content.append({"type": "text", "text": f"前段视频的帧描述摘要（作为上下文，不要重复这些内容）：\n{history_text}\n\n"})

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

    return [
        ChatMessage(role=MessageRole.SYSTEM, content=_SYSTEM_PROMPT),
        ChatMessage(role=MessageRole.USER, content="", extra_args={"content": vision_content}),
    ]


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


class BatchFrameDescriptionAgent(Agent):
    """Describes all video frames in a single multi-image LLM call.

    Uses imperative style (add_action/add_resource) so config is passed
    through the constructor rather than read from env vars at runtime.
    """

    def __init__(self, config: CommentaryConfig) -> None:
        super().__init__()
        self._config = config

        self.add_resource(
            _FRAME_DESC_MODEL,
            ResourceType.CHAT_MODEL,
            ResourceDescriptor(
                clazz=ResourceName.ChatModel.OPENAI_SETUP,
                connection=LLM_CONNECTION,
                model=config.frame_desc_model,
                additional_kwargs=config.model_additional_kwargs,
            ),
        )
        self.add_action("generate", [InputEvent], self._generate)
        self.add_action("collect_descriptions", [ChatResponseEvent], self._collect_descriptions)

    def _generate(self, event: InputEvent, ctx: RunnerContext) -> None:
        """Send a single request with all frames."""
        segment = event.input
        frames = segment["frames"]

        ctx.short_term_memory.set("segment_id", segment["segment_id"])
        ctx.short_term_memory.set("segment_start_ts", segment["segment_start_ts"])
        ctx.short_term_memory.set("segment_end_ts", segment["segment_end_ts"])
        ctx.short_term_memory.set("frames", frames)

        prev_descriptions = ctx.short_term_memory.get("descriptions") or []
        messages = _build_batch_message(frames, prev_descriptions)

        ctx.short_term_memory.set("req_sent_at", time.perf_counter())
        ctx.send_event(ChatRequestEvent(model=_FRAME_DESC_MODEL, messages=messages))

    def _collect_descriptions(self, event: ChatResponseEvent, ctx: RunnerContext) -> None:
        """Parse batch response and emit output."""
        call_latency = time.perf_counter() - ctx.short_term_memory.get("req_sent_at")
        frames = ctx.short_term_memory.get("frames")
        max_history = self._config.max_description_history

        frame_descriptions = _parse_descriptions(event.response.content, frames)

        descriptions = ctx.short_term_memory.get("descriptions") or []
        for fd in frame_descriptions:
            descriptions.append(fd["description"])
        if len(descriptions) > max_history:
            descriptions = descriptions[-max_history:]
        ctx.short_term_memory.set("descriptions", descriptions)

        ctx.send_event(
            OutputEvent(
                output={
                    "segment_id": ctx.short_term_memory.get("segment_id"),
                    "segment_start_ts": ctx.short_term_memory.get("segment_start_ts"),
                    "segment_end_ts": ctx.short_term_memory.get("segment_end_ts"),
                    "frame_descriptions": json.dumps(frame_descriptions, ensure_ascii=False),
                    "call_timings": [{"batch": True, "frames": len(frames), "latency_s": round(call_latency, 2)}],
                }
            )
        )
