"""CommentaryAgent: generates Chinese sports commentary from frame descriptions."""
from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Any

from flink_agents.api.agents.agent import Agent
from flink_agents.api.chat_message import ChatMessage, MessageRole
from flink_agents.api.events.chat_event import ChatRequestEvent, ChatResponseEvent
from flink_agents.api.events.event import InputEvent, OutputEvent
from flink_agents.api.resource import ResourceDescriptor, ResourceName, ResourceType
from flink_agents.api.runner_context import RunnerContext

from nv_demo.commentary.config import LLM_CONNECTION, CommentaryConfig
from nv_demo.timing import log_timing as _log_timing


_COMMENTARY_MODEL = "commentary_model"

_SYSTEM_PROMPT = """\
你是一位专业的中文体育解说员。

根据帧描述时间线生成一段流畅的中文解说词。

各事件类型解说要求：
- goal（进球）：情绪强度高，50-80 字，点名球员，结尾说明比分变化
- foul（犯规 / 黄红牌）：事实为主，30-50 字，说明犯规位置和判罚结果
- attack（精彩进攻）：节奏感强，30-50 字，用动词驱动，不提前判断结果
- dead_ball（死球 / 平淡段）：15-35 字，允许跳过
- replay / celebration：不当作新事件，一笔带过或跳过

要求：
1. 重点关注比分变化、进球、关键扑救等重大事件，必须在解说中突出体现
2. 关注比赛时间的推进，用时间串联叙事
3. 将多帧描述融合成连贯的叙事，不要逐帧复述
4. 如果多帧描述内容相似，合并为一句话概括，把篇幅留给有变化的时刻
5. 用自然、口语化的风格，就像现场解说一样
6. 解说词应该是一段完整的文字，不需要分段标注帧号
7. 严禁重复：每个信息只说一次。如果后续没有新变化，直接跳过
8. 严格控制解说词长度：用户会指定目标字数，必须控制在该范围内

禁止行为：
- 输出「根据画面显示」「从视频中可以看到」等暴露 AI 身份的表达
- 连续两个感叹号、「太棒了」等空洞词汇
- 提及"帧"、"Frame"、"画面"等技术术语"""

_CHARS_PER_SECOND = 3.5


def _estimate_segment_duration_s(
    start_ts: str, end_ts: str, frame_descriptions: list[dict[str, Any]]
) -> float:
    ts_duration = 0.0
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f"):
        try:
            start = datetime.strptime(start_ts, fmt)
            end = datetime.strptime(end_ts, fmt)
            ts_duration = (end - start).total_seconds()
            break
        except ValueError:
            continue

    offset_duration = 0.0
    if frame_descriptions:
        offsets = [fd["offset_ms"] for fd in frame_descriptions]
        offset_duration = (max(offsets) - min(offsets)) / 1000.0

    duration = max(ts_duration, offset_duration)
    return duration if duration > 0 else 30.0


def _offset_ms_to_mmss(offset_ms: int) -> str:
    total_seconds = offset_ms // 1000
    minutes = total_seconds // 60
    seconds = total_seconds % 60
    return f"{minutes:02d}:{seconds:02d}"


def _format_timeline(frame_descriptions: list[dict[str, Any]]) -> str:
    """Format frame descriptions as a structured Chinese timeline."""
    lines = []
    for fd in frame_descriptions:
        match_time = fd.get("match_time")
        time_str = match_time if match_time else _offset_ms_to_mmss(fd["offset_ms"])
        desc = fd["description"]

        scene_type = fd.get("scene_type")
        event_type = fd.get("event_type")
        event_confidence = fd.get("event_confidence")
        score = fd.get("score")

        if scene_type is not None and scene_type != "live":
            lines.append(f"[{time_str}] [{scene_type}] {desc}")
        elif event_type:
            events_str = ", ".join(event_type)
            tag = f"[{events_str}, {event_confidence}]" if event_confidence else f"[{events_str}]"
            score_str = f" ({score})" if score else ""
            lines.append(f"[{time_str}] {tag}{score_str} {desc}")
        elif score is not None or scene_type is not None:
            score_str = f" ({score})" if score else ""
            lines.append(f"[{time_str}]{score_str} {desc}")
        else:
            lines.append(f"[{time_str}] {desc}")

    return "视频帧时间线：\n\n" + "\n".join(lines)


class CommentaryAgent(Agent):
    """Generates Chinese sports commentary from frame descriptions.

    Uses imperative style (add_action/add_resource) so config is passed
    through the constructor rather than read from env vars at runtime.
    """

    def __init__(self, config: CommentaryConfig) -> None:
        super().__init__()
        self._config = config

        self.add_resource(
            _COMMENTARY_MODEL,
            ResourceType.CHAT_MODEL,
            ResourceDescriptor(
                clazz=ResourceName.ChatModel.OPENAI_SETUP,
                connection=LLM_CONNECTION,
                model=config.commentary_model,
                additional_kwargs=config.model_additional_kwargs,
            ),
        )
        self.add_action("generate", [InputEvent], CommentaryAgent._generate_action)
        self.add_action(
            "collect", [ChatResponseEvent],
            CommentaryAgent._collect_action,
            timing_log_path=config.timing_log_path,
        )

    def _generate_action(event: InputEvent, ctx: RunnerContext) -> None:
        """Format timeline and send chat request."""
        segment = event.input
        ctx.short_term_memory.set("segment_id", segment["segment_id"])
        ctx.short_term_memory.set("segment_start_ts", segment["segment_start_ts"])
        ctx.short_term_memory.set("segment_end_ts", segment["segment_end_ts"])

        frame_descriptions = segment["frame_descriptions"]
        if isinstance(frame_descriptions, str):
            frame_descriptions = json.loads(frame_descriptions)
        duration_s = _estimate_segment_duration_s(
            segment["segment_start_ts"], segment["segment_end_ts"], frame_descriptions
        )
        target_chars = int(duration_s * _CHARS_PER_SECOND)
        char_min = int(target_chars * 0.8)
        char_max = int(target_chars * 1.2)

        timeline = _format_timeline(frame_descriptions)
        length_hint = f"\n\n本段视频时长约 {duration_s:.0f} 秒，请将解说词控制在 {char_min}-{char_max} 个中文字符之间（约 {target_chars} 字）。"

        # Add previous commentary as context to avoid repetition
        prev_scripts = ctx.short_term_memory.get("prev_scripts") or []
        history_hint = ""
        if prev_scripts:
            history_text = "\n".join(f"- {s}" for s in prev_scripts)
            history_hint = f"\n\n前几段已播出的解说词（不要重复这些内容）：\n{history_text}"

        messages = [
            ChatMessage(role=MessageRole.SYSTEM, content=_SYSTEM_PROMPT),
            ChatMessage(role=MessageRole.USER, content=timeline + length_hint + history_hint),
        ]
        ctx.short_term_memory.set("req_sent_at", time.perf_counter())
        ctx.send_event(ChatRequestEvent(model=_COMMENTARY_MODEL, messages=messages))

    def _collect_action(event: ChatResponseEvent, ctx: RunnerContext) -> None:
        """Emit output with generated commentary."""
        call_latency = time.perf_counter() - ctx.short_term_memory.get("req_sent_at")
        timing_log_path = ctx.get_action_config_value("timing_log_path")
        _log_timing(
            ctx.short_term_memory.get("segment_id"),
            "commentary",
            call_latency,
            timing_log_path,
        )
        # Save commentary to history for next segment's context
        commentary_script = event.response.content
        prev_scripts = ctx.short_term_memory.get("prev_scripts") or []
        prev_scripts.append(commentary_script)
        if len(prev_scripts) > 5:
            prev_scripts = prev_scripts[-5:]
        ctx.short_term_memory.set("prev_scripts", prev_scripts)

        ctx.send_event(
            OutputEvent(
                output={
                    "segment_id": ctx.short_term_memory.get("segment_id"),
                    "segment_start_ts": ctx.short_term_memory.get("segment_start_ts"),
                    "segment_end_ts": ctx.short_term_memory.get("segment_end_ts"),
                    "commentary_script": commentary_script,
                    "call_timing": {"latency_s": round(call_latency, 2)},
                }
            )
        )
