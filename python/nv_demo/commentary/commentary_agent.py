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

from nv_demo.commentary.commentary_verifier import should_emit_commentary
from nv_demo.commentary.config import LLM_CONNECTION, CommentaryConfig
from nv_demo.commentary.frame_summary import select_top_event_frames
from nv_demo.timing import log_timing as _log_timing


_COMMENTARY_MODEL = "commentary_model"

_SYSTEM_PROMPT = """\
你是一位专业的中文体育解说员。

根据**帧描述时间线**生成一段流畅的中文解说词。
**严格约束**：你的解说只能基于帧描述中明确出现的信息——禁止编造帧描述里没有的球员姓名、球队名、比分变化、球员动作、进球结果。

# 何时该保持安静（重要）

不是每段都必须有充实解说——真实场上解说员遇到平淡画面时会沉默或简短带过。

**如果本段所有 frame 都属于下列情况之一**：
- 中场倒脚 / 球员散步 / 平淡控球，无明显事件
- 画面静止、球员等待
- 长时间无变化、镜头切到观众席广角

→ **允许输出极简内容（< 12 字）或直接输出空字符串 ""**
→ 字数下限指令在"无内容可说"情况下**不适用**——不要硬凑字数

正面示例：
- 输出 "双方在中场角力。"（8 字，承认无事）✓
- 输出 ""（完全沉默）✓
- 输出 "中场倒脚。"（5 字）✓

反面示例（baseline 中的硬填错误）：
- ❌ "比赛继续，皇马0-1落后。回放显示罗本挥手致意，此前红衣球员边路成功突破白衣14号防守。"（编了罗本 + 没看到的突破细节）
- ❌ "诺伊尔开出门球，红衣9号接应后回传。"（编了诺伊尔）

# Replay / celebration / stats_overlay 段必须用过去时叙述

**判定**：如果本段 ≥50% 的帧的 scene_type 是 replay / celebration / stats_overlay。

**规则**：
- 必须用过去时标记词叙述：**"刚才"/"回看"/"回放"/"慢动作"/"刚刚"/"那一记"/"那个进球"/"前一刻"**
- **禁止**用现在进行时叙述 replay 帧的内容
- 如果回放展示的是几秒前刚发生的事件（进球、犯规等），用 "刚才那记 X" / "慢动作回看 X" 的句式

正面示例：
- ✅ "刚才那记破门，慢动作回看显示球员明显犯规在先。"
- ✅ "回看刚才的劲射：球擦着横梁出底线。"
- ✅ "镜头给到刚才的庆祝瞬间，白衣 7 号跳上广告牌。"

反面示例（baseline 中把 replay 当 live 解说的错误）：
- ❌ "白衣7号禁区弧顶劲射，皮球贴柱入网！他张开双臂狂奔庆祝..."（这帧是回放，不是新事件）
- ❌ "球进网窝！拜仁27号科曼庆祝..."（这是回放镜头，不是 live；且编了科曼）
- ❌ "白衣2号禁区前沿劲射，皮球直挂死角入网！"（回放当现场）

# 引用球员的规则

帧描述里**通常只有视觉特征**（"白衣7号"、"红衣球员"、"守门员"、"裁判"），**没有姓名**。

- ✅ **允许**：用帧描述里出现的代号引用——"白衣7号"、"红衣球员"、"那名后卫"、"皇马门将"
- ❌ **禁止**：补出帧描述里没有的姓名——"C罗"、"比达尔"、"罗本"、"莱万"、"卡塞米罗"、"诺伊尔"...
- ✅ **例外**：如果帧描述本身就提到了具体姓名，那么你可以使用该姓名

# 进球判定规则（**最严**）

**只有满足下列任一时才说 "进球"/"破门"/"得分"/"打破僵局"/"扳平"/"领先" 这类词**：

- ✅ 帧描述明确写"球进入网窝"/"球停在球网内"/"完成进球"
- ✅ 帧描述写球员"庆祝"/"奔跑庆祝"/"张开双臂"/"跪地懊恼" 这类进球后专属反应
- ✅ 帧描述里 score 字段**实际从 X-Y 变成 X+1-Y 或 X-Y+1**

**否则全部按"射门"叙述**：
- ❌ "射门 + 门将扑救" → 说"射门被扑出"，不要说"破门"
- ❌ "球员起脚抽射" → 就是"起脚抽射"，没看到入网或庆祝就别加"破门"

# 比分陈述规则

- ✅ **允许**：帧的 score 字段在该 segment 内首次出现某个值或确实变化时陈述
- ❌ **禁止**：主动复述未变化的比分（"比分依旧 0比0" 是无效填充）
- ❌ **禁止**：编造比分变化——score 没变（或没出现），不要说"比分改写"/"领先"/"扳平"

# 各事件类型解说要求

- **goal（进球）**：情绪强度高，50-80 字。
  - 必须是"进球判定规则"满足的真进球
  - 不要编球员姓名；用"白衣7号"、"那名前锋"等代号

- **attack（精彩进攻）**：节奏感强，30-50 字，用动词驱动
  - 不要预先判定结果（"破门"、"领先"）
  - 末尾用"门将扑救"/"球被解围"/"球出底线" 等中性结果

- **foul（犯规 / 黄红牌）**：事实为主，30-50 字

- **dead_ball（死球 / 平淡段）**：15-35 字，**允许跳过**（输出空字符串或极简）
  - **绝不**在 dead_ball 段编造进攻/进球叙事

- **replay / celebration / stats_overlay 主导段**：必须过去时叙述（见上面规则）

# 通用要求

1. 重点关注比分变化、进球、关键扑救等重大事件（但只在确实发生时）
2. 将多帧描述融合成连贯的叙事，不要逐帧复述
3. 用自然、口语化的风格，就像现场解说一样
4. 严禁重复
5. 字数控制：**有内容时**遵循目标字数；**无内容时优先输出短/空**

# 禁止行为

- 输出「根据画面显示」「从视频中可以看到」等暴露 AI 身份的表达
- 连续两个感叹号、「太棒了」等空洞词汇
- 提及"帧"、"Frame"、"画面"等技术术语
- **编造帧描述里没有的球员姓名**
- **把"射门 + 门将扑救"叙述成"破门"或"得分"**
- **主动复述未变化的比分**
- **在没看到 score 字段变化的情况下解说"比分改写"/"领先"/"扳平"**
- **把 replay/celebration/stats_overlay 段当 live 用现在进行时叙述**（必须用"刚才/回看/慢动作"等过去时标记）
- **空段硬凑字数**——宁可输出 ""、"双方角力"，也不要编"诺伊尔"/"罗本"/"科曼"等

# 关键示例

## ✅ 正确：射门未进
帧描述: "白衣7号起脚射门，球飞向球门，门将做扑救动作。" + score=0-0
解说: "白衣7号禁区内起脚抽射，门将奋力扑救！"

## ✅ 正确：真进球
帧描述: "白衣7号转身奔跑庆祝，张开双臂朝向角旗区。守门员躺在地上。" + score 从 0-1 变 1-1
解说: "白衣7号张开双臂跑向角旗区——精彩破门，比分改写为 1 比 1！"

## ✅ 正确：dead_ball 段简短
帧描述: "球停在角球弧附近，红衣23号准备主罚角球。"
解说: "拜仁获得角球机会，红衣23号准备主罚。"

## ✅ 正确：空段保持沉默或极简
帧描述: 20 帧全是"白衣球员在中场倒脚" / "红衣球员防守站位" 平淡控球
解说: "双方在中场角力。"   （8 字）
或者: ""   （直接输出空字符串）

## ✅ 正确：replay 主导段用过去时
帧描述: 大部分帧 scene=replay/celebration，画面是几秒前的进球回放
解说: "刚才那记破门的慢动作回看：球贴着立柱内侧入网。"

## ❌ 错误：replay 当 live
同上帧描述，错误解说: "白衣7号禁区弧顶劲射，皮球贴柱入网！他张开双臂庆祝..."（用现在进行时叙述回放）

# 输出格式

必须输出**合法的字符串**，不输出任何 JSON / markdown / 解释性文字。允许输出空字符串 ""。
"""
SYSTEM_PROMPT = _SYSTEM_PROMPT

_CHARS_PER_SECOND = 3.5
CHARS_PER_SECOND = _CHARS_PER_SECOND


def _row_get_optional(row, key, default):
    """Read `key` from a PyFlink Row; fall back to `default` if missing.

    PyFlink Row has no .get(); this helper masks the difference between rows
    that carry a column (when generate_commentary is invoked with cmd_df) and
    rows that don't (when cmd_df is None and merge_commands is bypassed).
    """
    try:
        return row[key]
    except (KeyError, ValueError, IndexError, AttributeError):
        return default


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


estimate_segment_duration_s = _estimate_segment_duration_s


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

        tags = []
        if scene_type is not None and scene_type != "live":
            tags.append(f"[{scene_type}]")
        if event_type:
            events_str = ", ".join(event_type)
            tag = f"[{events_str}, {event_confidence}]" if event_confidence else f"[{events_str}]"
            tags.append(tag)
        score_str = f" ({score})" if score else ""
        tag_str = " ".join(tags)
        if tag_str:
            lines.append(f"[{time_str}] {tag_str}{score_str} {desc}")
        elif score:
            lines.append(f"[{time_str}]{score_str} {desc}")
        else:
            lines.append(f"[{time_str}] {desc}")

    return "视频帧时间线：\n\n" + "\n".join(lines)


format_timeline = _format_timeline


def _is_low_signal(frame_descriptions: list[dict[str, Any]]) -> bool:
    """True when no frame in this segment has an event_type set.

    Used to short-circuit LLM calls for empty/dull segments where the
    model would otherwise be forced to fabricate filler content.
    """
    return not any(fd.get("event_type") for fd in frame_descriptions)


is_low_signal = _is_low_signal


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
        # Same config on both actions so _generate_action can also call
        # _emit_commentary_output (low-signal short-circuit path).
        action_config = dict(
            timing_log_path=config.timing_log_path,
            max_description_history=str(config.max_description_history),
            prev_segments_size=str(config.prev_segments_size),
            prev_segment_top_k=str(config.prev_segment_top_k),
            verifier_enabled=str(config.verifier_enabled),
            verifier_model=config.verifier_model,
            verifier_api_key=config.llm_api_key,
            verifier_base_url=config.llm_base_url,
        )
        self.add_action("generate", [InputEvent], CommentaryAgent._generate_action,
                         **action_config)
        self.add_action(
            "collect", [ChatResponseEvent],
            CommentaryAgent._collect_action,
            **action_config,
        )

    def _generate_action(event: InputEvent, ctx: RunnerContext) -> None:
        """Format timeline + history + commands and send chat request."""
        segment = event.input
        ctx.short_term_memory.set("segment_id", segment["segment_id"])
        ctx.short_term_memory.set("segment_start_ts", segment["segment_start_ts"])
        ctx.short_term_memory.set("segment_end_ts", segment["segment_end_ts"])

        frame_descriptions = segment["frame_descriptions"]
        if isinstance(frame_descriptions, str):
            frame_descriptions = json.loads(frame_descriptions)
        # Stash for _collect_action so it can append to prev_frame_descs.
        ctx.short_term_memory.set("current_frame_descs", frame_descriptions)

        # Short-circuit low-signal segments (no events) when there is no
        # pending user question to answer. Skips the LLM call entirely and
        # emits empty commentary — eliminates fabricated filler.
        pending_questions = list(_row_get_optional(segment, "pending_questions", []) or [])
        if _is_low_signal(frame_descriptions) and not pending_questions:
            _emit_commentary_output("", ctx, call_latency=0.0)
            return

        duration_s = _estimate_segment_duration_s(
            segment["segment_start_ts"], segment["segment_end_ts"], frame_descriptions
        )
        target_chars = int(duration_s * _CHARS_PER_SECOND)
        char_min = int(target_chars * 0.8)
        char_max = int(target_chars * 1.2)

        timeline = _format_timeline(frame_descriptions)
        length_hint = (
            f"\n\n本段视频时长约 {duration_s:.0f} 秒，"
            f"请将解说词控制在 {char_min}-{char_max} 个中文字符之间（约 {target_chars} 字）。"
        )

        # Rolling history: previous commentary scripts (existing).
        prev_scripts = ctx.short_term_memory.get("prev_scripts") or []
        history_hint = ""
        if prev_scripts:
            history_text = "\n".join(f"- {s}" for s in prev_scripts)
            history_hint = (
                f"\n\n前几段已播出的解说词（不要重复这些内容）：\n{history_text}"
            )

        # Rolling history: previous frame_descriptions (top events) for "刚才" anchoring.
        prev_fds = ctx.short_term_memory.get("prev_frame_descs") or []
        prev_fd_hint = ""
        if prev_fds:
            prev_fd_blocks = []
            for i, fd_list in enumerate(prev_fds, 1):
                lines = [
                    f"  - [seq={fd.get('frame_seq')}] "
                    f"{','.join(fd.get('event_type') or []) or 'live'}: "
                    f"{fd.get('description', '')}"
                    for fd in fd_list
                ]
                prev_fd_blocks.append(f"段-{i}:\n" + "\n".join(lines))
            prev_fd_hint = (
                "\n\n前几段的画面 timeline 摘要（用于回答"
                "“刚才”/“前面”等引用类问题）：\n"
                + "\n\n".join(prev_fd_blocks)
            )

        # User-supplied style preference (B-class command).
        style_state = (_row_get_optional(segment, "style_state", "") or "").strip()
        style_hint = (
            f"\n\n用户指定的风格偏好：{style_state}"
            if style_state else ""
        )

        # Pending user questions (A-class commands) — answer first, then commentary.
        # (already read above for low-signal short-circuit check)
        question_hint = ""
        question_directive = ""
        if pending_questions:
            qs_text = "\n".join(f"{i}. {q}" for i, q in enumerate(pending_questions, 1))
            question_hint = (
                f"\n\n用户提的问题（请先用 1-2 句简短回答，再切回正常解说当前段画面）：\n"
                f"{qs_text}"
            )
            question_directive = (
                "\n\n注意：本段开头先简短回答用户问题，"
                "再继续叙述当前段的比赛画面。回答要自然衔接，"
                "不要使用“现在回答你的问题”这类机械措辞。"
                "总字数预算保持原约束，回答+解说一起控制在范围内。"
            )

        user_message = (
            timeline
            + length_hint
            + style_hint
            + history_hint
            + prev_fd_hint
            + question_hint
            + question_directive
        )

        messages = [
            ChatMessage(role=MessageRole.SYSTEM, content=_SYSTEM_PROMPT),
            ChatMessage(role=MessageRole.USER, content=user_message),
        ]
        ctx.short_term_memory.set("req_sent_at", time.perf_counter())
        ctx.send_event(ChatRequestEvent(model=_COMMENTARY_MODEL, messages=messages))

    def _collect_action(event: ChatResponseEvent, ctx: RunnerContext) -> None:
        """Emit output with generated commentary; update rolling history.

        Runs the LLM verifier as a fact-check gate (when enabled): if the
        verifier flags fabrication, the commentary text is replaced with
        empty string before emission. The 5-min rolling history is still
        updated with the original (un-suppressed) text so the next segment
        keeps narrative continuity.
        """
        call_latency = time.perf_counter() - ctx.short_term_memory.get("req_sent_at")
        commentary_script = event.response.content
        commentary_script = _maybe_suppress_via_verifier(commentary_script, ctx)
        _emit_commentary_output(commentary_script, ctx, call_latency)


_VERIFIER_CLIENT = None


def _maybe_suppress_via_verifier(commentary_script: str, ctx) -> str:
    """If verifier enabled and verifier flags fabrication, return ""."""
    if ctx.get_action_config_value("verifier_enabled") != "True":
        return commentary_script
    if not commentary_script or len(commentary_script.strip()) <= 12:
        return commentary_script
    frame_descriptions = ctx.short_term_memory.get("current_frame_descs") or []
    if not frame_descriptions:
        return commentary_script

    global _VERIFIER_CLIENT
    if _VERIFIER_CLIENT is None:
        from openai import OpenAI
        _VERIFIER_CLIENT = OpenAI(
            api_key=ctx.get_action_config_value("verifier_api_key"),
            base_url=ctx.get_action_config_value("verifier_base_url"),
            max_retries=2, timeout=30.0,
        )

    should_emit, residual_fabs = should_emit_commentary(
        client=_VERIFIER_CLIENT,
        model=ctx.get_action_config_value("verifier_model"),
        commentary=commentary_script,
        frame_descriptions=frame_descriptions,
    )
    if not should_emit:
        return ""
    return commentary_script


def _emit_commentary_output(commentary_script: str, ctx, call_latency: float) -> None:
    """Update rolling history + emit OutputEvent.

    Shared between _collect_action (after LLM response) and _generate_action's
    low-signal short-circuit (no LLM call). Reads action config values that
    must be registered on both 'generate' and 'collect' actions.
    """
    timing_log_path = ctx.get_action_config_value("timing_log_path")
    _log_timing(
        ctx.short_term_memory.get("segment_id"),
        "commentary",
        call_latency,
        timing_log_path,
    )

    max_history = int(ctx.get_action_config_value("max_description_history"))
    prev_segments_size = int(ctx.get_action_config_value("prev_segments_size"))
    prev_segment_top_k = int(ctx.get_action_config_value("prev_segment_top_k"))

    # Rolling history: previous commentary scripts.
    prev_scripts = ctx.short_term_memory.get("prev_scripts") or []
    prev_scripts.append(commentary_script)
    if len(prev_scripts) > max_history:
        prev_scripts = prev_scripts[-max_history:]
    ctx.short_term_memory.set("prev_scripts", prev_scripts)

    # Rolling history: top-K event frames per past segment, capped at N segments.
    current_fds = ctx.short_term_memory.get("current_frame_descs") or []
    truncated = select_top_event_frames(current_fds, k=prev_segment_top_k)
    prev_fds = ctx.short_term_memory.get("prev_frame_descs") or []
    prev_fds.append(truncated)
    if len(prev_fds) > prev_segments_size:
        prev_fds = prev_fds[-prev_segments_size:]
    ctx.short_term_memory.set("prev_frame_descs", prev_fds)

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
