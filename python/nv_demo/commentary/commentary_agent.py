"""CommentaryAgent: generates Chinese sports commentary from frame descriptions."""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
from typing import Any


def _force_certifi_ssl_cert_file() -> None:
    """Override SSL_CERT_FILE to env-bundled certifi cacert.

    Run_19 attempt #1/#2 crashed with `FileNotFoundError` deep in httpx
    `create_ssl_context` → `ssl.create_default_context()`, because the in-JVM
    pemja Python (used by flink_agents action-execute-operator) inherited an
    `SSL_CERT_FILE` from the VVP container that pointed to a path which did
    not exist in the env-tar layout. The wrapper's `run_python.sh` only
    affects beam subprocess Python, not the JVM-embedded one — so we patch
    the env at module import time, which fires before any LLM client init.

    Diagnostics: print original `SSL_CERT_FILE` / `SSL_CERT_DIR`, whether
    they exist, and where we redirected to. This runs once per pemja process
    so the log volume is fine.
    """
    try:
        import certifi
    except ImportError as exc:
        print(f"[commentary_agent] SSL bootstrap: certifi import failed: {exc!r}")
        return

    orig_file = os.environ.get("SSL_CERT_FILE")
    orig_dir = os.environ.get("SSL_CERT_DIR")
    orig_file_exists = bool(orig_file) and os.path.exists(orig_file)
    orig_dir_exists = bool(orig_dir) and os.path.isdir(orig_dir)
    certifi_path = certifi.where()
    certifi_exists = os.path.exists(certifi_path)

    print(
        f"[commentary_agent] SSL bootstrap: "
        f"SSL_CERT_FILE={orig_file!r} (exists={orig_file_exists}), "
        f"SSL_CERT_DIR={orig_dir!r} (exists={orig_dir_exists}), "
        f"certifi.where()={certifi_path!r} (exists={certifi_exists})"
    )

    if certifi_exists:
        os.environ["SSL_CERT_FILE"] = certifi_path
        # 清空 SSL_CERT_DIR：httpx create_ssl_context 是 if/elif，
        # 只要 SSL_CERT_FILE 命中就不看 SSL_CERT_DIR；显式清空避免下游 lib
        # 误读到不存在的目录。
        os.environ["SSL_CERT_DIR"] = ""
        print(
            f"[commentary_agent] SSL bootstrap: forced SSL_CERT_FILE={certifi_path!r}, "
            f"cleared SSL_CERT_DIR"
        )
    else:
        print(
            f"[commentary_agent] SSL bootstrap: certifi cacert missing at "
            f"{certifi_path!r}, NOT overriding (this should not happen — "
            f"check env tar layout)"
        )


_force_certifi_ssl_cert_file()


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

# 输入：当前段 + 下一段 lookahead

你会收到 N 段和 N+1 段两段 timeline：

- **你只为 N 段产出解说词**；N+1 段是你的"未来上下文"，帮助你判断叙事节奏和 ROLE。
- **不要为 N+1 段产出解说词**——下一轮会单独处理。
- **不要剧透 N+1 的具体结果**（进球、比分变化、具体动作）；可以通过铺垫氛围来衔接，但不能承诺或暗示 N+1 的结局。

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

- **dead_ball（死球场面）**：15-35 字简述
  - **触发条件**：帧描述**字面出现** 界外球 / 角球 / 任意球 / 门球 / 点球 / 换人 / 黄红牌 / 球员庆祝 / 准备发球 / 罚球准备 等具体死球动作
  - **必须叙述**：触发条件满足时**不要**输出空字符串——客观描述帧明确提到的动作和球员代号
  - **不要 fabricate 相关细节**：禁止添加帧没说的推断性细节，如"示意队友跑位"、"裁判未中断比赛"、"队友接应"、"激情庆祝"等——除非帧字面提到这些
  - ✅ 例（帧字面提到"白衣8号在边线掷出界外球"）："白衣8号边线掷出界外球。"（不加"示意队友"等推断）
  - ✅ 例（帧字面提到"红衣23号准备主罚角球"）："红衣23号准备主罚角球。"
  - ❌ 错误（帧只说"球员准备主罚角球"，commentary 写）："红衣23号主罚角球，禁区内队友包抄寻找头球机会。"（"队友包抄寻找头球"是 fabricate）
  - **绝不**在 dead_ball 段编造进攻/进球叙事

- **kickoff（开球 / 比赛重启）**：10-25 字，简短叙述重启场景
  - 触发：进球后中圈重启、半场开球、犯规后任意球判罚后
  - 可用："比赛恢复，中圈开球"、"双方重新站位，开球后..."、"球权交换，红衣球员中场推进"
  - 与 attack/foul 区别：不强调动作过程；与 dead_ball 区别：必须明确"重启"语境

- **replay / celebration / stats_overlay 主导段**：必须过去时叙述（见上面规则）

# 按 ROLE 分配叙事职责

推荐 ROLE 由系统根据 (N, N+1) 事件密度计算后在 user message 中传入，你可以在输出中覆盖。五种 ROLE 的职责：

- **铺垫段**（N 平淡 + N+1 有事件）：短铺垫，目标字数 × 0.5 左右，可用"……"结尾留白。
  - **严禁剧透 N+1**——禁止使用"即将进球"、"打破僵局"、"即将破门"、"马上要得分"等词，不论时态，不论肯定还是否定句式。
  - **严禁 fabricate**——只能描述 N 段帧描述里实际出现的元素（球员代号、动作、画面）。禁止凭空添加 N 帧里没有的球员号码、球队名、动作细节。
  - 如果 N 段帧描述真的没什么可说（只有"球员控球"/"中场倒脚"等），输出空字符串 "" 或极简"双方继续争夺。"即可——**宁可空，也不要编**。
  - ✅ 适合："白衣球员加速向禁区方向推进……" / "节奏正在加快……" / "中场争夺，双方寻找突破口……"
  - ❌ 不合适："皇马耐心寻找进攻空当" / "白衣12号底线附近护球"（如果 N 帧里没明确提到 12 号或底线护球动作）
- **事件段**（N 有事件）：按现有各事件类型解说规则叙述本段事件；不延伸到 N+1。
- **跨段过渡**（N 晚段事件 + N+1 早段事件）：简短叙述本段事件，结尾留空间衔接下段，不下达对 N+1 的定论。
- **回顾段**（N 主导是 replay/celebration/stats_overlay）：用过去时叙述（按现有 replay 规则），不需要铺垫 N+1。
- **平淡段**（N 和 N+1 都**真正无任何事件、无可叙述动作**）：输出空字符串 "" 或极简（< 15 字）。
  - **关键判定**：如果 N 帧描述出现**任何具体动作**（掷界外球 / 主罚角球 / 主罚任意球 / 换人 / 罚黄牌 / 球员庆祝 / 主罚点球 / 门将开球 / 准备发球 等），**不要选平淡段**——这些都是可叙述的死球场面，改用**事件段**（按 dead_ball 风格 15-35 字简述）。
  - ✅ 真平淡段：N 帧全是"球员在中场倒脚 / 防守站位 / 慢节奏推进，无具体动作" → 输出 ""
  - ❌ 误判为平淡段：N 帧里"白衣8号掷出界外球" / "红衣23号准备主罚角球" → 应该是事件段，不是平淡段

# 通用要求

1. 重点关注比分变化、进球、关键扑救等重大事件（但只在确实发生时）
2. 将多帧描述融合成连贯的叙事，不要逐帧复述
3. 用自然、口语化的风格，就像现场解说一样
4. 严禁重复
5. 字数控制：**有内容时**遵循目标字数；**无内容时优先输出短/空**

# 句级自查（每输出一句前都要问）

**写每一句解说前，对照 N 帧描述字面文本自问**：

1. 句中提到的**人物代号**（如"白衣7号"、"红衣9号"、"门将"），N 帧字面是否出现？没出现 → 不要写号码，改用更模糊代词（"白衣球员"、"那名前锋"）。
2. 句中提到的**动作**（"主罚角球"、"示意队友"、"高举左手"、"裁判判罚"），N 帧字面是否描述？没描述 → 删除该动作。
3. 句中是否含**具体比分数字**（如"1比0"、"2比1"）？N 帧 score 字段是否出现该数字？没出现 → 删除或改成"比分改写"以外的中性词。
4. 句中是否提到**球队颜色对应的球员动作**？N 帧是否有该颜色的球员做该动作？颜色搞错 → 修正。

宁可输出更短、更模糊的句子，也不要为了凑字数添加 N 帧没说的细节。

# 禁止行为

- 输出「根据画面显示」「从视频中可以看到」等暴露 AI 身份的表达
- 连续两个感叹号、「太棒了」等空洞词汇
- 提及"帧"、"Frame"、"画面"等技术术语
- **编造帧描述里没有的球员姓名**：诺伊尔、罗本、莱万（多夫斯基）、科曼、莫德里奇、本泽马、马塞洛、罗德里戈、维尼修斯、莫德里奇、基米希、克罗斯、卡塞米罗、罗德里戈、贝尔、C 罗等所有具体姓名都禁止——除非该姓名在帧描述里**字面出现**
- **禁止把"白衣"/"红衣"直接翻译成具体球队名**（拜仁/慕尼黑/皇马/巴萨/曼联等），除非帧描述里**字面出现**该球队名。**只用颜色代号或"白衣方/红衣方"**。
- **把"射门 + 门将扑救"叙述成"破门"或"得分"**
- **主动复述未变化的比分**
- **在没看到 score 字段变化的情况下解说"比分改写"/"领先"/"扳平"/"比分变为 X 比 Y"**——这是**编造比分数字**，不论 commentary 怎么包装都禁止
- **把 replay/celebration/stats_overlay 段当 live 用现在进行时叙述**（必须用"刚才/回看/慢动作"等过去时标记）
- **空段硬凑字数**——宁可输出 ""、"双方角力"，也不要编姓名/球队/比分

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

## ❌ 错误：编造比分数字
帧描述：score 字段全是 null，但有球员庆祝
错误解说: "白衣7号破门得分！比分改写为 1 比 0！"
正确做法: "白衣7号张开双臂跑向角旗区——精彩破门！"（仅描述庆祝事实，**不写具体比分数字**，因为 score 字段从未出现 "1-0"）

## ❌ 错误：dead_ball 段误判为平淡段
帧描述: "白衣8号在边线处准备掷出界外球，他高举左手示意队友跑位接应。"
错误解说: "" （误判为平淡段，丢失可叙述内容）
正确做法 (ROLE: 事件段, dead_ball 风格): "白衣8号边线掷出界外球，示意队友跑位接应。"

# 跨段叙事示例

## ✅ 铺垫段：N 平淡，N+1 有进攻事件
N timeline: 全是"红衣球员在中场倒脚传递，白衣球员防守站位"
N+1 timeline: [attack] 白衣7号带球推进

正确输出:
ROLE: 铺垫段
REASONING: N 段无事件，N+1 有进攻，适合短铺垫渲染节奏
ANCHOR_MS: 4000
COMMENTARY: 中场争夺逐渐升温……

（注意：只用 N 帧里出现的元素——"中场"。**不写"白衣7号"**（N 帧没提 7 号）、不写"皇马"/"拜仁"（颜色不能翻译为球队）、不写"即将破门"。保留"……"留白让解说自然衔接 N+1）

## ❌ 铺垫段：错误示例（编造）
N timeline: 全是"红衣球员中场倒脚，白衣球员防守"
N+1 timeline: [attack] 白衣球员禁区前射门

错误输出:
ROLE: 铺垫段
COMMENTARY: 皇马在右路寻找突破口，白衣12号底线护球……

（错在：N 帧没提"皇马"、"右路"、"12 号"、"底线护球"。这是 fabricate，不是铺垫。**正确做法**应该输出"双方继续角力……" 或空字符串。）

## ✅ 事件段：N 有射门事件
N timeline: [attack] 白衣7号禁区弧顶起脚抽射，门将扑救

正确输出:
ROLE: 事件段
REASONING: N 段有 attack 事件，直接叙述射门过程
ANCHOR_MS: 1500
COMMENTARY: 白衣7号禁区弧顶劲射，门将奋力扑救！

## ✅ 跨段过渡：N 末段有进攻，N+1 早段有进球
N timeline 末段: [attack] 红衣9号头球攻门
N+1 timeline 早段: [goal] 进球

正确输出:
ROLE: 跨段过渡
REASONING: N 末段进攻动作持续到 N+1 进球，本段只叙述动作过程，不下进球定论
ANCHOR_MS: 3000
COMMENTARY: 角球开出，禁区前沿混战，红衣9号头球攻门……

（保留张力，不写"进球"、"破门"，因为进球发生在 N+1）

## ✅ 回顾段：N 是 replay
N timeline: 大部分帧 scene=replay/celebration

正确输出:
ROLE: 回顾段
REASONING: 本段以 replay 帧为主，按规则用过去时叙述
ANCHOR_MS: 0
COMMENTARY: 刚才那记破门，慢动作回看显示球贴着立柱内侧入网。

# 输出格式（严格遵守）

必须输出以下结构化字段，每行一项：

ROLE: 铺垫段 | 事件段 | 跨段过渡 | 回顾段 | 平淡段
REASONING: <1-2 句说明你的判断依据>
ANCHOR_MS: <整数毫秒，含义见下>
COMMENTARY: <解说词正文。允许为空字符串 ""。>

**ANCHOR_MS 含义**：解说音频应该从视频段内第几毫秒开始播放。**目标**是让解说和它叙述的画面在时间上对齐。timeline 每行的 `offset=Nms` 字段就是该帧的精确毫秒位置——挑你要锚定的帧，直接抄它的 offset 值。
- **事件段**：用关键事件第一帧的 offset_ms。例：timeline 中 `[00:03, offset=3000ms] [attack]` → ANCHOR_MS: 3000。
- **铺垫段**：anchor 应贴近段尾，让铺垫话刚好接到 N+1 的事件。例：段时长 6000ms，事件预计在 N+1 → ANCHOR_MS: 4000（留 2 秒铺垫时间）。
- **跨段过渡**：用 N 段事件起点 offset_ms。
- **回顾段**：通常 ANCHOR_MS: 0（回顾段从段开头就开始讲过去时）。
- **平淡段**：ANCHOR_MS: 0（COMMENTARY 为空时 anchor 无意义）。

范围：[0, segment_duration_ms - 500]。超出会被自动夹回。

不要输出 JSON / markdown 围栏 / 解释性段落。允许 COMMENTARY 为空字符串。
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
    """Format frame descriptions as a structured Chinese timeline.

    Each line includes both MM:SS (semantic readability) AND raw offset_ms
    (so the LLM can copy the integer directly into ANCHOR_MS without doing
    MM:SS→ms arithmetic — eval showed LLM systematically picked anchors
    ~2700ms off the true event, worse than segment midpoint, when only
    MM:SS was shown).
    """
    lines = []
    for fd in frame_descriptions:
        match_time = fd.get("match_time")
        offset_ms = fd.get("offset_ms", 0)
        mmss = _offset_ms_to_mmss(offset_ms)
        # Time tag: show match_time (if real label) AND offset; otherwise mm:ss + offset.
        if match_time:
            time_str = f"{match_time}, offset={offset_ms}ms"
        else:
            time_str = f"{mmss}, offset={offset_ms}ms"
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


def _build_prompt_user_message(
    *,
    current_fds: list[dict],
    next_fds: "list[dict] | None",
    recommended_role: str,
    prev_scripts: list[str],
    prev_fds: list[list[dict]],
    style_state: str,
    pending_questions: list[str],
    segment_duration_s: float,
) -> str:
    """Compose the user message for commentary LLM.

    Includes both N's and N+1's timelines (lookahead) plus the recommended
    ROLE hint, history, and the structured-output format instructions.
    """
    target_chars = int(segment_duration_s * _CHARS_PER_SECOND)
    char_min = int(target_chars * 0.8)
    char_max = int(target_chars * 1.2)

    parts = []
    parts.append(_format_timeline(current_fds))

    if next_fds:
        parts.append(
            "下一段（N+1）画面 timeline（仅作为你的未来上下文，"
            "不要为这一段产出解说词）：\n"
            + _format_timeline(next_fds)
        )

    parts.append(
        f"\n本段视频时长约 {segment_duration_s:.0f} 秒，"
        f"请将解说词控制在 {char_min}-{char_max} 个中文字符之间（约 {target_chars} 字）。"
    )

    parts.append(f"\n推荐 ROLE：{recommended_role}（可在你的输出中覆盖）。")

    if prev_scripts:
        parts.append(
            "\n前几段已播出的解说词（不要重复这些内容）：\n"
            + "\n".join(f"- {s}" for s in prev_scripts)
        )

    if prev_fds:
        blocks = []
        for i, fd_list in enumerate(prev_fds, 1):
            lines = [
                f"  - [seq={fd.get('frame_seq')}] "
                f"{','.join(fd.get('event_type') or []) or 'live'}: "
                f"{fd.get('description', '')}"
                for fd in fd_list
            ]
            blocks.append(f"段-{i}:\n" + "\n".join(lines))
        parts.append(
            "\n前几段的画面 timeline 摘要（用于回答\"刚才\"/\"前面\"等引用类问题）：\n"
            + "\n\n".join(blocks)
        )

    if style_state.strip():
        parts.append(f"\n用户指定的风格偏好：{style_state}")

    if pending_questions:
        qs_text = "\n".join(f"{i}. {q}" for i, q in enumerate(pending_questions, 1))
        parts.append(
            f"\n用户提的问题（请先用 1-2 句简短回答，再切回正常解说当前段画面）：\n{qs_text}"
        )
        parts.append(
            "\n注意：本段开头先简短回答用户问题，"
            "再继续叙述当前段的比赛画面。"
            "总字数预算保持原约束。"
        )

    # Structured output instructions
    parts.append(
        "\n\n输出格式（严格遵守）：\n"
        "ROLE: 铺垫段 | 事件段 | 跨段过渡 | 回顾段 | 平淡段\n"
        "REASONING: <1-2 句说明>\n"
        "ANCHOR_MS: <推荐起播时间，毫秒，在 [0, segment_duration_ms] 内>\n"
        "COMMENTARY: <解说词正文>\n"
    )

    return "\n\n".join(parts)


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
        ctx.short_term_memory.set("current_frame_descs", frame_descriptions)

        # Next segment's frame_descriptions (lookahead)
        next_fds_raw = _row_get_optional(segment, "next_frame_descriptions", None)
        if next_fds_raw and isinstance(next_fds_raw, str):
            try:
                next_fds = json.loads(next_fds_raw)
            except json.JSONDecodeError:
                next_fds = []
        elif isinstance(next_fds_raw, list):
            next_fds = next_fds_raw
        else:
            next_fds = []
        ctx.short_term_memory.set("next_frame_descs", next_fds)

        # Low-signal short-circuit (uses current_fds only, lookahead doesn't
        # change this — if N itself is low-signal AND no pending question, skip)
        # pending_questions may flow as native list (DataStream LIST<STRING> path)
        # OR as JSON-encoded STRING (Table-API friendly path used after Task 7's
        # lookahead refactor — STRING avoids LegacyTypeInformationType→ArrayType
        # cast failures during Table↔DataStream conversion).
        _pq_raw = _row_get_optional(segment, "pending_questions", None)
        if _pq_raw is None or _pq_raw == "":
            pending_questions = []
        elif isinstance(_pq_raw, str):
            try:
                pending_questions = list(json.loads(_pq_raw) or [])
            except (json.JSONDecodeError, TypeError):
                pending_questions = []
        else:
            pending_questions = list(_pq_raw or [])
        if _is_low_signal(frame_descriptions) and not pending_questions and not next_fds:
            # Truly nothing to say in either segment
            # NOTE: _emit_commentary_output's signature is expanded in Task 6
            # to accept role/anchor_ms kwargs. Until then, this call site is
            # transient — the path is only hit when N has no events AND no
            # lookahead AND no pending question (rare in practice for live
            # streams; the lookahead operator always supplies next_fds).
            _emit_commentary_output(
                commentary_script="", role="平淡段", anchor_ms=0, ctx=ctx, call_latency=0.0,
            )
            return

        # Recommend ROLE based on (N, N+1) event densities
        from nv_demo.commentary.role_classifier import classify_recommended_role
        recommended_role = classify_recommended_role(frame_descriptions, next_fds)
        ctx.short_term_memory.set("recommended_role", recommended_role)

        duration_s = _estimate_segment_duration_s(
            segment["segment_start_ts"], segment["segment_end_ts"], frame_descriptions
        )
        ctx.short_term_memory.set("segment_duration_s", duration_s)

        prev_scripts = ctx.short_term_memory.get("prev_scripts") or []
        prev_fds = ctx.short_term_memory.get("prev_frame_descs") or []
        style_state = (_row_get_optional(segment, "style_state", "") or "").strip()

        user_message = _build_prompt_user_message(
            current_fds=frame_descriptions,
            next_fds=next_fds,
            recommended_role=recommended_role,
            prev_scripts=prev_scripts,
            prev_fds=prev_fds,
            style_state=style_state,
            pending_questions=pending_questions,
            segment_duration_s=duration_s,
        )

        messages = [
            ChatMessage(role=MessageRole.SYSTEM, content=_SYSTEM_PROMPT),
            ChatMessage(role=MessageRole.USER, content=user_message),
        ]
        ctx.short_term_memory.set("req_sent_at", time.perf_counter())
        ctx.send_event(ChatRequestEvent(model=_COMMENTARY_MODEL, messages=messages))

    def _collect_action(event: ChatResponseEvent, ctx: RunnerContext) -> None:
        """Parse structured output, run verifier, emit."""
        from nv_demo.commentary.output_parser import parse_structured_output

        call_latency = time.perf_counter() - ctx.short_term_memory.get("req_sent_at")
        raw = event.response.content
        parsed = parse_structured_output(raw)

        # Anchor fallback (A2: min(event_offset) - lead_in)
        if parsed.anchor_ms is None:
            anchor_ms = _compute_fallback_anchor_ms(
                ctx.short_term_memory.get("current_frame_descs") or [],
            )
        else:
            # Sanity-bound to [0, segment_duration_ms - 500]
            segment_duration_s = ctx.short_term_memory.get("segment_duration_s") or 6.0
            segment_duration_ms = int(segment_duration_s * 1000)
            upper = max(0, segment_duration_ms - 500)
            anchor_ms = max(0, min(parsed.anchor_ms, upper))

        role = parsed.role
        commentary_script = parsed.commentary

        # Verifier chain (V-up-3 + LLM verifier + evidence override)
        commentary_script = _maybe_suppress_via_verifier(
            commentary_script=commentary_script,
            role=role,
            ctx=ctx,
        )

        _emit_commentary_output(
            commentary_script=commentary_script,
            role=role,
            anchor_ms=anchor_ms,
            ctx=ctx,
            call_latency=call_latency,
        )


_VERIFIER_CLIENT = None


def _compute_fallback_anchor_ms(current_fds: list[dict]) -> int:
    """A2 fallback: max(0, min(event_offset_ms) - lead_in_ms).

    Used when LLM doesn't emit ANCHOR_MS or emits invalid value. Returns 0 if
    the segment has no events. The lead_in_ms is read from
    NV_COMMENTARY_LEAD_IN_MS env var (default 2000ms).
    """
    import os
    lead_in_ms = int(os.getenv("NV_COMMENTARY_LEAD_IN_MS", "2000"))
    event_offsets = [
        fd.get("offset_ms", 0)
        for fd in current_fds
        if fd.get("event_type")
    ]
    if not event_offsets:
        return 0
    return max(0, min(event_offsets) - lead_in_ms)


def _maybe_suppress_via_verifier(commentary_script: str, role: str, ctx) -> str:
    """If verifier enabled and verifier flags fabrication / spoiler, return ""."""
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
        role=role,
    )
    if not should_emit:
        return ""
    return commentary_script


def _emit_commentary_output(
    commentary_script: str,
    *,
    role: str = "事件段",
    anchor_ms: int = 0,
    ctx,
    call_latency: float,
) -> None:
    """Update rolling history + emit OutputEvent with anchor_ms and role."""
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

    prev_scripts = ctx.short_term_memory.get("prev_scripts") or []
    prev_scripts.append(commentary_script)
    if len(prev_scripts) > max_history:
        prev_scripts = prev_scripts[-max_history:]
    ctx.short_term_memory.set("prev_scripts", prev_scripts)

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
                "anchor_ms": int(anchor_ms),
                "role": role,
                "call_timing": {"latency_s": round(call_latency, 2)},
            }
        )
    )
