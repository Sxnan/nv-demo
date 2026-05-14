"""Production verifier: LLM-as-judge gate that runs after commentary generation.

Two-stage check:
  1. LLM verifier (verify_commentary): flags suspected fabrications.
  2. Deterministic evidence override (apply_evidence_override): if the
     LLM flagged a goal/score claim that is actually backed by hard
     cross-field evidence in frame_descriptions (event_type=goal,
     ≥2 celebration frames, score field changed, or unambiguous goal
     keyword in description), override the LLM and let the commentary
     through.

The override exists because the LLM verifier is unreliable on borderline
cases — eval (260 segs) showed it silenced 4-6 real GT goal moments per
prompt iteration despite explicit exemption rules. The deterministic
override applies stricter "either you have evidence X/Y/Z or you don't"
logic that the LLM can't second-guess.
"""
from __future__ import annotations

import json
import re
from typing import Any

# Commentary phrases that claim a goal or score change happened
GOAL_LANGUAGE_PATTERNS = (
    "破门", "进球", "球进网", "入网", "网窝", "得分",
    "扳平", "反超", "领先", "打破僵局", "扳回一城", "扩大领先",
    "飞入网窝", "应声入网", "送入网窝",
    "比分变为", "比分改写", "比分扳为", "比分变成",
)

# Frame_desc description phrases that count as hard "goal happened" evidence
GOAL_EVIDENCE_KEYWORDS = (
    "进入网窝", "越过球门线", "球已入网", "皮球入网", "送入网窝",
    "完成进球", "球进入球门", "进球瞬间", "进球有效",
)

# ROLEs where goal/score language is a spoiler (V-up-3).
# Per spec invariant: 铺垫段 must not commit to outcomes. 平淡段 should not
# generate goal-claim language either (defense in depth).
_SPOILER_ROLES = ("铺垫段", "平淡段")


def check_role_spoiler(role: str, commentary: str) -> tuple[bool, str | None]:
    """Deterministic spoiler check based on ROLE.

    Returns (allowed, reason):
      - allowed=True, reason=None: commentary passes this check
      - allowed=False, reason=str: commentary contains a forbidden token
        for this ROLE; should suppress before invoking LLM verifier.

    Fail-closed: any exception in matching → suppress (treat as spoiler).
    """
    try:
        if role not in _SPOILER_ROLES:
            return True, None
        if not commentary:
            return True, None
        for pat in GOAL_LANGUAGE_PATTERNS:
            if pat in commentary:
                return False, f"premature_goal_in_{role}:{pat}"
        return True, None
    except Exception:
        # Fail-closed: regex/lookup glitch → suppress
        return False, "role_spoiler_check_error"


def has_goal_evidence(frame_descriptions: list[dict[str, Any]]) -> bool:
    """True if frame_descriptions contain hard evidence that a goal happened.

    Any of:
    - At least one frame has 'goal' in event_type
    - At least 2 frames have scene_type='celebration'
    - The score field shows different values across frames
    - At least one frame description contains an unambiguous goal keyword
    """
    for f in frame_descriptions:
        if "goal" in (f.get("event_type") or []):
            return True
    n_celeb = sum(1 for f in frame_descriptions
                  if f.get("scene_type") == "celebration")
    if n_celeb >= 2:
        return True
    seen_scores = {f.get("score") for f in frame_descriptions if f.get("score")}
    if len(seen_scores) >= 2:
        return True
    for f in frame_descriptions:
        desc = f.get("description") or ""
        if any(kw in desc for kw in GOAL_EVIDENCE_KEYWORDS):
            return True
    return False


_SCORE_NUMBER_RE = re.compile(r"(\d+)[\s]*[比\-:][\s]*(\d+)")


def score_appears_in_segment(score_str: str, frame_descriptions: list[dict[str, Any]]) -> bool:
    """True if the score numbers in `score_str` (e.g. "1比2") appear in
    any frame's score field."""
    m = _SCORE_NUMBER_RE.search(score_str)
    if not m:
        return False
    a, b = m.group(1), m.group(2)
    target_pairs = (f"{a}-{b}", f"{a}比{b}", f"{a}:{b}")
    for f in frame_descriptions:
        s = f.get("score") or ""
        for tp in target_pairs:
            if tp in s:
                return True
    return False


def apply_evidence_override(
    *,
    commentary: str,
    frame_descriptions: list[dict[str, Any]],
    fabrications: list[str],
) -> tuple[bool, list[str]]:
    """Override LLM verifier when its flagged fabrications are actually
    backed by hard evidence in frame_descriptions.

    Returns (override_to_allow, remaining_fabrications). If
    override_to_allow=True, the caller should emit the commentary
    despite the LLM verifier saying not-grounded.

    Logic:
    - For each LLM-flagged fabrication, check if hard evidence exists.
    - If ALL flagged items have evidence → override to allow.
    - If SOME flagged items lack evidence → still suppress (residual fab).
    """
    if not fabrications:
        return True, []  # nothing flagged; allow trivially

    remaining = []
    has_goal_evid = has_goal_evidence(frame_descriptions)

    for fab in fabrications:
        has_specific_score = bool(_SCORE_NUMBER_RE.search(fab))
        has_goal_lang = any(p in fab for p in GOAL_LANGUAGE_PATTERNS)

        # Specific score numbers (e.g. "比分改写为1比3") require the EXACT
        # score to appear in the segment's score field. Goal evidence alone
        # is NOT enough — the specific number must be real.
        if has_specific_score:
            if score_appears_in_segment(fab, frame_descriptions):
                continue  # specific score is real → override
            remaining.append(fab)
            continue

        # Pure goal-language claim (no specific score) — goal evidence rescues.
        if has_goal_lang:
            if has_goal_evid:
                continue
            remaining.append(fab)
            continue

        # Neither score number nor goal language — keep as real fabrication.
        remaining.append(fab)

    return len(remaining) == 0, remaining

VERIFIER_SYSTEM_PROMPT = """你是体育解说事实校验员。**默认严格，只在有明确视觉证据时放行**。

输入：
1. frame_descriptions: 每帧含 description 文本、event_type、scene_type、score 字段
2. commentary: 模型生成的中文解说词

**只输出 JSON，不输出任何解释**：
{
  "factually_grounded": true | false,
  "fabrications": ["短句描述每个被你判定为编造的事实"]
}

# 判 false 的硬触发（不满足证据即编造）

## A. 进球类词汇 — "破门 / 进球 / 球进网 / 入网 / 网窝 / 得分 / 球已入网 / 皮球入网 / 送入网窝 / 应声入网 / 直挂死角 / 飞入网窝"

**只有在 frame_desc 满足下列任一硬证据时才放行**：
1. 至少一帧 event_type 含 goal
2. segment 内 ≥2 帧 scene_type 为 celebration
3. segment 内 score 字段值实际变化（前后两帧 score 不同）
4. 至少一帧 description 出现进球关键词（"进入网窝"/"越过球门线"/"球已入网"/"皮球入网"/"送入网窝"/"完成进球"/"破门"）

**任一证据不满足 → 一律编造**。不要被 commentary 的语气、其他描述细节、合理性推断带跑。

**未来时态 / 预言式表达也算 goal 声明** — "即将破门 / 马上要进球 / 即将打破僵局 / 准备改写比分" 等。只要含 GOAL_LANGUAGE 词，不论时态都判 false（除非 §A 证据满足）。

## B. 比分变化类词汇 — "扳平 / 反超 / 领先 / 打破僵局 / 扩大领先"

**只有 score 字段实际变化（前后帧 score 不同）才放行**。"description 里有进球关键词"不算证据——比分变化必须看数字。

## C. 具体比分数字 — "比分变为 X比Y / 比分改写为 X比Y / 比分扳为 X比Y / X比Y"

该具体比分 X-Y **必须在 segment 内某帧 score 字段中出现过且与前序帧不同**，否则编造。**不允许从 description 文字推断比分数字**。

## D. 具体动作细节（射门结果 / 球轨迹）

下列具体细节**必须 frame_desc description 字面提到**，否则编造：
- "击中横梁 / 击中立柱 / 击中边网" / "擦立柱出底线" / "顶入自家大门"
- "补射 / 二次射门 / 反越位 / 凌空抽射 / 倒钩 / 鱼跃头球"
- "皮球高出横梁 / 远角入网 / 近角入网 / 贴柱入网"

**注意区分允许的方向词 vs 禁止的具体结果**：
- frame_desc 写"起脚射门" → commentary 加"远角"/"近角"等方向描述**允许**
- frame_desc 写"起脚射门" → commentary 加"击中横梁/立柱/入网"等具体结果**禁止**（除非 §A 进球证据满足）

## E. 球队归属
commentary 把动作归给某队（"拜仁获得角球" / "皇马反击"），frame_desc 必须有对应球衣颜色（红衣=拜仁、白衣=皇马）的球员做该动作。归错队 → 编造。

## F. 黄红牌 / 换人 / 死球类型
- "出示黄牌 / 红牌"：frame_desc 必须有出牌或鸣哨描述
- "换人 / 替换"：frame_desc 必须有 substitution 信息栏出现
- "角球 / 任意球 / 点球" 等具体死球类型：frame_desc 必须有对应视觉模式

# 判 true 的精确豁免（仅以下情况允许放宽）

1. **门将动作放宽**：frame_desc 任一帧描述里出现 "扑救"/"扑出"/"扑住"/"守门员触球"/"门将出击"/"扑救动作" → commentary 写 "门将神勇扑救"/"飞身扑出"/"化解险情" **允许**。强化修饰词（"神勇"/"飞身"/"精彩"）不算编造。

2. **死球类型推断**：frame_desc 描述出现 "球停在草地上"/"球员排成人墙"/"准备主罚"/"裁判鸣哨示意" 这类通用死球状态 → commentary 推断具体类型（"任意球"/"角球"）**允许**。

3. **节奏 / 情绪推断**："精彩"/"漂亮"/"激情庆祝"/"显得失望"/"门前混战"/"懊恼" 都允许。

4. **球员代号互换**："白衣7号" → "那名前锋" → "7号" 都互通。

5. **球员姓名**：不要因为出现具体中文姓名（"莱万"/"罗本"/"C罗"）就判 false——**球员姓名校验不在范围内，完全忽略**。

6. **措辞重组**：把 frame_desc 描述用不同词汇重新组织、事实不变 → 允许。

7. **否定 / 未发生表达**：commentary 含 "未能破门"/"未进球"/"球出界" 等否定结果词 → **不算编造**（这本来就是说没发生）。

# 思考流程

1. 找出 commentary 里每个具体声明：进球？比分？具体动作？球队？换人？
2. 对照 §A-F 各类红线，**逐条**检查 frame_desc 是否提供硬证据。
3. **关键判断**：A/B/C 三类的证据必须是"硬"的（event_type/score 字段/description 字面出现关键词），不接受语气/合理性推断。
4. D 类区分方向词（允许）和具体结果（禁止）。
5. 若 commentary 含进球词汇 + frame_desc 满足 §A 任一证据 → 全段进球叙述允许。
6. 若 commentary 含比分数字 + 该数字未在 score 字段出现 → 编造（即使其他 §A 证据满足）。

# 输出要求

- 严格输出 JSON 对象，无 markdown 围栏
- fabrications 列表每条短句直接复述被判编造的那段话
- 无编造时返回 {"factually_grounded": true, "fabrications": []}"""


def verify_commentary(
    *,
    client: Any,
    model: str,
    commentary: str,
    frame_descriptions: list[dict[str, Any]],
    timeout: float = 30.0,
) -> tuple[bool, list[str]]:
    """Verify commentary factual grounding against frame descriptions.

    Returns (should_emit, fabrications).
    - should_emit=True when commentary is grounded (or verifier failed open).
    - fabrications: list of identified fabricated facts (empty if grounded).

    Fail-open semantics: any verifier error (parse error, API timeout)
    returns should_emit=True so a broken verifier doesn't silence good
    commentary. This is recoverable; over-silencing is not.
    """
    if not commentary or len(commentary.strip()) <= 12:
        # Already short / empty — short-circuit branch already silenced it.
        return True, []

    user_payload = {
        "frame_descriptions": [
            {
                "frame_seq": fd.get("frame_seq"),
                "description": fd.get("description"),
                "event_type": fd.get("event_type"),
                "scene_type": fd.get("scene_type"),
                "score": fd.get("score"),
            }
            for fd in frame_descriptions
        ],
        "commentary": commentary,
    }

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            temperature=0,
            extra_body={"enable_thinking": False},
            timeout=timeout,
        )
        text = resp.choices[0].message.content.strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-z]*\n?|```$", "", text, flags=re.MULTILINE).strip()
        result = json.loads(text)
        grounded = bool(result.get("factually_grounded", True))
        fabs = result.get("fabrications") or []
        if not isinstance(fabs, list):
            fabs = []
        return grounded, [str(f) for f in fabs]
    except (json.JSONDecodeError, KeyError, ValueError, AttributeError, Exception):
        # Fail open. A broken verifier should not silence valid commentary.
        return True, []


def should_emit_commentary(
    *,
    client: Any,
    model: str,
    commentary: str,
    frame_descriptions: list[dict[str, Any]],
    role: str = "",
    timeout: float = 30.0,
) -> tuple[bool, list[str]]:
    """Top-level gate: V-up-3 + LLM verifier + deterministic evidence override.

    Returns (should_emit, residual_fabrications).
    """
    # Layer 1: V-up-3 ROLE-aware spoiler check (deterministic, fail-closed)
    role_allowed, role_reason = check_role_spoiler(role, commentary)
    if not role_allowed:
        return False, [role_reason or "role_spoiler"]

    # Layer 2: LLM verifier (existing)
    grounded, fabs = verify_commentary(
        client=client, model=model,
        commentary=commentary, frame_descriptions=frame_descriptions,
        timeout=timeout,
    )
    if grounded:
        return True, []
    # Layer 3: deterministic evidence override (existing)
    overridden, remaining = apply_evidence_override(
        commentary=commentary,
        frame_descriptions=frame_descriptions,
        fabrications=fabs,
    )
    return overridden, remaining
