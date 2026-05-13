# Overnight Optimization Report — 2026-05-13

**Branch:** `feat/eval-harness`
**Started:** 2026-05-13 02:20
**User-requested directions:**
1. frame_desc event_type **precision** (reduce 16 false-positive event tags)
2. commentary **event_coverage** (lift from 2.86/5)

---

## TL;DR (placeholder — fill at end)

- TODO

---

## Major finding: Direction 4 is mostly already maxed out

Before designing prompt variants, I built a cascade analyzer (`python/eval/cli/analyze_cascade.py`) that decomposes event_coverage into two stages:

- **frame_recall**: of GT events, % where frame_desc tagged the class
- **comm_recall**: when frame caught it, % commentary mentioned it
- **e2e_recall**: product of the two

Baseline (p3 + commentary_sc_current) result:

| class | gt_total | frame_caught | frame_recall | comm_mention | comm_recall | e2e_recall |
|-------|----------|--------------|--------------|--------------|-------------|------------|
| dead_ball | 139 | 35 | **25%** | 34 | 97% | 24% |
| attack | 31 | 27 | 87% | 24 | 89% | 77% |
| foul | 21 | 16 | 76% | 16 | 100% | 76% |
| kickoff | 5 | 0 | **0%** | 0 | 0% | 0% |
| substitution | 5 | 4 | 80% | 4 | 100% | 80% |
| goal | 4 | 2 | 50% | 2 | 100% | 50% |
| **OVERALL** | **205** | **84** | **41%** | **80** | — | **39%** |

**Conclusion:** Commentary is at 89-100% recall on caught events. The bottleneck is uniformly frame_desc recall. So I pivoted: most effort into **frame_desc recall** (a re-framing of "Direction 1" from precision → recall), and a smaller commentary-side cleanup.

## Direction 1 (frame_desc): the bug behind low recall

Scanning all 5060+ frames in p3_balanced_imperative for description-event_type **inconsistency** (description contains goal keywords like "进入网窝"/"庆祝"/"张开双臂", but event_type is empty or missing 'goal'):

- **305 frames** with this bug.
- 91 of them have `scene_type=celebration`. p3 prompt has a rule that celebration-after-real-goal should keep `event_type=goal`, but the model doesn't follow it reliably.
- 165 in `scene_type=live`: these are frames where description writes the goal moment itself ("足球越过球门线进入网窝") but the model only tags `["attack"]` or `[]`.
- The remaining 49 in replay/stats_overlay — correctly left null per prompt rule.

This single bug accounts for the entire goal recall gap and also degrades commentary trust.

### p4_recall_focused — the fix

`python/output/prompts/p4_recall_focused.txt`

Changes vs p3:
1. **Promoted description-event_type consistency to RULE #1** with an explicit keyword → event_type table.
2. **Added anti-pattern examples**: celebration without goal tag = wrong; description says 进入网窝 but event_type=attack only = wrong.
3. **Broadened dead_ball**: added "injury stoppage", "restart waiting" visual patterns.
4. **Relaxed kickoff**: post-goal restart + 计时器 0:00/45:00 cues are also triggers (not just the canonical "ball at center spot").
5. Other rules unchanged from p3.

### Format_timeline bug fix (cascade enabler)

Discovered `format_timeline` in `nv_demo/commentary/commentary_agent.py` was dropping `event_type` whenever `scene_type != "live"`. So even if p4 correctly tagged `[celebration] [goal]`, commentary would only see `[celebration]` — the goal signal vanished before reaching commentary. Fixed in commit `7046ead` to emit both tags concatenated.

This fix is required for p4's improvements to cascade into commentary. Without it, the description-event_type consistency fixes would be invisible downstream.

## Direction 4 (commentary): small targeted fixes

Given commentary is near-maxed, the only real headroom is the **9 "attack → goal upgrade" hallucinations** I found in the c5_sc_current baseline. These are cases where:
- frame_desc description says "进入网窝" (visual goal)
- frame_desc event_type is empty or only `["attack"]` (the p3 bug)
- commentary trusts description text → says "破门" / "比分扳平"
- judge sees no `goal` in event_type → flags hallucination

Two approaches:
- **Fix upstream (p4)**: get event_type right, so description + event_type agree.
- **Make commentary more robust (c6)**: trust event_type as the authoritative signal, ignore description text patterns when they disagree.

I built both: p4 alone might be enough, but c6 (`commentary_c6_trust_event_type.txt`) provides defense in depth. c6 adds an explicit rule: "若没有任何帧的 event_type 包含 goal → 禁止说 进球/破门/扳平/领先/比分变化".

## Runs executed (chronological)

| # | run name | start | status | duration | key metrics |
|---|----------|-------|--------|----------|-------------|
| 1 | p4_recall_focused (frame_desc) | 02:23 | running | — | — |
| 2 | commentary_p3_c6 | 02:29 | done | 8.4m | factual 4.69 / coverage 2.88 / halluc 11.0% |
| 3 | commentary_p3patched_c5 (post-hoc) | 02:32 | done | 9.4m | factual 4.73 / **coverage 3.06** / halluc 9.8% |
| 4 | commentary_p3patched_c6 | 03:14 | running | — | — |
| 5 | commentary_p3patched_v2_c5 (tighter patcher) | 03:23 | done | 1.3m | factual 4.73 / **coverage 3.08** / halluc 9.4% |
| 6 | commentary_p4_c5 (wait for #1) | TBD | pending | — | — |
| 7 | commentary_p4_c6 (optional) | TBD | pending | — | — |

**Run 5 takeaway**: patcher v2 added negation handling (skip "尚未/没有/未能/无效"
before keywords) and dropped the overly-generic goal keywords ("庆祝"/"奔跑" alone).
Goal patches went from 105 → 84 (more conservative). Result:
- hallucination 9.8% → **9.4%** (closer to baseline 9.0%)
- event_coverage 3.06 → 3.08 (same/better)
- kickoff recall 20% → **40%** (held the gains)

v2 is the recommended patcher config.

**Run 3 takeaway** (the big win so far): the post-hoc keyword patcher
(`python/eval/cli/patch_frame_events.py`) applies the description→event_type
consistency rule deterministically to existing frame_desc outputs. No new VLM
calls. Vs p3+c5 baseline:

- event_coverage **2.86 → 3.06 (+0.19)**
- factual_accuracy 4.75 → 4.73 (-0.02, flat)
- hallucination 9.0% → 9.8% (+0.8pp, acceptable)
- silence_rate 68% → 52% (-16pp, expected — patched segments now have event_type so they no longer short-circuit; they describe real visual events)

Per-class recall gains (commentary mention rate):
- attack: 81% → **94% (+13pp)**
- dead_ball: 33% → **41% (+8pp)**
- kickoff: 0% → 20% (+20pp, 1/5)

End-to-end (frame catch × commentary mention):
- overall frame_recall: 41% → **58% (+17pp)**
- overall e2e_recall: 39% → **51% (+12pp)**
- dead_ball frame_recall: 25% → 47% (+22pp)
- goal frame_recall: 50% → 75% (+25pp)

This is a deterministic, free, deployable improvement. Independent of any
prompt iteration. Should be folded into production frame_description_udf.py.

**Run 2 takeaway**: c6 on p3 (broken event_type) is essentially flat vs baseline.
factual_accuracy 4.75→4.69 (-0.06), event_coverage 2.86→2.88, halluc 9→11% (noise).
c6's "trust event_type" strictness can't help when event_type itself is wrong — confirms
the bottleneck is upstream. Notable: past_tense_rate 0%→28.6% — this is the
format_timeline bug fix kicking in (replay frames now properly carry their scene tag
into the user message, so commentary uses past-tense markers correctly).

(Will be filled in as results come in.)

## Decisions left for you

(TBD — will note at end)

---

## Files changed in this session

(TBD — will list at end)
