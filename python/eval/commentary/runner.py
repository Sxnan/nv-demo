"""Commentary eval runner — uses production prompt pipeline (lookahead-aware).

Mirrors `nv_demo.commentary.commentary_agent._generate_action` for an offline
eval-friendly invocation:
  - Builds dual-segment prompt via production `_build_prompt_user_message`
  - Classifies recommended ROLE from (current, next) frame_descriptions
  - Sends structured-output instructions; parses ROLE/REASONING/ANCHOR_MS/COMMENTARY
  - Returns ParsedCommentary so the CLI can record role + anchor for analysis

Differences from production:
  - No prev_scripts/prev_frame_descs history (eval segments may not be
    contiguous; we keep history empty to isolate per-segment behavior)
  - No pending_questions/style_state (eval has no interactive commands)
  - No verifier chain (the eval judge fact-checks separately)
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from nv_demo.commentary.commentary_agent import (
    SYSTEM_PROMPT, format_timeline, estimate_segment_duration_s, CHARS_PER_SECOND,
    _build_prompt_user_message, _compute_fallback_anchor_ms,
)
from nv_demo.commentary.role_classifier import (
    classify_recommended_role, ROLE_QUIET,
)
from nv_demo.commentary.output_parser import (
    parse_structured_output, ParsedCommentary,
)
from eval.cache import VLMCache

_RETRY_BACKOFFS_SEC = (10, 30, 60, 120)


@dataclass
class CommentaryRunConfig:
    name: str = "commentary"
    model: str = "qwen3.6-plus"
    system_prompt: str = SYSTEM_PROMPT
    additional_kwargs: dict = field(default_factory=lambda: {
        "extra_body": {"enable_thinking": False},
    })


def commentary_cache_key(
    *,
    model: str,
    system_prompt: str,
    frame_descriptions: list[dict[str, Any]],
    next_frame_descriptions: Optional[list[dict[str, Any]]] = None,
    recommended_role: str = "",
) -> str:
    """Cache key includes lookahead and ROLE since they change the prompt."""
    h = hashlib.sha256()
    h.update(model.encode())
    h.update(b"\0")
    h.update(system_prompt.encode())
    h.update(b"\0")
    h.update(json.dumps(frame_descriptions, sort_keys=True, ensure_ascii=False).encode())
    h.update(b"\0")
    if next_frame_descriptions:
        h.update(json.dumps(next_frame_descriptions, sort_keys=True, ensure_ascii=False).encode())
    h.update(b"\0")
    h.update(recommended_role.encode())
    return h.hexdigest()


def _is_low_signal_pair(
    current_fds: list[dict[str, Any]],
    next_fds: Optional[list[dict[str, Any]]],
) -> bool:
    """True when neither current nor next segment has any event.

    Mirrors production `_generate_action`'s short-circuit: skip LLM only when
    truly nothing to say (current empty AND no lookahead content either).
    """
    cur_has_event = any(fd.get("event_type") for fd in current_fds)
    nxt_has_event = any(fd.get("event_type") for fd in (next_fds or []))
    return not cur_has_event and not nxt_has_event


@dataclass
class CommentaryRunResult:
    """Eval-side result that mirrors the OutputEvent dict in production."""
    commentary: str
    role: str
    anchor_ms: int
    reasoning: str = ""
    parse_ok: bool = True
    short_circuited: bool = False


def generate_commentary(
    *,
    client,
    config: CommentaryRunConfig,
    frame_descriptions: list[dict[str, Any]],
    segment_start_ts: str,
    segment_end_ts: str,
    cache: VLMCache,
    next_frame_descriptions: Optional[list[dict[str, Any]]] = None,
    short_circuit: bool = True,
) -> CommentaryRunResult:
    """Generate commentary for one segment using the production prompt pipeline.

    `next_frame_descriptions` provides the 1-step lookahead — pass the
    immediately following segment's frame_descriptions when available, or None
    for the last segment in a contiguous run.
    """
    # Short-circuit truly low-signal pairs.
    if short_circuit and _is_low_signal_pair(frame_descriptions, next_frame_descriptions):
        return CommentaryRunResult(
            commentary="", role=ROLE_QUIET, anchor_ms=0,
            reasoning="short_circuit:low_signal_pair",
            parse_ok=True, short_circuited=True,
        )

    # Recommend ROLE from (current, next) event densities.
    recommended_role = classify_recommended_role(
        frame_descriptions, next_frame_descriptions or [],
    )

    duration_s = estimate_segment_duration_s(
        segment_start_ts, segment_end_ts, frame_descriptions,
    )

    # Cache lookup includes lookahead + ROLE so cache stays valid when those change.
    key = commentary_cache_key(
        model=config.model, system_prompt=config.system_prompt,
        frame_descriptions=frame_descriptions,
        next_frame_descriptions=next_frame_descriptions,
        recommended_role=recommended_role,
    )
    cached = cache.get(key)
    if cached is not None:
        # Re-parse the cached raw text so role/anchor_ms stay consistent if
        # the parser logic evolved since the cache entry was written.
        raw = cached[0]["text"]
        parsed = parse_structured_output(raw)
        anchor_ms = _resolve_anchor(parsed, frame_descriptions, duration_s)
        return CommentaryRunResult(
            commentary=parsed.commentary, role=parsed.role, anchor_ms=anchor_ms,
            reasoning=parsed.reasoning, parse_ok=parsed.parse_ok,
            short_circuited=False,
        )

    user_message = _build_prompt_user_message(
        current_fds=frame_descriptions,
        next_fds=next_frame_descriptions or [],
        recommended_role=recommended_role,
        prev_scripts=[],
        prev_fds=[],
        style_state="",
        pending_questions=[],
        segment_duration_s=duration_s,
    )

    raw = _call_with_retry(client, config, user_message)
    cache.put(key, [{"text": raw}])

    parsed = parse_structured_output(raw)
    anchor_ms = _resolve_anchor(parsed, frame_descriptions, duration_s)
    return CommentaryRunResult(
        commentary=parsed.commentary, role=parsed.role, anchor_ms=anchor_ms,
        reasoning=parsed.reasoning, parse_ok=parsed.parse_ok,
        short_circuited=False,
    )


def _resolve_anchor(
    parsed: ParsedCommentary,
    current_fds: list[dict[str, Any]],
    duration_s: float,
) -> int:
    """Same fallback + clamping as production `_collect_action`."""
    if parsed.anchor_ms is None:
        return _compute_fallback_anchor_ms(current_fds)
    upper = max(0, int(duration_s * 1000) - 500)
    return max(0, min(int(parsed.anchor_ms), upper))


def _call_with_retry(client, config: CommentaryRunConfig, user_message: str) -> str:
    last_exc: Exception | None = None
    for i, backoff in enumerate((0,) + _RETRY_BACKOFFS_SEC):
        if backoff:
            print(f"[commentary] retrying after {type(last_exc).__name__} "
                  f"(attempt {i + 1}, sleep {backoff}s)", flush=True)
            time.sleep(backoff)
        try:
            resp = client.chat.completions.create(
                model=config.model,
                messages=[
                    {"role": "system", "content": config.system_prompt},
                    {"role": "user", "content": user_message},
                ],
                **config.additional_kwargs,
            )
            return resp.choices[0].message.content
        except Exception as e:
            last_exc = e
    raise RuntimeError(
        f"generate_commentary failed after {1 + len(_RETRY_BACKOFFS_SEC)} attempts"
    ) from last_exc
