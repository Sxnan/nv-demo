"""Parse LLM's structured commentary output.

Expected format:
    ROLE: <role label>
    REASONING: <1-2 sentences>
    ANCHOR_MS: <integer>
    COMMENTARY: <commentary text, possibly multi-line>

Tolerant to: missing fields, markdown fences, multi-line commentary,
non-integer anchor_ms, completely free-form responses.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from nv_demo.commentary.role_classifier import ALL_ROLES, ROLE_EVENT


_FENCE_RE = re.compile(r"^```[a-z]*\n?|```$", flags=re.MULTILINE)
_LABEL_RE = re.compile(r"^(ROLE|REASONING|ANCHOR_MS|COMMENTARY)\s*:\s*", flags=re.MULTILINE)


@dataclass
class ParsedCommentary:
    role: str
    reasoning: str
    anchor_ms: Optional[int]
    commentary: str
    parse_ok: bool  # True iff all required fields parsed cleanly


def parse_structured_output(raw: str) -> ParsedCommentary:
    """Parse LLM raw output into structured fields.

    Returns ParsedCommentary; never raises. Falls back gracefully on
    malformed input. Caller checks `parse_ok` to decide if fallback
    anchor / role logic should kick in.
    """
    if not raw:
        return ParsedCommentary(
            role=ROLE_EVENT, reasoning="", anchor_ms=None,
            commentary="", parse_ok=False,
        )

    # Strip markdown fences
    text = _FENCE_RE.sub("", raw).strip()

    # Split by labels: find all label positions then carve out content
    label_positions = []
    for m in _LABEL_RE.finditer(text):
        label_positions.append((m.start(), m.end(), m.group(1)))

    if not label_positions:
        # No labels found — treat entire text as commentary
        return ParsedCommentary(
            role=ROLE_EVENT, reasoning="", anchor_ms=None,
            commentary=text, parse_ok=False,
        )

    fields: dict[str, str] = {}
    for i, (start, content_start, name) in enumerate(label_positions):
        end = label_positions[i + 1][0] if i + 1 < len(label_positions) else len(text)
        fields[name] = text[content_start:end].strip()

    role = fields.get("ROLE", "").strip()
    reasoning = fields.get("REASONING", "").strip()
    anchor_raw = fields.get("ANCHOR_MS", "").strip()
    commentary = fields.get("COMMENTARY", "").strip()

    # Role validation
    role_ok = role in ALL_ROLES
    if not role_ok:
        role = ROLE_EVENT  # default

    # Anchor parsing
    anchor_ms: Optional[int] = None
    anchor_ok = False
    if anchor_raw:
        try:
            anchor_ms = int(anchor_raw)
            anchor_ok = True
        except ValueError:
            anchor_ms = None

    # ROLE and ANCHOR_MS both required for parse_ok
    parse_ok = role_ok and anchor_ok and "COMMENTARY" in fields

    return ParsedCommentary(
        role=role, reasoning=reasoning,
        anchor_ms=anchor_ms, commentary=commentary,
        parse_ok=parse_ok,
    )
