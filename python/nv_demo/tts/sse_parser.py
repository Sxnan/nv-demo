# -*- coding: utf-8 -*-
"""dashscope CosyVoice SSE chunk 解析 + cue 聚合。

Pure Python，无外部依赖（除 dataclass）。可脱离 PyFlink 单测。

CosyVoice SSE 真实格式（Phase 1 PoC 实测发现）：

    id:1
    event:result
    :HTTP_STATUS/200          ← SSE comment, ignore
    data:{"output":{"sentence":{"words":[...],"index":0},"audio":{"data":"BASE64..."},...}}
    <blank line>

每个 audio chunk 是 mini-WAV（RIFF/WAVE header + tiny data chunk）。整段音频
返回**单个** sentence-end 事件，sentence.words[] 是整段所有字符的字级时间戳，
original_text 是整段文本（含标点）。

Provider 内必须按 [。！？!?] 切分 original_text，用 words[].begin_index/end_index
匹配回原文字符位置，聚合每子句的 begin_time / end_time 形成句级 Cue。
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from typing import Iterable, Iterator, List, Optional, Tuple

from nv_demo.tts.types import Cue
from nv_demo.tts.audio_utils import extract_pcm_from_wav


# 中英文句末标点。逗号 / 顿号视为子句内停顿，不切分（避免字幕过短）。
_SENTENCE_BOUNDARY = re.compile(r"([。！？!?])")


@dataclass(frozen=True)
class SSEEvent:
    """单个 SSE 事件。data 是已解析的 JSON dict（解析失败时为 {'_raw': str}）。"""
    event: str
    data: dict


def parse_sse_stream(line_iter: Iterable[bytes]) -> Iterator[SSEEvent]:
    """SSE parser for dashscope. Frame format observed in Phase 1 PoC:

        id:N
        event:result
        :HTTP_STATUS/200          ← SSE comment (':' prefix), ignore per spec
        data:{...JSON...}
        <blank line>

    Per RFC 6202: lines starting with ':' are comments; 'id:' / 'retry:' are
    metadata fields the parser silently drops (NOT data — that was the original
    bug where 'id:1' polluted JSON payload).

    Tolerant to \\r\\n line endings (`requests.iter_lines(delimiter=b"\\n")`
    leaves a trailing \\r on each line if the server uses CRLF).
    """
    cur_event = "message"
    cur_data_lines: list[str] = []

    def _emit() -> Optional[SSEEvent]:
        if not cur_data_lines:
            return None
        payload = "\n".join(cur_data_lines)
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            parsed = {"_raw": payload}
        return SSEEvent(event=cur_event, data=parsed)

    for raw in line_iter:
        line = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else raw
        line = line.rstrip("\r")
        if not line:
            ev = _emit()
            if ev is not None:
                yield ev
            cur_event = "message"
            cur_data_lines = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            cur_event = line[len("event:"):].strip()
        elif line.startswith("data:"):
            v = line[len("data:"):]
            if v.startswith(" "):
                v = v[1:]
            cur_data_lines.append(v)
        # id:, retry:, unknown fields → drop silently
    ev = _emit()
    if ev is not None:
        yield ev


def collect_pcm_chunks(events: Iterable[SSEEvent]) -> bytes:
    """Pull PCM data from each event's output.audio.data (base64 mini-WAV).

    Returns concatenated raw PCM bytes (RIFF headers stripped). Caller must
    wrap_pcm_as_wav() to get a playable file.

    Empty audio.data fields are skipped (sentence-begin / sentence-end events
    typically have empty audio.data).
    """
    pcm_parts: list[bytes] = []
    for ev in events:
        out = ev.data.get("output") if isinstance(ev.data, dict) else None
        if not isinstance(out, dict):
            continue
        audio = out.get("audio")
        if not isinstance(audio, dict):
            continue
        b64 = audio.get("data")
        if not b64:
            continue
        try:
            decoded = base64.b64decode(b64)
        except Exception:
            continue
        # Each chunk is a mini-WAV — strip RIFF/WAVE header to get raw PCM
        pcm = extract_pcm_from_wav(decoded)
        if pcm is None:
            # Not a WAV — assume raw PCM
            pcm = decoded
        pcm_parts.append(pcm)
    return b"".join(pcm_parts)


def collect_audio_url(events: Iterable[SSEEvent]) -> Optional[str]:
    """Find the final audio.url (signed OSS URL) from the SSE stream.

    Provider doesn't need this for normal operation (SSE PCM is byte-identical
    to URL download per Phase 1 PoC), but useful for diagnostics / fallback.
    """
    last_url: Optional[str] = None
    for ev in events:
        out = ev.data.get("output") if isinstance(ev.data, dict) else None
        if not isinstance(out, dict):
            continue
        audio = out.get("audio")
        if isinstance(audio, dict) and audio.get("url"):
            last_url = audio["url"]
    return last_url


def find_sentence_end(events: Iterable[SSEEvent]) -> Optional[Tuple[List[dict], str]]:
    """Find the sentence-end event and return (words[], original_text).

    Returns None if no sentence-end event was found, or if it has no words.
    CosyVoice emits exactly one sentence-end per request with the full text.
    """
    for ev in events:
        out = ev.data.get("output") if isinstance(ev.data, dict) else None
        if not isinstance(out, dict):
            continue
        if out.get("type") != "sentence-end":
            continue
        sentence = out.get("sentence") or {}
        words = sentence.get("words") or []
        original_text = out.get("original_text") or ""
        if words:
            return list(words), original_text
    return None


def aggregate_to_sentence_cues(words: List[dict], original_text: str) -> List[Cue]:
    """Split `original_text` by [。！？!?] and aggregate words[] into per-sentence Cues.

    `words[i]` shape: {"text": str, "begin_index": int, "end_index": int,
                       "begin_time": int (ms), "end_time": int (ms)}

    `begin_index` / `end_index` are character offsets into `original_text`
    (Phase 1 PoC verified: word "黄" at idx 0..1, "队" at 1..2 within the full
    100-char input). We map each sentence's char range to its words and take
    the first/last word's begin_time/end_time.

    Returns empty list if no boundary-bearing sentences map to any words
    (degenerate input). Sentence text includes its terminating punctuation.
    """
    if not words or not original_text:
        return []

    # re.split with capturing group keeps the punctuation tokens interleaved:
    #   "句一。句二。" → ["句一", "。", "句二", "。", ""]
    parts = _SENTENCE_BOUNDARY.split(original_text)

    cues: List[Cue] = []
    char_offset = 0
    i = 0
    while i < len(parts):
        text_part = parts[i]
        punct = parts[i + 1] if (i + 1) < len(parts) else ""
        sentence_text = (text_part + punct).strip()
        sentence_len = len(text_part) + len(punct)

        if sentence_text:
            sentence_start = char_offset
            sentence_end = char_offset + sentence_len
            in_sentence = [
                w for w in words
                if sentence_start <= w.get("begin_index", -1) < sentence_end
            ]
            if in_sentence:
                try:
                    begin_ms = int(round(float(in_sentence[0]["begin_time"])))
                    end_ms = int(round(float(in_sentence[-1]["end_time"])))
                except (KeyError, TypeError, ValueError):
                    pass
                else:
                    cues.append(Cue(begin_ms=begin_ms, end_ms=end_ms, text=sentence_text))

        char_offset += sentence_len
        i += 2
    return cues


def aggregate_to_word_cues(words: List[dict]) -> List[Cue]:
    """Per-word Cues for karaoke-style highlighting (M2 use case, not M1 default).

    Each word becomes one Cue. Useful for live caption / per-character reveal.
    """
    cues: List[Cue] = []
    for w in words:
        try:
            begin_ms = int(round(float(w["begin_time"])))
            end_ms = int(round(float(w["end_time"])))
            text = str(w.get("text", ""))
        except (KeyError, TypeError, ValueError):
            continue
        if text:
            cues.append(Cue(begin_ms=begin_ms, end_ms=end_ms, text=text))
    return cues
