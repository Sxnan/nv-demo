# -*- coding: utf-8 -*-
"""SSE parser + cue aggregation tests.

Two layers of verification:
  1. Synthetic byte input — exercise edge cases (CRLF, comments, partial chunks)
  2. Real fixture — end-to-end on cosyvoice_sse_happy.bin captured by Phase 1 PoC
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from nv_demo.tts.sse_parser import (
    SSEEvent,
    aggregate_to_sentence_cues,
    aggregate_to_word_cues,
    collect_audio_url,
    collect_pcm_chunks,
    find_sentence_end,
    parse_sse_stream,
)
from nv_demo.tts.types import Cue


FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"


def _lines(blob: bytes):
    """Mimic requests.iter_lines(delimiter=b'\\n') — no trailing newline."""
    return blob.split(b"\n")


# ───────────── Layer 1: synthetic byte input edge cases ─────────────

class TestParseSseStream:
    def test_basic_event_block(self):
        sse = b'event:result\ndata:{"output":{"type":"sentence-end"}}\n\n'
        events = list(parse_sse_stream(_lines(sse)))
        assert len(events) == 1
        assert events[0].event == "result"
        assert events[0].data == {"output": {"type": "sentence-end"}}

    def test_id_lines_are_dropped_not_polluting_data(self):
        """Bug we hit in PoC — 'id:1' was being appended into data_lines,
        making JSON parse fail. Regression guard."""
        sse = (
            b"id:1\n"
            b"event:result\n"
            b"data:{\"output\":{\"x\":1}}\n"
            b"\n"
        )
        events = list(parse_sse_stream(_lines(sse)))
        assert len(events) == 1
        assert events[0].data == {"output": {"x": 1}}
        # No "_raw" fallback (which would mean JSON parse failed)
        assert "_raw" not in events[0].data

    def test_comment_lines_starting_with_colon_are_ignored(self):
        sse = (
            b":HTTP_STATUS/200\n"
            b"event:result\n"
            b":another comment\n"
            b"data:{\"k\":\"v\"}\n"
            b"\n"
        )
        events = list(parse_sse_stream(_lines(sse)))
        assert len(events) == 1
        assert events[0].data == {"k": "v"}

    def test_crlf_line_endings_are_tolerated(self):
        # Each line gets \r appended by requests.iter_lines on CRLF servers
        sse = (
            b"event:result\r\n"
            b"data:{\"x\":1}\r\n"
            b"\r\n"
        )
        events = list(parse_sse_stream(_lines(sse)))
        assert len(events) == 1
        assert events[0].data == {"x": 1}

    def test_multiple_events_separated_by_blank_lines(self):
        sse = (
            b"event:result\n"
            b"data:{\"a\":1}\n"
            b"\n"
            b"event:result\n"
            b"data:{\"b\":2}\n"
            b"\n"
        )
        events = list(parse_sse_stream(_lines(sse)))
        assert len(events) == 2
        assert events[0].data == {"a": 1}
        assert events[1].data == {"b": 2}

    def test_invalid_json_falls_back_to_raw(self):
        sse = b"event:result\ndata:not valid json\n\n"
        events = list(parse_sse_stream(_lines(sse)))
        assert len(events) == 1
        assert events[0].data == {"_raw": "not valid json"}

    def test_data_field_optional_leading_space_stripped(self):
        # Per RFC: 'data: {...}' (space) and 'data:{...}' (no space) both valid;
        # one leading space is stripped.
        sse_with_space = b"event:r\ndata: {\"x\":1}\n\n"
        events = list(parse_sse_stream(_lines(sse_with_space)))
        assert events[0].data == {"x": 1}

    def test_event_field_defaults_to_message(self):
        sse = b"data:{\"x\":1}\n\n"
        events = list(parse_sse_stream(_lines(sse)))
        assert events[0].event == "message"

    def test_terminal_event_without_blank_line_still_emitted(self):
        sse = b"event:result\ndata:{\"x\":1}\n"  # no trailing \n\n
        events = list(parse_sse_stream(_lines(sse)))
        assert len(events) == 1


# ───────────── Layer 2: aggregation algorithms ─────────────

class TestAggregateToSentenceCues:
    def _word(self, text, begin_index, begin_time, end_time):
        return {
            "text": text,
            "begin_index": begin_index,
            "end_index": begin_index + len(text),
            "begin_time": begin_time,
            "end_time": end_time,
        }

    def test_two_sentences_separated_by_period(self):
        text = "你好世界。再见。"
        words = [
            self._word("你", 0, 100, 200),
            self._word("好", 1, 200, 300),
            self._word("世", 2, 300, 400),
            self._word("界", 3, 400, 500),
            # punctuation 。 at index 4
            self._word("再", 5, 600, 700),
            self._word("见", 6, 700, 800),
            # punctuation 。 at index 7
        ]
        cues = aggregate_to_sentence_cues(words, text)
        assert len(cues) == 2
        assert cues[0] == Cue(begin_ms=100, end_ms=500, text="你好世界。")
        assert cues[1] == Cue(begin_ms=600, end_ms=800, text="再见。")

    def test_handles_question_and_exclamation_marks(self):
        text = "什么？真的！好的。"
        words = [
            self._word("什", 0, 0, 100),
            self._word("么", 1, 100, 200),
            self._word("真", 3, 300, 400),
            self._word("的", 4, 400, 500),
            self._word("好", 6, 600, 700),
            self._word("的", 7, 700, 800),
        ]
        cues = aggregate_to_sentence_cues(words, text)
        assert len(cues) == 3
        assert cues[0].text == "什么？"
        assert cues[1].text == "真的！"
        assert cues[2].text == "好的。"

    def test_no_punctuation_returns_single_cue_for_whole_text(self):
        text = "没有标点的整段"
        words = [
            self._word(c, i, i * 100, (i + 1) * 100)
            for i, c in enumerate(text)
        ]
        cues = aggregate_to_sentence_cues(words, text)
        assert len(cues) == 1
        assert cues[0].text == "没有标点的整段"
        assert cues[0].begin_ms == 0
        assert cues[0].end_ms == 700

    def test_empty_words_returns_empty(self):
        assert aggregate_to_sentence_cues([], "随便文本") == []

    def test_empty_text_returns_empty(self):
        words = [{"text": "x", "begin_index": 0, "end_index": 1, "begin_time": 0, "end_time": 100}]
        assert aggregate_to_sentence_cues(words, "") == []

    def test_commas_do_not_split(self):
        """Commas / 顿号 should NOT trigger a new cue (avoids 1-2 word cues
        flashing on screen too fast)."""
        text = "前半句，后半句。"
        words = [
            self._word("前", 0, 0, 100),
            self._word("半", 1, 100, 200),
            self._word("句", 2, 200, 300),
            # comma at index 3
            self._word("后", 4, 400, 500),
            self._word("半", 5, 500, 600),
            self._word("句", 6, 600, 700),
        ]
        cues = aggregate_to_sentence_cues(words, text)
        assert len(cues) == 1
        assert cues[0].text == "前半句，后半句。"


class TestAggregateToWordCues:
    def test_one_cue_per_word(self):
        words = [
            {"text": "你", "begin_time": 0, "end_time": 100},
            {"text": "好", "begin_time": 100, "end_time": 200},
        ]
        cues = aggregate_to_word_cues(words)
        assert len(cues) == 2
        assert cues[0] == Cue(0, 100, "你")
        assert cues[1] == Cue(100, 200, "好")

    def test_skips_words_missing_required_fields(self):
        words = [
            {"text": "ok", "begin_time": 0, "end_time": 100},
            {"text": "missing_end"},  # malformed
            {"text": "", "begin_time": 200, "end_time": 300},  # empty text
        ]
        cues = aggregate_to_word_cues(words)
        assert len(cues) == 1
        assert cues[0].text == "ok"


# ───────────── Layer 3: real fixture end-to-end ─────────────

class TestRealFixture:
    """Verify the full pipeline on a real captured SSE byte stream."""

    @pytest.fixture
    def fixture_bytes(self):
        path = FIXTURE_DIR / "cosyvoice_sse_happy.bin"
        if not path.exists():
            pytest.skip(f"Fixture not present (run cosyvoice_smoke.py to regenerate): {path}")
        return path.read_bytes()

    def test_parses_many_events(self, fixture_bytes):
        events = list(parse_sse_stream(_lines(fixture_bytes)))
        # Phase 1 PoC observed ~80 events (1 sentence-begin + ~78 sentence-synthesis + 1 sentence-end)
        assert 50 < len(events) < 200

    def test_event_types_present(self, fixture_bytes):
        events = list(parse_sse_stream(_lines(fixture_bytes)))
        types = {ev.data.get("output", {}).get("type") for ev in events
                 if isinstance(ev.data, dict)}
        # Strip None (events without output.type, e.g. the final usage-only event)
        types.discard(None)
        assert "sentence-begin" in types
        assert "sentence-synthesis" in types
        assert "sentence-end" in types

    def test_pcm_collection_yields_substantial_audio(self, fixture_bytes):
        events = list(parse_sse_stream(_lines(fixture_bytes)))
        pcm = collect_pcm_chunks(events)
        # 12s audio * 24000Hz * 1ch * 2 bytes ≈ 576KB; allow ±20%
        assert 400_000 < len(pcm) < 800_000

    def test_audio_url_is_present(self, fixture_bytes):
        events = list(parse_sse_stream(_lines(fixture_bytes)))
        url = collect_audio_url(events)
        assert url is not None
        assert "dashscope-result" in url
        assert ".wav" in url

    def test_sentence_end_carries_words(self, fixture_bytes):
        events = list(parse_sse_stream(_lines(fixture_bytes)))
        result = find_sentence_end(events)
        assert result is not None
        words, original_text = result
        assert len(words) > 50  # 100-char input → ~100 words
        # All words have required keys
        for w in words[:5]:
            assert "begin_time" in w
            assert "end_time" in w
            assert "begin_index" in w
            assert "text" in w

    def test_sentence_end_aggregation_yields_multiple_sentences(self, fixture_bytes):
        events = list(parse_sse_stream(_lines(fixture_bytes)))
        result = find_sentence_end(events)
        assert result is not None
        words, original_text = result
        cues = aggregate_to_sentence_cues(words, original_text)
        # Original text has 3 句号 → expect 3 cues
        assert len(cues) == 3
        # Cues should be in chronological order
        for i in range(len(cues) - 1):
            assert cues[i].end_ms <= cues[i + 1].begin_ms + 100  # allow 100ms jitter
        # Last cue ends within ±1s of audio duration (PoC observed 11800ms vs 11850ms wav)
        assert 10_000 < cues[-1].end_ms < 13_000
