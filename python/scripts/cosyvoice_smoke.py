# -*- coding: utf-8 -*-
"""CosyVoice REST + SSE smoke for M1 字幕嵌入任务.

验证 3 件事（按重要性排序）：

  1. POST /api/v1/services/audio/tts/SpeechSynthesizer + X-DashScope-SSE: enable
     端点真实性（旧 SDK 文档说"仅 WebSocket"，新 REST 文档说支持 SSE，矛盾必须实测）。

  2. SSE 流式 chunk 累计音频 == 同次响应里 audio.url 下载的最终音频 PCM 字节级一致
     （决定 Provider 是只用 SSE 还是要回退到 SDK callback）。

  3. words[] 字级时间戳合理：首字 begin_time≈0 ms，末字 end_time ≈ 总音频时长
     （AAS 量级 ±50ms 在 PoC 阶段可接受，校准留给 Phase 2 单测）。

副产物：把完整 SSE byte stream dump 成 fixture，给 Phase 2 sse_parser 单测当输入。

Usage:
    export BAILIAN_APIKEY=sk-...
    uv run python scripts/cosyvoice_smoke.py [--voice longanyang] [--text "..."]
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import requests


ENDPOINT = "https://dashscope.aliyuncs.com/api/v1/services/audio/tts/SpeechSynthesizer"
DEFAULT_TEXT = (
    "黄队前锋在禁区右侧获得绝佳射门机会。守门员奋力扑救，"
    "皮球擦着门柱飞出底线。这是本场比赛最危险的一次进攻。"
)
DEFAULT_VOICE = "longanyang"
DEFAULT_MODEL = "cosyvoice-v3-flash"
DEFAULT_SAMPLE_RATE = 24000
FIXTURE_DIR = Path(__file__).resolve().parent.parent / "tests" / "tts" / "fixtures"


@dataclass
class SSEEvent:
    """A single Server-Sent Event from dashscope.

    raw_data is the JSON-decoded payload (or {} if the server emitted text).
    """
    event: str
    raw_data: dict


def parse_sse_lines(line_iter: Iterator[bytes]) -> Iterator[SSEEvent]:
    """SSE parser for dashscope CosyVoice. Real frame format observed:

        id:N
        event:result
        :HTTP_STATUS/200          ← SSE comment (':' prefix), ignore
        data:{"output":{...}}
        <blank line>

    Per RFC: lines starting with ':' are comments; 'id:' / 'retry:' are
    metadata we don't need for parsing payload. Unknown line types are dropped
    (NOT appended to data — that was the bug where 'id:1' polluted JSON).
    """
    cur_event = "message"
    cur_data_lines: list[str] = []

    def _emit():
        if not cur_data_lines:
            return None
        payload = "\n".join(cur_data_lines)
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            parsed = {"_raw": payload}
        return SSEEvent(event=cur_event, raw_data=parsed)

    for raw in line_iter:
        line = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else raw
        # iter_lines may yield trailing \r if delimiter is \n only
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
            # Per SSE spec, data: value with optional one leading space. Don't
            # lstrip everything (whitespace inside JSON would survive).
            v = line[len("data:"):]
            if v.startswith(" "):
                v = v[1:]
            cur_data_lines.append(v)
        # id:, retry:, and unknown fields → drop silently
    ev = _emit()
    if ev is not None:
        yield ev


def _extract_pcm_data_from_wav(wav_bytes: bytes) -> bytes | None:
    """Strip RIFF/WAVE header and return only the data chunk payload.

    CosyVoice SSE returns each audio chunk as a self-contained mini-WAV
    (RIFF header + fmt chunk + tiny data chunk). To concat them into one
    playable WAV we need the raw PCM bytes only.
    """
    if len(wav_bytes) < 12 or wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        return None
    pos = 12
    while pos + 8 <= len(wav_bytes):
        chunk_id = wav_bytes[pos:pos + 4]
        chunk_size = int.from_bytes(wav_bytes[pos + 4:pos + 8], "little")
        if chunk_id == b"data":
            return wav_bytes[pos + 8:pos + 8 + chunk_size]
        pos += 8 + chunk_size + (chunk_size & 1)
    return None


def _wrap_pcm_as_wav(pcm: bytes, sample_rate: int, channels: int = 1, bits: int = 16) -> bytes:
    """Build a minimal RIFF/WAVE container around raw PCM bytes."""
    bytes_per_sample = bits // 8
    byte_rate = sample_rate * channels * bytes_per_sample
    block_align = channels * bytes_per_sample
    data_size = len(pcm)
    fmt_chunk = (
        b"fmt " + (16).to_bytes(4, "little")
        + (1).to_bytes(2, "little")              # PCM format
        + channels.to_bytes(2, "little")
        + sample_rate.to_bytes(4, "little")
        + byte_rate.to_bytes(4, "little")
        + block_align.to_bytes(2, "little")
        + bits.to_bytes(2, "little")
    )
    data_chunk = b"data" + data_size.to_bytes(4, "little") + pcm
    riff_size = 4 + len(fmt_chunk) + len(data_chunk)
    return b"RIFF" + riff_size.to_bytes(4, "little") + b"WAVE" + fmt_chunk + data_chunk


def call_sse(*, text: str, voice: str, api_key: str,
             model: str = DEFAULT_MODEL,
             sample_rate: int = DEFAULT_SAMPLE_RATE,
             instruction: str | None = None) -> tuple[bytes, list[SSEEvent], str | None]:
    """Send one TTS request, return (sse_pcm_concat, all_events, final_audio_url).

    sse_pcm_concat: raw PCM bytes (RIFF headers stripped from each mini-WAV chunk).
    Caller must wrap with _wrap_pcm_as_wav(...) to get playable WAV.
    final_audio_url may be None if the response carries audio inline only.
    instruction: natural-language emotion/style hint (e.g. "请用非常激昂的语气解说"),
        only effective for system voices marked Instruct=✅ (longanyang etc.).
    """
    # CRITICAL: dashscope CosyVoice puts ALL params under `input` — unlike
    # QwenTTS which splits input/parameters. Putting word_timestamp_enabled
    # under "parameters" silently fails (it gets ignored, defaults to false).
    input_payload = {
        "text": text,
        "voice": voice,
        "format": "wav",
        "sample_rate": sample_rate,
        "word_timestamp_enabled": True,
    }
    if instruction:
        # `instruction` (note: singular, NOT "instructions") — controls emotion,
        # speed, dialect for system voices that have Instruct=✅ in the voice
        # table. 100-char limit (Chinese counted as 2). Effective on longanyang
        # / longanhuan / longxiaochun_v3 etc.
        input_payload["instruction"] = instruction
    payload = {"model": model, "input": input_payload}
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "X-DashScope-SSE": "enable",
        "Accept": "text/event-stream",
    }

    print(f"[smoke] POST {ENDPOINT}")
    print(f"[smoke]   model={model} voice={voice} sr={sample_rate}")
    print(f"[smoke]   text={text!r}")

    pcm_chunks: list[bytes] = []
    raw_audio_chunks_count = 0
    chunk_was_wav = 0
    final_url: str | None = None
    events: list[SSEEvent] = []
    raw_dump = io.BytesIO()

    t0 = time.perf_counter()
    with requests.post(ENDPOINT, json=payload, headers=headers,
                       stream=True, timeout=60) as resp:
        print(f"[smoke] HTTP status: {resp.status_code}")
        print(f"[smoke] Content-Type: {resp.headers.get('Content-Type', '?')}")
        if resp.status_code != 200:
            body = resp.text[:2000]
            print(f"[smoke] body (first 2KB): {body}")
            raise RuntimeError(f"HTTP {resp.status_code}")

        # dashscope SSE delimits events by blank lines; iter_lines splits on \n.
        # We tee into raw_dump so we can save a fixture for unit tests.
        def line_iter_with_dump() -> Iterator[bytes]:
            for chunk in resp.iter_lines(decode_unicode=False, delimiter=b"\n"):
                # iter_lines strips the delimiter; rebuild for the dump
                raw_dump.write(chunk + b"\n")
                yield chunk

        for ev in parse_sse_lines(line_iter_with_dump()):
            events.append(ev)
            output = (ev.raw_data or {}).get("output", {}) if isinstance(ev.raw_data, dict) else {}
            # Audio chunk: base64 inside output.audio.data on each result event
            audio = output.get("audio") if isinstance(output, dict) else None
            if isinstance(audio, dict):
                data_b64 = audio.get("data")
                if data_b64:
                    try:
                        decoded = base64.b64decode(data_b64)
                        raw_audio_chunks_count += 1
                        # CosyVoice wraps each chunk as a mini-WAV (RIFF header
                        # + tiny data chunk). Strip header so we can concat
                        # multiple chunks into one playable WAV.
                        pcm = _extract_pcm_data_from_wav(decoded)
                        if pcm is not None:
                            chunk_was_wav += 1
                            pcm_chunks.append(pcm)
                        else:
                            # Not a WAV — assume raw PCM
                            pcm_chunks.append(decoded)
                    except Exception as exc:
                        print(f"[smoke] WARN base64 decode failed on event {len(events)}: {exc!r}")
                # Final audio URL appears at end of stream
                url = audio.get("url")
                if url:
                    final_url = url
            # Some implementations put url at output.audio_url
            if not final_url:
                url = output.get("audio_url") if isinstance(output, dict) else None
                if url:
                    final_url = url

    elapsed = time.perf_counter() - t0
    print(f"[smoke] SSE done in {elapsed:.2f}s — {len(events)} events, "
          f"{raw_audio_chunks_count} audio chunks ({chunk_was_wav} were WAV-wrapped)")

    sse_pcm = b"".join(pcm_chunks)

    # Save raw SSE dump as fixture for Phase 2 unit tests
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    fixture_path = FIXTURE_DIR / "cosyvoice_sse_full.bin"
    fixture_path.write_bytes(raw_dump.getvalue())
    print(f"[smoke] Wrote SSE fixture → {fixture_path} ({raw_dump.tell()} bytes)")

    return sse_pcm, events, final_url


def probe_wav_duration_ms(wav_bytes: bytes) -> int | None:
    """Parse RIFF/WAVE header to compute duration in ms. Returns None on parse error."""
    if len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        return None
    pos = 12
    fmt = None
    data_size = None
    while pos + 8 <= len(wav_bytes):
        chunk_id = wav_bytes[pos:pos + 4]
        chunk_size = int.from_bytes(wav_bytes[pos + 4:pos + 8], "little")
        if chunk_id == b"fmt ":
            channels = int.from_bytes(wav_bytes[pos + 10:pos + 12], "little")
            sample_rate = int.from_bytes(wav_bytes[pos + 12:pos + 16], "little")
            bits_per_sample = int.from_bytes(wav_bytes[pos + 22:pos + 24], "little")
            fmt = (channels, sample_rate, bits_per_sample)
        elif chunk_id == b"data":
            data_size = chunk_size
        pos += 8 + chunk_size + (chunk_size & 1)
    if fmt is None or data_size is None:
        return None
    channels, sample_rate, bits = fmt
    bytes_per_sample = bits // 8
    n_frames = data_size // (channels * bytes_per_sample)
    return int(n_frames * 1000 / sample_rate)


def extract_cues(events: list[SSEEvent]) -> list[tuple[int, int, str]]:
    """Pull (begin_ms, end_ms, sentence_text) from sentence-end events.

    Per official docs (cosyvoice non-realtime API):
      output.type = "sentence-end"
      output.sentence.words = [{text, begin_index, end_index, begin_time, end_time}, ...]
      output.original_text = full input chunk for this sentence

    sentence-begin events also carry words=[] (no timing), skip.
    """
    cues: list[tuple[int, int, str]] = []
    for ev in events:
        out = (ev.raw_data or {}).get("output", {}) if isinstance(ev.raw_data, dict) else {}
        if not isinstance(out, dict):
            continue
        if out.get("type") != "sentence-end":
            continue
        sentence = out.get("sentence") or {}
        words = sentence.get("words") or []
        if not words:
            continue
        try:
            begin_ms = int(round(float(words[0]["begin_time"])))
            end_ms = int(round(float(words[-1]["end_time"])))
        except (KeyError, TypeError, ValueError):
            continue
        text = out.get("original_text") or "".join(str(w.get("text", "")) for w in words)
        cues.append((begin_ms, end_ms, text))
    return cues


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice", default=os.environ.get("SMOKE_VOICE", DEFAULT_VOICE))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument("--instruction", default=None,
                        help="Emotion/style hint, e.g. '请用非常激昂的语气解说一段精彩的足球比赛'")
    parser.add_argument("--out", default="/tmp/cosyvoice_smoke_sse.wav",
                        help="Path to write the wrapped WAV output")
    parser.add_argument("--no-download-check", action="store_true",
                        help="Skip downloading audio.url and comparing PCM bytes")
    args = parser.parse_args()

    api_key = os.environ.get("BAILIAN_APIKEY") or os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        print("ERROR: BAILIAN_APIKEY (or DASHSCOPE_API_KEY) env var required", file=sys.stderr)
        return 2

    sse_pcm, events, audio_url = call_sse(
        text=args.text, voice=args.voice, api_key=api_key, model=args.model,
        instruction=args.instruction,
    )

    # Dump first 3 events for shape inspection
    print("\n[smoke] First 3 events:")
    for i, ev in enumerate(events[:3]):
        print(f"  [{i}] event={ev.event!r}")
        print(f"      data={json.dumps(ev.raw_data, ensure_ascii=False)[:300]}")

    # Wrap concatenated PCM as one playable WAV
    sse_audio = _wrap_pcm_as_wav(sse_pcm, sample_rate=DEFAULT_SAMPLE_RATE) if sse_pcm else b""
    sse_wav_path = args.out
    if sse_audio:
        Path(sse_wav_path).write_bytes(sse_audio)
        print(f"\n[smoke] SSE PCM: {len(sse_pcm)} bytes → wrapped WAV {len(sse_audio)} bytes")
        print(f"[smoke]   saved to {sse_wav_path} (open in QuickTime to verify audio)")
    sse_dur_ms = probe_wav_duration_ms(sse_audio) if sse_audio else None
    if sse_dur_ms is not None:
        print(f"[smoke]   duration → {sse_dur_ms} ms")

    cues = extract_cues(events)
    print(f"\n[smoke] Cues from sentence-end events: {len(cues)}")
    for i, (b, e, t) in enumerate(cues):
        print(f"  [{i}] {b:>6} → {e:>6} ms  ({e-b:>5} ms)  {t!r}")

    # Assertion 1: cues exist
    if not cues:
        print("FAIL: no cues parsed (timestamp surface differs from assumption)")
        return 1

    # Assertion 2: first cue begins near 0
    first_begin = cues[0][0]
    if first_begin > 500:
        print(f"FAIL: first cue begin {first_begin}ms > 500ms (expected near 0)")
        return 1

    # Assertion 3: last cue end ≈ audio duration (if we could parse WAV)
    last_end = cues[-1][1]
    if sse_dur_ms is not None:
        delta = abs(last_end - sse_dur_ms)
        print(f"\n[smoke] last_cue_end={last_end}ms vs wav_dur={sse_dur_ms}ms (Δ={delta}ms)")
        if delta > 1000:
            print(f"FAIL: |Δ| {delta}ms > 1000ms tolerance")
            return 1

    # Assertion 4: SSE PCM == downloaded audio.url PCM (byte-identical PCM data)
    if audio_url and not args.no_download_check:
        print(f"\n[smoke] Downloading final audio.url for comparison: {audio_url}")
        url_audio = requests.get(audio_url, timeout=30).content
        url_audio_path = "/tmp/cosyvoice_smoke_url.wav"
        Path(url_audio_path).write_bytes(url_audio)
        print(f"[smoke]   downloaded {len(url_audio)} bytes → {url_audio_path}")
        url_pcm = _extract_pcm_data_from_wav(url_audio)
        if url_pcm is not None:
            url_dur_ms = probe_wav_duration_ms(url_audio)
            print(f"[smoke]   url PCM: {len(url_pcm)} bytes, duration {url_dur_ms} ms")
            if sse_pcm == url_pcm:
                print("PASS: SSE-concat PCM == url-download PCM (byte-identical)")
            else:
                print(f"WARN: SSE PCM ({len(sse_pcm)}B) ≠ url PCM ({len(url_pcm)}B)")
                print("       Provider must download from audio.url; SSE chunks lossy/preview only")
        else:
            print("[smoke]   url payload not parseable as WAV")
    elif not audio_url:
        print("\n[smoke] No audio.url in response — SSE chunks are the only audio source")

    print("\n[smoke] DONE — manual ear test:  ffplay <(...)  or  open in QuickTime")
    return 0


if __name__ == "__main__":
    sys.exit(main())
