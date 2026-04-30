# -*- coding: utf-8 -*-
"""PyAV >=16.1 mov_text subtitle encoding smoke for M1 字幕嵌入任务.

验证 PyAV 16.1+ 的 SubtitleCodecContext.encode_subtitle() (PR #2050) 在本机环境可用，
即：

  1. import 路径存在且可调用（PyAV 13.x 完全没有这个 API）
  2. 捆绑的 FFmpeg 支持 mov_text encoder
  3. 实际写一段字幕进 mp4 后能 demux 回来，pts/duration 与输入一致（同进程内 |Δ|≤1ms）

不需要 BAILIAN_APIKEY。可独立跑，用于 Phase 1 PoC 第二件事。

Usage:
    uv run python scripts/pyav_subtitle_smoke.py [--input /path/to/video.mp4]
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import tempfile
from pathlib import Path
from typing import cast

import av
from av.subtitles.codeccontext import SubtitleCodecContext


# Minimal ASS header — required by mov_text encoder. Style "Default" referenced by event lines.
ASS_HEADER = (
    b"[Script Info]\n"
    b"ScriptType: v4.00+\n"
    b"\n"
    b"[V4+ Styles]\n"
    b"Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, "
    b"Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
    b"Style: Default,Arial,16,&H00FFFFFF,&H000000FF,&H00000000,0,0,1,1,0,2,10,10,10,1\n"
    b"\n"
    b"[Events]\n"
    b"Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
)


# Test cues: (begin_ms, end_ms, text)
TEST_CUES = [
    (   0, 1500, "句一：测试字幕第一句。"),
    (1500, 3000, "句二：检查时间戳精度。"),
    (3500, 5000, "句三：mov_text in mp4."),
]


def synth_silent_mp4(duration_sec: float = 6.0) -> bytes:
    """Build a tiny silent mp4 in memory (1 video stream, 1 audio stream) so we
    don't need an external demo asset. Output: H.264 + AAC, no real content."""
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as out:
        v_stream = out.add_stream("h264", rate=30)
        v_stream.width = 320
        v_stream.height = 240
        v_stream.pix_fmt = "yuv420p"

        a_stream = out.add_stream("aac", rate=24000)
        a_stream.layout = "mono"

        # Black video frames. YUV 全 0 是绿色（U/V 是无符号 8-bit，128 = 零色度）。
        # 真黑色 = Y(0) plane 填 0 + U/V plane 填 128。
        n_video = int(duration_sec * 30)
        for i in range(n_video):
            frame = av.VideoFrame(320, 240, "yuv420p")
            frame.planes[0].update(b"\x00" * frame.planes[0].buffer_size)  # Y = 0
            frame.planes[1].update(b"\x80" * frame.planes[1].buffer_size)  # U = 128
            frame.planes[2].update(b"\x80" * frame.planes[2].buffer_size)  # V = 128
            frame.pts = i
            for pkt in v_stream.encode(frame):
                out.mux(pkt)
        for pkt in v_stream.encode():
            out.mux(pkt)

        # Silent audio (PCM zeros encoded as AAC)
        n_audio_samples = int(duration_sec * 24000)
        chunk = 1024
        import numpy as np  # only used here
        sent = 0
        pts = 0
        while sent < n_audio_samples:
            n = min(chunk, n_audio_samples - sent)
            arr = np.zeros((1, n), dtype=np.float32)
            af = av.AudioFrame.from_ndarray(arr, format="fltp", layout="mono")
            af.sample_rate = 24000
            af.pts = pts
            for pkt in a_stream.encode(af):
                out.mux(pkt)
            sent += n
            pts += n
        for pkt in a_stream.encode():
            out.mux(pkt)
    return buf.getvalue()


def write_mp4_with_subtitles(input_mp4: bytes, cues: list[tuple[int, int, str]]) -> bytes:
    """Remux input mp4 + add mov_text subtitle stream with given cues.

    Cue timing is in milliseconds, anchored to pts=0.
    """
    src = av.open(io.BytesIO(input_mp4), mode="r")
    out_buf = io.BytesIO()
    out = av.open(out_buf, mode="w", format="mp4")

    # Copy video + audio streams (template = preserve codec, demux/mux without re-encode).
    # PyAV 17+ removed `add_stream(template=...)` in favor of `add_stream_from_template(...)`.
    def _add_stream_compat(out_container, tmpl):
        try:
            return out_container.add_stream_from_template(tmpl)
        except AttributeError:
            return out_container.add_stream(template=tmpl)

    in_v = src.streams.video[0]
    out_v = _add_stream_compat(out, in_v)

    in_a = None
    out_a = None
    if src.streams.audio:
        in_a = src.streams.audio[0]
        out_a = _add_stream_compat(out, in_a)

    # Add mov_text subtitle stream BEFORE start_encoding
    out_s = out.add_stream("mov_text")
    sub_ctx = cast(SubtitleCodecContext, out_s.codec_context)
    sub_ctx.subtitle_header = ASS_HEADER
    out_s.metadata["language"] = "zho"

    # Mux video packets
    for pkt in src.demux(in_v):
        if pkt.dts is None:
            continue
        pkt.stream = out_v
        out.mux(pkt)

    # Mux audio packets (if any)
    if in_a is not None:
        src2 = av.open(io.BytesIO(input_mp4), mode="r")  # fresh demux iterator
        for pkt in src2.demux(src2.streams.audio[0]):
            if pkt.dts is None:
                continue
            pkt.stream = out_a
            out.mux(pkt)
        src2.close()

    # Now encode subtitles. PyAV >=16.1 API.
    # NOTE: mov_text in mp4 uses time_base=1/1000000 (microseconds), NOT 1/1000.
    # All SubtitleSet.create timing values must be in stream time_base units,
    # i.e. microseconds for mp4. (PyAV docs explicitly state this.)
    from av.subtitles.subtitle import SubtitleSet  # noqa: WPS433
    tb = out_s.time_base
    print(f"[pyav-smoke] subtitle stream time_base = {tb} (mov_text-in-mp4 is 1/1000000)")

    # Convert ms → time_base units. tb = Fraction(1, 1000000) means 1 unit = 1 µs.
    # For ms input, scale = 1000. Compute generically so this stays correct if
    # PyAV ever changes the time_base.
    units_per_ms = int(round(1 / float(tb) / 1000))
    print(f"[pyav-smoke] units_per_ms = {units_per_ms}")

    for begin_ms, end_ms, text in cues:
        ass_line = f"0,0,Default,,0,0,0,,{text}".encode("utf-8")
        # SubtitleSet.create:
        #   start = display offset from pts (0 means "show immediately")
        #   end   = display end offset from pts (i.e. duration in time_base units)
        #   pts   = presentation timestamp in time_base units
        subset = SubtitleSet.create(
            text=ass_line,
            start=0,
            end=(end_ms - begin_ms) * units_per_ms,
            pts=begin_ms * units_per_ms,
        )
        pkt = sub_ctx.encode_subtitle(subset)
        pkt.stream = out_s
        out.mux(pkt)

    out.close()
    src.close()
    return out_buf.getvalue()


def verify_subtitle_stream(mp4_bytes: bytes, expected_cues: list[tuple[int, int, str]]) -> bool:
    """Open output mp4, find subtitle stream, decode all cues, compare pts/duration."""
    container = av.open(io.BytesIO(mp4_bytes), mode="r")
    print(f"[pyav-smoke] streams: video={len(container.streams.video)} "
          f"audio={len(container.streams.audio)} "
          f"subtitle={len(container.streams.subtitles)}")

    if not container.streams.subtitles:
        print("FAIL: no subtitle stream in output")
        return False

    sub_stream = container.streams.subtitles[0]
    print(f"[pyav-smoke] subtitle codec = {sub_stream.codec_context.codec.name} "
          f"(expect mov_text)")
    print(f"[pyav-smoke] subtitle metadata = {dict(sub_stream.metadata)}")
    tb = sub_stream.time_base
    print(f"[pyav-smoke] subtitle stream time_base = {tb}")

    if sub_stream.codec_context.codec.name != "mov_text":
        print(f"FAIL: codec is {sub_stream.codec_context.codec.name}, expected mov_text")
        return False

    units_per_ms = int(round(1 / float(tb) / 1000))

    # Demux subtitle packets and convert pts/duration to ms via time_base.
    # mov_text-in-mp4 standard behavior: subtitle stream is continuous, so the
    # muxer auto-inserts empty packets to fill gaps between user cues. We accept
    # any subset that includes our originals at the right pts.
    decoded_packets: list[tuple[int, int]] = []  # (pts_ms, duration_ms)
    for pkt in container.demux(sub_stream):
        if pkt.pts is None:
            continue
        pts_ms = int(pkt.pts) // units_per_ms
        dur_ms = int(pkt.duration) // units_per_ms if pkt.duration else 0
        decoded_packets.append((pts_ms, dur_ms))

    container.close()

    print(f"\n[pyav-smoke] decoded {len(decoded_packets)} subtitle packets "
          f"(may include auto-inserted gap fillers):")
    for i, (pts, dur) in enumerate(decoded_packets):
        print(f"  [{i}] pts={pts:>5} ms  duration={dur:>5} ms")

    # Verify each expected cue appears at the right pts (gap-fillers ignored)
    decoded_at_pts = {pts: dur for pts, dur in decoded_packets}
    ok = True
    for i, (begin_ms, end_ms, text) in enumerate(expected_cues):
        expected_dur = end_ms - begin_ms
        if begin_ms not in decoded_at_pts:
            print(f"FAIL [{i}]: expected cue at pts={begin_ms} not found "
                  f"(decoded pts: {sorted(decoded_at_pts.keys())})")
            ok = False
            continue
        actual_dur = decoded_at_pts[begin_ms]
        if abs(actual_dur - expected_dur) > 1:
            print(f"FAIL [{i}]: pts={begin_ms} duration={actual_dur} "
                  f"expected ≈{expected_dur} (Δ={actual_dur-expected_dur} ms)")
            ok = False

    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="Path to input mp4 (with audio); if omitted, generates silent in-memory mp4")
    parser.add_argument("--output", default="/tmp/pyav_subtitle_smoke.mp4")
    args = parser.parse_args()

    print(f"[pyav-smoke] PyAV version: {av.__version__}")
    print(f"[pyav-smoke] FFmpeg version: {av.library_versions}")

    # Verify the new API exists (PR #2050)
    try:
        from av.subtitles.codeccontext import SubtitleCodecContext  # noqa: F401
        from av.subtitles.subtitle import SubtitleSet
        if not hasattr(SubtitleCodecContext, "encode_subtitle"):
            print("FAIL: SubtitleCodecContext.encode_subtitle() not present — wrong PyAV version")
            return 1
        if not hasattr(SubtitleSet, "create"):
            print("FAIL: SubtitleSet.create() not present — wrong PyAV version")
            return 1
    except ImportError as exc:
        print(f"FAIL: import error — {exc!r}")
        return 1

    print("[pyav-smoke] PR #2050 API present — proceeding\n")

    if args.input:
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"ERROR: input not found: {input_path}", file=sys.stderr)
            return 2
        input_bytes = input_path.read_bytes()
        print(f"[pyav-smoke] Using input: {input_path} ({len(input_bytes)} bytes)\n")
    else:
        print("[pyav-smoke] No --input given; synthesizing silent mp4 (6s)\n")
        input_bytes = synth_silent_mp4(duration_sec=6.0)
        print(f"[pyav-smoke] Synth'd {len(input_bytes)} bytes\n")

    print("[pyav-smoke] Writing mp4 with mov_text subtitle stream...")
    output_bytes = write_mp4_with_subtitles(input_bytes, TEST_CUES)
    Path(args.output).write_bytes(output_bytes)
    print(f"[pyav-smoke] Wrote {len(output_bytes)} bytes → {args.output}\n")

    print("[pyav-smoke] Verifying subtitle stream...")
    ok = verify_subtitle_stream(output_bytes, TEST_CUES)
    if not ok:
        return 1

    print("\n[pyav-smoke] PASS")
    print(f"[pyav-smoke] Manual check: open {args.output} in Safari/QuickTime → should show subtitles")
    return 0


if __name__ == "__main__":
    sys.exit(main())
