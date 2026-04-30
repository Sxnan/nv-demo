# -*- coding: utf-8 -*-
"""Local end-to-end M1 字幕嵌入 PoC — 跑完整 TTS → mux → mp4 链路一次。

跑一段本地 demo 视频 + canned commentary 文本，验证：

  1. CosyVoiceProvider 端到端：拿到 audio + cues
  2. mux_video_audio_with_subtitle: 写出 mp4 含 v + a + s 三流
  3. 字幕轨用 Safari/QuickTime/mpv 主观验证节奏与音频对齐

不走 PyFlink — 直接调 Provider + mux 核心函数（绕过 @udf 装饰）。Phase 4 主观
验证用，跑完用浏览器打开 mp4 看效果。

Usage:
    export BAILIAN_APIKEY=sk-...
    .venv/bin/python scripts/local_e2e_subtitle.py [--video PATH] [--text "..."]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import av

from nv_demo.mux_udf import MuxConfig, mux_video_audio_with_subtitle
from nv_demo.tts import make_provider


DEFAULT_VIDEO = "demo_assets/video_add_audio_track/input/old_video.mp4"
DEFAULT_TEXT = "黄队前锋抢断成功，快速突破直插禁区。守门员奋力扑救！"
DEFAULT_OUT = "/tmp/m1_e2e_subtitle.mp4"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default=DEFAULT_VIDEO,
                        help="Path to input mp4 (must have video + audio streams)")
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--voice", default=os.environ.get("NV_TTS_VOICE", "longanyang"))
    parser.add_argument("--model", default=os.environ.get("NV_TTS_MODEL", "cosyvoice-v3-flash"))
    parser.add_argument("--instruction", default=os.environ.get("NV_TTS_INSTRUCTION", "你说话的情感是happy。"))
    parser.add_argument("--no-subtitle", action="store_true",
                        help="Bypass subtitle path (cues=None) for legacy A/B test")
    args = parser.parse_args()

    api_key = os.environ.get("BAILIAN_APIKEY") or os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        print("ERROR: BAILIAN_APIKEY not set", file=sys.stderr)
        return 2

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"ERROR: video not found: {video_path}", file=sys.stderr)
        return 2

    print(f"[e2e] video: {video_path}")
    print(f"[e2e] text: {args.text!r}")
    print(f"[e2e] model={args.model} voice={args.voice}")
    print(f"[e2e] instruction={args.instruction!r}")
    print()

    # ── Stage 1: TTS via Provider ────────────────────────────────────────────
    print("[e2e] [1/2] TTS synthesize...")
    t0 = time.perf_counter()
    provider = make_provider(
        provider=args.model,
        voice=args.voice,
        api_key=api_key,
        instruction=args.instruction,
    )
    result = provider.synthesize(args.text, request_id="local-e2e")
    tts_ms = (time.perf_counter() - t0) * 1000
    print(f"[e2e]   audio: {len(result.audio_bytes):>9} bytes ({result.sample_rate}Hz {result.audio_codec})")
    print(f"[e2e]   cues:  {len(result.cues) if result.cues else 0}")
    for i, c in enumerate(result.cues or []):
        print(f"[e2e]     [{i}] {c.begin_ms:>5} → {c.end_ms:>5} ms  {c.text!r}")
    print(f"[e2e]   elapsed: {tts_ms:.0f} ms")
    print()

    # ── Stage 2: mux into mp4 with subtitle stream ───────────────────────────
    cues_for_mux = None
    if not args.no_subtitle and result.cues:
        cues_for_mux = [(c.begin_ms, c.end_ms, c.text) for c in result.cues]

    print(f"[e2e] [2/2] mux (subtitle={'OFF' if args.no_subtitle else 'ON'})...")
    t0 = time.perf_counter()
    video_bytes = video_path.read_bytes()
    mp4_bytes = mux_video_audio_with_subtitle(
        video_bytes=video_bytes,
        audio_bytes=result.audio_bytes,
        cues=cues_for_mux,
        config=MuxConfig(
            enable_subtitle=not args.no_subtitle,
            subtitle_language="zho",
        ),
    )
    mux_ms = (time.perf_counter() - t0) * 1000
    Path(args.out).write_bytes(mp4_bytes)
    print(f"[e2e]   wrote {len(mp4_bytes):>9} bytes → {args.out}  ({mux_ms:.0f} ms)")
    print()

    # ── Verify output mp4 streams ────────────────────────────────────────────
    c = av.open(args.out)
    print(f"[e2e] Output streams:")
    print(f"  video:    {len(c.streams.video):>1}  ({c.streams.video[0].codec_context.codec.name if c.streams.video else 'none'})")
    print(f"  audio:    {len(c.streams.audio):>1}  ({c.streams.audio[0].codec_context.codec.name if c.streams.audio else 'none'})")
    print(f"  subtitle: {len(c.streams.subtitles):>1}  ({c.streams.subtitles[0].codec_context.codec.name if c.streams.subtitles else 'none'})")
    if c.streams.subtitles:
        sub = c.streams.subtitles[0]
        print(f"            language: {dict(sub.metadata).get('language', '?')}")
        units_per_ms = int(round(1 / float(sub.time_base) / 1000))
        decoded = []
        for pkt in c.demux(sub):
            if pkt.pts is not None:
                decoded.append((int(pkt.pts) // units_per_ms,
                                int(pkt.duration) // units_per_ms if pkt.duration else 0))
        print(f"            {len(decoded)} packets (incl mov_text gap fillers):")
        for i, (pts, dur) in enumerate(decoded):
            print(f"              [{i}] pts={pts:>5}ms dur={dur:>5}ms")
    c.close()

    print()
    print(f"[e2e] DONE — open {args.out} in Safari/QuickTime/mpv:")
    print(f"  open -a 'QuickTime Player' {args.out}")
    print(f"  mpv {args.out}                             # 默认开字幕")
    print(f"  open -a VLC {args.out}                     # 自动开字幕")
    print(f"  # QuickTime: View → Subtitles → 'zho'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
