"""Anchor offset smoke test on a real video.

Splits a source mp4 into 10s segments (matching production HLS segment
duration), generates a recognizable test tone as fake "TTS" audio, runs each
through the production mux pipeline at varying anchor_ms values, then
concatenates the muxed outputs into a single playable stream.

What this validates:
  - mux_video_audio_with_subtitle handles real H.264 video at production
    resolution (vs the 64x64 dummy used in unit tests)
  - silence-padded audio prepend produces a valid mp4 at every anchor value
  - concatenating muxed segments (simulating RTMP packet flow across HLS
    boundaries) produces a playable stream with the test tone audible at
    the expected anchor offsets within each segment
  - subtitle (mov_text or burn-in) cue offset works alongside anchor

Usage:
    python scripts/anchor_smoke_test.py \
        --input ~/Downloads/demo.mp4 \
        --out /tmp/anchor_smoke.mp4 \
        --n-segments 5 \
        [--burn-in]

Then play /tmp/anchor_smoke.mp4 in VLC / Quicktime / browser. The tone should
sound at the prescribed anchor moment within each segment (1s, 3s, 5s, 7s,
9s — i.e. a "walking" anchor that visibly stresses the placement logic).
"""
from __future__ import annotations

import argparse
import io
import math
import struct
import subprocess
import sys
import wave
from pathlib import Path

import av


SEGMENT_MS = 10_000  # production HLS segment size
TONE_MS = 1_500       # length of each test tone (TTS "duration")
TONE_FREQ = 880.0     # Hz — A5, easily distinguishable from "no audio"
SAMPLE_RATE = 24_000  # match TTS provider output


def _make_test_wav(duration_ms: int, freq: float = TONE_FREQ) -> bytes:
    """Generate a sine wave WAV of the given duration."""
    n_samples = int(duration_ms / 1000.0 * SAMPLE_RATE)
    pcm = bytearray()
    for i in range(n_samples):
        # Ramp-in/ramp-out (10ms each side) so the tone doesn't click on start/end
        ramp_samples = int(0.01 * SAMPLE_RATE)
        if i < ramp_samples:
            env = i / ramp_samples
        elif i > n_samples - ramp_samples:
            env = (n_samples - i) / ramp_samples
        else:
            env = 1.0
        v = int(env * 0.5 * 32767 * math.sin(2 * math.pi * freq * i / SAMPLE_RATE))
        pcm += struct.pack("<h", v)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(bytes(pcm))
    return buf.getvalue()


def _extract_segment(input_path: Path, start_ms: int, duration_ms: int,
                      cache_dir: Path) -> bytes:
    """Extract `duration_ms` of video starting at `start_ms` as an mp4.

    Uses ffmpeg directly — re-encodes with libopenh264 to match the codec
    the mux pipeline expects (also matches what the production HLS source
    would produce after the recent libopenh264 switchover).
    """
    cache_dir.mkdir(exist_ok=True, parents=True)
    out_path = cache_dir / f"src_{start_ms:08d}_{duration_ms:05d}.mp4"
    if not out_path.exists():
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error",
             "-ss", f"{start_ms / 1000:.3f}",
             "-i", str(input_path),
             "-t", f"{duration_ms / 1000:.3f}",
             "-an",
             # libx264 from system ffmpeg; PyAV decoder accepts any H.264.
             # Mux re-encodes to libopenh264 internally when burn_in is on.
             "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
             # Force keyframe at start so segment is independently decodable.
             "-force_key_frames", "expr:eq(n,0)",
             "-movflags", "+faststart",
             str(out_path)],
            check=True,
        )
    return out_path.read_bytes()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--out", default=Path("/tmp/anchor_smoke.mp4"), type=Path)
    p.add_argument("--n-segments", type=int, default=5)
    p.add_argument("--burn-in", action="store_true",
                   help="burn subtitles into video pixels (otherwise: mov_text track)")
    p.add_argument("--start-ms", type=int, default=30_000,
                   help="where in the source video to start extracting (skip intro/leader)")
    args = p.parse_args()

    if not args.input.expanduser().exists():
        print(f"Input not found: {args.input}", file=sys.stderr)
        sys.exit(1)
    input_path = args.input.expanduser().resolve()

    # Lazy import — keeps PyAV unit-test compatibility intact when this
    # script is just inspected by lint tools.
    from nv_demo.mux_udf import MuxConfig, mux_video_audio_with_subtitle

    config = MuxConfig(
        burn_in_subtitle=args.burn_in,
        enable_subtitle=True,
    )

    # Test tone (1.5s) used for every segment so anchor placement is the only
    # thing varying. Cues span the full tone duration so we can also
    # cross-check subtitle offset under burn-in mode.
    tts_wav = _make_test_wav(TONE_MS)
    cues = [(0, TONE_MS, "TONE")]

    # Walking anchor: 1s, 3s, 5s, 7s, 9s for segments 0..4. After segment 5,
    # wraps (segment 5 → 1s again, etc.). This produces tones at clearly
    # different positions in each segment — should be obvious to the ear.
    anchor_schedule = [1000, 3000, 5000, 7000, 9000 - TONE_MS - 100]

    work_dir = Path("/tmp/anchor_smoke_work")
    src_cache = work_dir / "src_segments"
    work_dir.mkdir(exist_ok=True)

    muxed_segments: list[bytes] = []
    for i in range(args.n_segments):
        seg_start_in_source = args.start_ms + i * SEGMENT_MS
        anchor_ms = anchor_schedule[i % len(anchor_schedule)]
        print(f"[seg {i}] extracting source[{seg_start_in_source}..{seg_start_in_source + SEGMENT_MS}], "
              f"anchor_ms={anchor_ms} (tone at video pts [{anchor_ms}..{anchor_ms + TONE_MS}]ms)",
              flush=True)
        video_bytes = _extract_segment(input_path, seg_start_in_source, SEGMENT_MS, src_cache)
        muxed = mux_video_audio_with_subtitle(
            video_bytes=video_bytes,
            audio_bytes=tts_wav,
            cues=cues,
            config=config,
            anchor_ms=anchor_ms,
        )
        muxed_segments.append(muxed)

    # Concatenate via ffmpeg concat demuxer — emulates the RTMP-side packet
    # remux flow (each segment is independently muxed then chained).
    work_dir = Path("/tmp/anchor_smoke_work")
    work_dir.mkdir(exist_ok=True)
    for old in work_dir.glob("seg_*.mp4"):
        old.unlink()
    concat_list = work_dir / "concat.txt"
    with concat_list.open("w") as f:
        for i, b in enumerate(muxed_segments):
            p_seg = work_dir / f"seg_{i:02d}.mp4"
            p_seg.write_bytes(b)
            f.write(f"file '{p_seg}'\n")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list),
         "-c", "copy", str(args.out)],
        check=True,
        stderr=subprocess.DEVNULL,
    )

    # Probe the final file
    print(f"\n✓ Output: {args.out}")
    print()
    subprocess.run(
        ["ffprobe", "-v", "error",
         "-show_entries", "stream=index,codec_type,codec_name,duration,nb_frames,sample_rate,channels",
         "-of", "default=noprint_wrappers=0", str(args.out)],
        check=True,
    )
    print()
    print(f"Expected: tones at (segment_offset + anchor_ms) for each segment:")
    for i in range(args.n_segments):
        anchor_ms = anchor_schedule[i % len(anchor_schedule)]
        global_ms = i * SEGMENT_MS + anchor_ms
        print(f"  seg {i}: tone audible at {global_ms / 1000:.1f}s–{(global_ms + TONE_MS) / 1000:.1f}s")
    print()
    print("Play to verify:")
    print(f"  open {args.out}    # macOS Quicktime")
    print(f"  ffplay {args.out}   # local raw play, no compositing")
    print(f"  vlc {args.out}      # if installed")


if __name__ == "__main__":
    main()
