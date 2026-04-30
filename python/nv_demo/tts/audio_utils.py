# -*- coding: utf-8 -*-
"""WAV / PCM 字节操作工具。

Pure Python，无外部依赖。Provider 实现 + PCM padding 逻辑共用。

关键工具：
  detect_codec(audio_bytes)        — PyAV 探测 codec/rate/channels
  extract_pcm_from_wav(wav_bytes)  — 剥 RIFF/WAVE header 取 data chunk PCM
  wrap_pcm_as_wav(pcm, sr, ...)    — 用最小 RIFF 容器包装裸 PCM
  pad_pcm_wav(wav, sr, ch, ...)    — 在 data chunk 末尾 append 静音 + 改 size 字段
  pad_audio(audio_bytes)           — 高层封装：探测 codec → 决定是否 pad

CRITICAL — pad_audio 是 RTMP V/A drift 修复（详见 tts_udf.py:_pad_audio docstring）。
重构不可丢失，否则下游 HLS fragments 会以 EXT-X-DISCONTINUITY 分裂。
"""

from __future__ import annotations

import io
from typing import Optional, Tuple


# Pad audio with this many seconds of silence. mux_udf truncates at the actual
# `video_duration_sec` it reads from the video bytes, so over-padding only
# costs demux work, never correctness. 20 s comfortably covers any sane
# single-clip duration (NV_CLIP_DURATION default = 10 s).
_PCM_PAD_SECONDS = 20.0


# Throttle "first time we saw this codec" logging to once per (codec, rate, ch).
_codec_seen: set[Tuple[Optional[str], int, int]] = set()


def detect_codec(audio_bytes: bytes) -> Tuple[Optional[str], int, int]:
    """Open with PyAV (no encoder) and return (codec_name, sample_rate, channels).

    Returns (None, 0, 0) when probing fails. PyAV 17+ compatible.
    """
    try:
        import av  # lazy import — keep this module lightweight for unit tests
    except ImportError:
        return (None, 0, 0)
    try:
        in_c = av.open(io.BytesIO(audio_bytes), mode="r")
        try:
            in_s = in_c.streams.audio[0]
            return (
                in_s.codec_context.codec.name,
                in_s.sample_rate,
                len(in_s.layout.channels),
            )
        finally:
            in_c.close()
    except Exception:
        return (None, 0, 0)


def extract_pcm_from_wav(wav_bytes: bytes) -> Optional[bytes]:
    """Strip RIFF/WAVE header and return only the data chunk payload (raw PCM).

    Returns None if the input is not a canonical RIFF/WAVE.

    CosyVoice SSE returns each audio chunk as a self-contained mini-WAV; to
    concat them into one playable stream we strip headers and concat the PCM,
    then re-wrap with wrap_pcm_as_wav().
    """
    if len(wav_bytes) < 12 or wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        return None
    pos = 12
    while pos + 8 <= len(wav_bytes):
        chunk_id = wav_bytes[pos:pos + 4]
        chunk_size = int.from_bytes(wav_bytes[pos + 4:pos + 8], "little")
        if chunk_id == b"data":
            return wav_bytes[pos + 8:pos + 8 + chunk_size]
        # Chunks are word-aligned (round up to even length).
        pos += 8 + chunk_size + (chunk_size & 1)
    return None


def wrap_pcm_as_wav(pcm: bytes, sample_rate: int,
                    channels: int = 1, bits: int = 16) -> bytes:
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


def pad_pcm_wav(audio_bytes: bytes, sample_rate: int, n_channels: int,
                bytes_per_sample: int = 2,
                pad_seconds: float = _PCM_PAD_SECONDS) -> bytes:
    """Append zeros to a PCM WAV's data chunk and update RIFF + data size fields.

    PCM s16le silence is just b'\\x00' repeated — no codec, no encoder. mux_udf
    truncates the audio at video_duration_sec so over-padding is harmless;
    what matters is never under-padding.

    Returns the input unchanged if it doesn't look like a canonical WAV.
    """
    if len(audio_bytes) < 12 or audio_bytes[:4] != b"RIFF" or audio_bytes[8:12] != b"WAVE":
        return audio_bytes

    pos = 12
    data_pos = None
    data_size = None
    while pos + 8 <= len(audio_bytes):
        chunk_id = audio_bytes[pos:pos + 4]
        chunk_size = int.from_bytes(audio_bytes[pos + 4:pos + 8], "little")
        if chunk_id == b"data":
            data_pos = pos
            data_size = chunk_size
            break
        pos += 8 + chunk_size + (chunk_size & 1)
    if data_pos is None:
        return audio_bytes

    data_end = data_pos + 8 + data_size
    needed_bytes = int(pad_seconds * sample_rate * n_channels * bytes_per_sample)

    new_wav = bytearray(audio_bytes[:data_end])
    new_wav += b"\x00" * needed_bytes
    if data_end < len(audio_bytes):
        new_wav += audio_bytes[data_end:]

    new_riff_size = len(new_wav) - 8
    new_data_size = data_size + needed_bytes
    new_wav[4:8] = new_riff_size.to_bytes(4, "little")
    new_wav[data_pos + 4:data_pos + 8] = new_data_size.to_bytes(4, "little")

    return bytes(new_wav)


def pad_audio(audio_bytes: bytes) -> bytes:
    """High-level: detect codec → if pcm_s16le WAV, pad with silence; else passthrough.

    CRITICAL — this is the RTMP V/A drift fix. Downstream RtmpSinkFunction uses
    JavaCV's FFmpegFrameRecorder.record(Frame), which assigns RTMP audio PTS
    from an internal sample counter (FFmpegFrameRecorder.java:1336 —
    `frame.pts(frame.pts() + frame.nb_samples())`), completely ignoring
    `frame.timestamp`. Same for video at line 1114
    (`picture.pts(picture.pts() + 1)`). So output RTMP video advances at
    `total_video_frames / fps` and audio at `total_audio_frames * nb_samples /
    sample_rate`. When TTS commentary is shorter than video per segment,
    audio_pts in RTMP falls behind video_pts by the deficit per segment, and
    after ~25 segments the cross-stream drift exceeds nginx-rtmp's
    force_fragment_split threshold — which shows up as 0.04 s segment lengths
    with EXT-X-DISCONTINUITY between every TS file.

    dashscope qwen3-tts-flash and cosyvoice-v3-flash both return pcm_s16le (WAV)
    — verified by codec detection log on first call. PCM silence is just zero
    bytes; we splice them inside the data chunk and update the size headers.
    """
    codec, rate, ch = detect_codec(audio_bytes)

    key = (codec, rate, ch)
    if key not in _codec_seen:
        _codec_seen.add(key)
        print(f"[tts.audio_utils] INFO: detected dashscope audio codec={codec}, rate={rate}, channels={ch}")

    if codec == "pcm_s16le" and rate > 0 and ch > 0:
        try:
            return pad_pcm_wav(audio_bytes, sample_rate=rate, n_channels=ch)
        except Exception as e:
            print(f"[tts.audio_utils] pad_pcm_wav failed ({e!r}); padding skipped.")
            return audio_bytes

    print(
        f"[tts.audio_utils] WARNING: unexpected dashscope audio codec={codec}, rate={rate}, "
        f"channels={ch}; padding skipped — V/A drift may accumulate downstream. "
        f"Update pad_audio if dashscope changes its output format."
    )
    return audio_bytes
