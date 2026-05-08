# -*- coding: utf-8 -*-
"""
视频音频合轨UDF模块

## 实现说明

本模块基于 PyAV (FFmpeg Python 绑定) 实现 remux 合轨 + 可选 mov_text 字幕轨 / burn-in。纯 CPU 运算，无 GPU 依赖。

### 为什么不用 PyNvVideoCodec / GPU 加速？

经过对 PyNvVideoCodec 官方文档和 API 的详细调研，结论如下：

1. **remux 不涉及编解码，GPU 无加速收益**
   本 UDF 的操作是将已编码的视频流（H.264 等）和音频流（AAC 等）按时间戳交织
   重新封装到 mp4 容器。整个过程是纯容器级操作（packet 搬运 + 排序），没有像素
   运算或编解码计算，GPU 擅长的并行计算在此场景无用武之地。

2. **PyNvVideoCodec 不提供独立的 Mux API**
   PyNvVideoCodec 的 Python API 仅暴露 Demuxer、Decoder、Encoder、Transcoder
   四个模块，无 ``CreateMuxer`` 或 ``mux()`` 等独立封装接口。官方文档明确说明：
   *"PyNvVideoCodec uses the FFmpeg binaries for demuxing and muxing of audio
   and video content."* —— 即其底层 mux 也是调用 FFmpeg（CPU），并非 GPU 加速。

3. **PyNvVideoCodec 的 API 形态不匹配本用例**
   - Transcoder 的 ``segmented_transcode(start, end)`` 能保留/复制输入文件中的音频
     流，但输入必须是**已包含音频的完整视频文件路径**，不接受分离的音视频字节流。
   - Demuxer 仅提取视频 packet，不暴露音频流。
   - Encoder 仅接受原始视频帧（NV12/YUV/RGB），输出纯视频裸流，无音频编码功能。
   本 UDF 的输入是"无音频视频字节 + 独立音频字节"，PyNvVideoCodec 的 API 设计不
   覆盖此用例。

4. **PyAV 不支持 GPU 硬件加速**
   PyAV 官方将硬件加速列为 UNSUPPORTED FEATURES。原因：硬件加速主要面向播放
   场景，现代 CPU 软解并不更慢，且 GPU 解码后帧需拷回 CPU 内存引入额外开销。

综上，无论是否有 GPU 环境，remux 合轨最终都是 CPU + FFmpeg 完成。本模块选择
PyAV 是最直接且正确的方案。

## 环境要求

仅需 ``pip install av``，无 GPU 依赖，适用于所有平台（macOS / Linux / Windows）。
"""

两种 UDF 入口共用同一份核心 ``mux_video_audio_with_subtitle`` 实现：
  - ``create_mux_video_audio_udf(config)``           — 3 参数（master 兼容签名）
  - ``create_mux_video_audio_with_cues_udf(config)`` — 4 参数，第 4 个为 cues_json
    （字符串；空串 / None → 走 master 等价路径）

cues_json 序列化格式由 ``nv_demo.tts_udf`` 产出：
    '[{"begin_ms":..,"end_ms":..,"text":".."}, ...]' 或 ""

字幕模式由 ``MuxConfig.burn_in_subtitle`` 决定：
  - True：调 ``nv_demo.subtitle_burn_in.burn_in_video_stream``，把字幕烧进视频像素
  - False：写 mov_text 字幕轨（mp4 内嵌软字幕，RTMP/FLV 链路会丢，仅 mp4 sink 可见）
"""

from __future__ import annotations

import contextlib
import io
import json
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import av
import pyflink.dataframe as pf

from nv_demo.subtitle_burn_in import BurnInOptions, burn_in_video_stream
from nv_demo.tts.audio_utils import (
    detect_codec,
    extract_pcm_from_wav,
    wrap_pcm_as_wav,
)


# Minimal ASS header — required by mov_text encoder.
_DEFAULT_ASS_HEADER = (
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


def _add_stream_compat(output_container, template_stream):
    """Add a stream from a template, compatible with PyAV 13+ and 17+."""
    try:
        return output_container.add_stream_from_template(template_stream)
    except AttributeError:
        return output_container.add_stream(template=template_stream)


def _pts_baseline(pkt):
    """Pick min(dts, pts) of a packet as the zero-baseline.

    Falls back to whichever of (dts, pts) is set; returns 0 only when neither
    is available. Using min(dts,pts) handles B-frames safely (where pts<dts).
    """
    if pkt is None:
        return 0
    candidates = []
    if pkt.dts is not None:
        candidates.append(pkt.dts)
    if pkt.pts is not None:
        candidates.append(pkt.pts)
    return min(candidates) if candidates else 0


def _shift_pts(pkt, base):
    """Subtract base from a packet's dts and pts in place. Safe for None."""
    if pkt is None or base == 0:
        return pkt
    if pkt.dts is not None:
        pkt.dts -= base
    if pkt.pts is not None:
        pkt.pts -= base
    return pkt


@dataclass
class MuxConfig:
    """视频音频合轨配置。

    可选参数:
        output_format:        输出容器格式，默认 mp4
        timing_log_path:      耗时日志输出路径
        enable_subtitle:      是否写 mov_text 字幕轨（默认 True；cues=None 时也跳过）
        subtitle_codec:       字幕 codec 名（mp4 仅 mov_text 可选；预留扩展位）
        subtitle_language:    ISO 639-2/B 三字母语言 tag
        ass_header:           ASS subtitle header（自定义样式时覆盖）
        burn_in_subtitle:     像素叠加字幕。RTMP/HLS 链路无 sidecar 通道时唯一可行
        burn_in_options:      字体 / 字号 / 编码参数；详见 BurnInOptions
    """

    output_format: str = "mp4"
    timing_log_path: Optional[str] = None
    enable_subtitle: bool = True
    subtitle_codec: str = "mov_text"
    subtitle_language: str = "zho"
    ass_header: bytes = field(default=_DEFAULT_ASS_HEADER)
    burn_in_subtitle: bool = False
    burn_in_options: BurnInOptions = field(default_factory=BurnInOptions)


def _parse_cues_json(cues_json: Optional[str]) -> Optional[List[Tuple[int, int, str]]]:
    """Decode the cues_json string emitted by tts_udf.synthesize_cues_udf.

    Returns None on empty / malformed input so the mux fallback path runs
    unchanged.
    """
    if not cues_json:
        return None
    try:
        data = json.loads(cues_json)
    except json.JSONDecodeError:
        return None
    cues: List[Tuple[int, int, str]] = []
    for item in data:
        try:
            cues.append((int(item["begin_ms"]), int(item["end_ms"]), str(item["text"])))
        except (KeyError, TypeError, ValueError):
            continue
    return cues or None


def _write_subtitle_track(output, sub_stream, cues, video_duration_sec):
    """Emit one mov_text packet per cue. Anchored to output mp4 pts=0."""
    from av.subtitles.subtitle import SubtitleSet

    tb = sub_stream.time_base
    units_per_ms = int(round(1 / float(tb) / 1000))

    for begin_ms, end_ms, text in cues:
        if not text:
            continue
        begin_s = begin_ms / 1000.0
        end_s = end_ms / 1000.0
        if begin_s >= video_duration_sec:
            continue
        end_s = min(end_s, video_duration_sec)
        duration_ms = max(1, int(round((end_s - begin_s) * 1000)))

        ass_line = f"0,0,Default,,0,0,0,,{text}".encode("utf-8")
        subset = SubtitleSet.create(
            text=ass_line,
            start=0,
            end=duration_ms * units_per_ms,
            pts=int(round(begin_s * 1000)) * units_per_ms,
        )
        pkt = sub_stream.codec_context.encode_subtitle(subset)
        pkt.stream = sub_stream
        output.mux(pkt)


def mux_video_audio_with_subtitle(
    video_bytes: bytes,
    audio_bytes: bytes,
    cues: Optional[List[Tuple[int, int, str]]],
    config: MuxConfig,
) -> bytes:
    """Core mux implementation, pure Python (no pyflink dependency).

    Returns mp4 bytes. cues=None / config.enable_subtitle=False / no burn-in
    => behavior identical to master's plain mux.
    """
    out_buf = io.BytesIO()
    with contextlib.ExitStack() as stack:
        video_in = stack.enter_context(av.open(io.BytesIO(video_bytes), mode="r"))

        in_v_stream = video_in.streams.video[0]
        if in_v_stream.duration:
            video_duration_sec = float(in_v_stream.duration * in_v_stream.time_base)
        else:
            video_duration_sec = float(video_in.duration / av.time_base)

        # Sample-precise audio truncation (pcm_s16le only) to eliminate per-segment
        # V/A drift caused by RtmpSink's frame-counter ignoring mp4 PTS.
        codec, sample_rate, n_channels = detect_codec(audio_bytes)
        if codec == "pcm_s16le" and sample_rate > 0 and n_channels > 0:
            target_samples = int(round(video_duration_sec * sample_rate))
            target_bytes = target_samples * 2 * n_channels
            pcm = extract_pcm_from_wav(audio_bytes)
            if pcm is not None and len(pcm) > target_bytes:
                audio_bytes = wrap_pcm_as_wav(
                    pcm[:target_bytes], sample_rate=sample_rate, channels=n_channels
                )

        audio_in = stack.enter_context(av.open(io.BytesIO(audio_bytes), mode="r"))

        # Pass avoid_negative_ts at av.open() time — equivalent to mutating
        # container_options after open (PyAV reads it lazily on first mux), but
        # this form makes the intent obvious without relying on lazy behavior.
        output = stack.enter_context(av.open(
            out_buf,
            mode="w",
            format=config.output_format,
            container_options={"avoid_negative_ts": "make_zero"},
        ))

        use_burn_in = config.burn_in_subtitle and cues
        in_a_stream = audio_in.streams.audio[0]

        if use_burn_in:
            out_a_stream = _add_stream_compat(output, in_a_stream)
            out_s_stream = None
            with av.open(io.BytesIO(video_bytes), mode="r") as probe_in:
                probe_v_pkt = next(probe_in.demux(probe_in.streams.video[0]), None)
                v_base = _pts_baseline(probe_v_pkt)
        else:
            out_v_stream = _add_stream_compat(output, in_v_stream)
            out_a_stream = _add_stream_compat(output, in_a_stream)
            out_s_stream = None
            if config.enable_subtitle and cues:
                out_s_stream = output.add_stream(config.subtitle_codec)
                # PyAV 16+ exposes ``subtitle_header`` on SubtitleCodecContext;
                # PyAV 13.x doesn't. The header is required for ASS->mov_text
                # styling but the encoder still works with a default style if
                # absent. Skip silently on older PyAV — at worst styling falls
                # back to a default font rather than the bundled one.
                try:
                    out_s_stream.codec_context.subtitle_header = config.ass_header
                except AttributeError:
                    pass
                try:
                    out_s_stream.metadata["language"] = config.subtitle_language
                except (AttributeError, KeyError):
                    pass

        if use_burn_in:
            burn_in_video_stream(
                video_in=video_in,
                in_v_stream=in_v_stream,
                output=output,
                cues=cues,
                v_base=v_base,
                video_duration_sec=video_duration_sec,
                options=config.burn_in_options,
            )

            audio_iter = audio_in.demux(in_a_stream)
            a_pkt = next(audio_iter, None)
            a_base = _pts_baseline(a_pkt)
            a_pkt = _shift_pts(a_pkt, a_base)
            while a_pkt is not None:
                a_time = float(a_pkt.dts * a_pkt.time_base) if a_pkt.dts is not None else 0.0
                if a_time > video_duration_sec:
                    break
                if a_pkt.dts is not None:
                    a_pkt.stream = out_a_stream
                    output.mux(a_pkt)
                a_pkt = _shift_pts(next(audio_iter, None), a_base)
        else:
            video_iter = video_in.demux(in_v_stream)
            audio_iter = audio_in.demux(in_a_stream)

            v_pkt = next(video_iter, None)
            a_pkt = next(audio_iter, None)

            # Per-stream PTS rebase (V from upstream HLS, A from TTS, different epochs).
            v_base = _pts_baseline(v_pkt)
            a_base = _pts_baseline(a_pkt)
            v_pkt = _shift_pts(v_pkt, v_base)
            a_pkt = _shift_pts(a_pkt, a_base)

            while v_pkt is not None or a_pkt is not None:
                v_time = float(v_pkt.dts * v_pkt.time_base) if (v_pkt is not None and v_pkt.dts is not None) else float("inf")
                a_time = float(a_pkt.dts * a_pkt.time_base) if (a_pkt is not None and a_pkt.dts is not None) else float("inf")

                if v_time <= a_time and v_pkt is not None:
                    if v_pkt.dts is not None:
                        v_pkt.stream = out_v_stream
                        output.mux(v_pkt)
                    v_pkt = _shift_pts(next(video_iter, None), v_base)
                elif a_pkt is not None:
                    if a_time > video_duration_sec:
                        a_pkt = None
                    else:
                        if a_pkt.dts is not None:
                            a_pkt.stream = out_a_stream
                            output.mux(a_pkt)
                        a_pkt = _shift_pts(next(audio_iter, None), a_base)
                else:
                    break

            if out_s_stream is not None:
                _write_subtitle_track(output, out_s_stream, cues, video_duration_sec)

    return out_buf.getvalue()


# ---------------------------------------------------------------------------
# Public UDF builders
# ---------------------------------------------------------------------------

def create_mux_video_audio_udf(config: Optional[MuxConfig] = None):
    """3-arg UDF (master-compatible). cues 永远为 None — 等价 master 的纯 v/a mux。"""
    if config is None:
        config = MuxConfig()

    from nv_demo.timing import log_timing as _log_timing

    @pf.udf(return_dtype=pf.DataType.binary())
    def mux_video_audio_udf(segment_id: str, video_bytes: bytes, audio_bytes: bytes) -> bytes:
        if video_bytes is None or audio_bytes is None:
            return None

        t0 = time.perf_counter()
        try:
            result = mux_video_audio_with_subtitle(video_bytes, audio_bytes, None, config)
        except Exception as e:  # noqa: BLE001
            print(f"视频音频合轨失败: {e}")
            return None

        elapsed = time.perf_counter() - t0
        _log_timing(segment_id, "mux", elapsed, config.timing_log_path or "")
        return result

    return mux_video_audio_udf


def create_mux_video_audio_with_cues_udf(config: Optional[MuxConfig] = None):
    """4-arg UDF：第 4 个参数为 cues_json 字符串（"" 或 None 退化为 master 行为）。

    config.burn_in_subtitle=True → 像素叠加；False → mov_text 字幕轨。
    """
    if config is None:
        config = MuxConfig()

    from nv_demo.timing import log_timing as _log_timing

    @pf.udf(return_dtype=pf.DataType.binary())
    def mux_video_audio_with_cues_udf(
        segment_id: str,
        video_bytes: bytes,
        audio_bytes: bytes,
        cues_json: str,
    ) -> bytes:
        if video_bytes is None or audio_bytes is None:
            return None

        cues = _parse_cues_json(cues_json)

        t0 = time.perf_counter()
        try:
            result = mux_video_audio_with_subtitle(video_bytes, audio_bytes, cues, config)
        except Exception as e:  # noqa: BLE001
            print(f"视频音频合轨失败: {e}")
            return None

        elapsed = time.perf_counter() - t0
        _log_timing(segment_id, "mux", elapsed, config.timing_log_path or "")
        return result

    return mux_video_audio_with_cues_udf
