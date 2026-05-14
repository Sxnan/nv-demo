# -*- coding: utf-8 -*-
"""字幕像素叠加（burn-in）模块。

为什么独立成模块：
  - mux_udf 的核心是 packet-copy remux + mov_text 软字幕，所有 PTS rebase / 截断
    逻辑围绕 packet 层运转
  - burn-in 是另一种数据通路：解码 → PIL drawtext → re-encode H.264，跟 packet-copy
    不共享代码路径
  - 抽出后 mux_udf.py 只负责 dispatch（"要不要 burn-in"），细节全部封装在此

为什么需要 burn-in：
  - mov_text 软字幕在 RTMP 协议层无字幕 message type → 被 RtmpSinkFunction grab
    出来时丢弃 → HLS 输出不含字幕 → Safari/iOS 看不到
  - burn-in 把字幕直接画到 video 像素上，作为画面一部分透过 RTMP/HLS 链路传到客户端

代价：
  - 必须 video re-encode（解码 + PIL draw + 编码所有帧），5s 1080p ≈ +3-7s CPU
  - 输出 mp4 比 packet-copy 大 5-10x（H.264 ultrafast preset 默认 crf=23）
  - 字幕样式固定（不能在播放器端关 / 改字号 / 改语言）
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import av


# 字体随 nv_demo/assets/fonts/ 一起打进 code zip，线上不依赖系统中文字体。
# 优先用 importlib.resources 读 package data —— PyFlink `-pyfs` 把 nv-demo-code.zip
# 加到 sys.path（zipimport），filesystem path 在 zip 内不可读，但 importlib.resources
# 能透过 zipimport loader 拿到字节流。
DEFAULT_FONT_PACKAGE = "nv_demo.assets.fonts"
DEFAULT_FONT_RESOURCE = "NotoSansSC-Regular.otf"
# Filesystem fallback for non-zipped local dev runs
DEFAULT_FONT_PATH = str(
    Path(__file__).resolve().parent / "assets" / "fonts" / DEFAULT_FONT_RESOURCE
)


def _load_font_bytes(font_path: str) -> Optional[bytes]:
    """Read font bytes from filesystem; if that fails, try importlib.resources
    (handles PyFlink -pyfs zipimport case where __file__ is a virtual path).

    Returns None if both paths fail (caller falls back to PIL default bitmap font).
    """
    # 1) Try filesystem (works for local dev + non-zipped deploys)
    try:
        with open(font_path, "rb") as f:
            return f.read()
    except (OSError, FileNotFoundError):
        pass
    # 2) Fallback to package data (works inside zipimport)
    try:
        from importlib.resources import files
        return (files(DEFAULT_FONT_PACKAGE) / DEFAULT_FONT_RESOURCE).read_bytes()
    except Exception as exc:
        print(f"[subtitle_burn_in] importlib.resources font lookup failed: {exc!r}")
        return None


@dataclass(frozen=True)
class BurnInOptions:
    """字幕 burn-in 渲染参数。

    font_path:           TTF/OTF 字体路径（默认 NotoSansSC，覆盖中日韩基本字符）。
                         读取顺序：filesystem path → importlib.resources package
                         data (handles PyFlink zipimport)
    font_size_ratio:     字号占视频高度比例（0.06 = 1080p ≈ 65px / 540p ≈ 32px）
    font_size_min:       字号绝对下限（防止低分辨率视频字号过小看不清；默认 36px）
    margin_bottom_ratio: 字幕底边 margin 占视频高度比例（0.08 = 1080p ≈ 86px）
    max_width_ratio:     单行字幕最大宽度占视频宽度比例（默认 0.9 = 两侧各留 5%）。
                         超过则按标点 [，。、；！？] 切多行；找不到标点回退到字符切。
    line_spacing_ratio:  行间距占字号比例（0.3 = 13px @ 43px font）
    max_lines:           最多渲染行数（防止超长 cue 占满半屏；超出截断 + "…"）
    video_codec:         输出 video codec（默认 h264，与 RTMP/HLS 兼容）
    video_preset:        H.264 preset（ultrafast 平衡延迟，slow 平衡质量）
    video_crf:           H.264 crf（23 默认；越小越好越大；18-28 常用）
    keyframe_interval_sec: IDR 间隔（秒）。libx264 默认 keyint=250 帧（10s）+
                         scenecut=40 让 IDR 完全跟内容走 — 平稳镜头段（如远景、
                         定格）可能 5-7s 没有 IDR，nginx-rtmp hls_fragment=2s
                         只能切到下一个 IDR，HLS 段被拉长 → player buffer 紧张
                         强制 seek live tail，体感"画面跳几秒"。设 1.0 与源端
                         ffmpeg `-g 25 -keyint_min 25` 对齐。
    """
    font_path: str = DEFAULT_FONT_PATH
    font_size_ratio: float = 0.06
    font_size_min: int = 36
    margin_bottom_ratio: float = 0.08
    max_width_ratio: float = 0.9
    line_spacing_ratio: float = 0.3
    max_lines: int = 3
    video_codec: str = "h264"
    video_preset: str = "ultrafast"
    video_crf: int = 23
    keyframe_interval_sec: float = 1.0


def _normalize_cues(cues) -> List[Tuple[int, int, str]]:
    """Accept list of either tuple or pyflink.common.Row. Return list of plain tuples.

    pyflink Row supports __iter__ ordered by sorted field names. Our schema field
    names (begin_ms, end_ms, text) happen to sort to that exact positional order
    so unpacking works, but normalizing once up-front makes the burn-in path
    independent of input shape.
    """
    out: List[Tuple[int, int, str]] = []
    for c in cues:
        if hasattr(c, "begin_ms") and hasattr(c, "end_ms") and hasattr(c, "text"):
            out.append((int(c.begin_ms), int(c.end_ms), str(c.text)))
        else:
            begin_ms, end_ms, text = c
            out.append((int(begin_ms), int(end_ms), str(text)))
    return out


def _find_active_cue_text(cues: List[Tuple[int, int, str]], pts_ms: int) -> Optional[str]:
    """Return text of the cue covering pts_ms, or None.

    Linear scan — N is small (~3-15 句级 cues per 5-30s clip).
    """
    for begin_ms, end_ms, text in cues:
        if begin_ms <= pts_ms < end_ms:
            return text
    return None


# 中英文换行边界（按优先级：句号 > 逗号 > 顿号 / 分号）。
_WRAP_BOUNDARIES = "，。、；！？,;"


def _measure_text(draw, text, font) -> Tuple[int, int]:
    """Return (width, height) in pixels. Pillow >=10 uses textbbox; older textsize."""
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]
    except AttributeError:
        return draw.textsize(text, font=font)


def _wrap_text(draw, text: str, font, max_width: int, max_lines: int) -> List[str]:
    """Wrap `text` into ≤ max_lines lines, each ≤ max_width pixels.

    Algorithm:
      1. If full text fits in one line → return as-is.
      2. Otherwise estimate chars-per-line by ratio (full_width / max_width).
      3. For each line, try to break at a punctuation in [_WRAP_BOUNDARIES]
         within the [pos, pos+chars_per_line] window; fall back to hard cut.
      4. If we'd exceed max_lines, truncate last line + append "…".

    Punctuation-first split keeps Chinese subtitles natural (don't break
    "比分扩大" mid-phrase).
    """
    full_w, _ = _measure_text(draw, text, font)
    if full_w <= max_width:
        return [text]

    # Estimate per-line capacity (assumes roughly equal char widths — true for CJK)
    chars_per_line = max(1, int(len(text) * max_width / full_w))

    lines: List[str] = []
    pos = 0
    while pos < len(text) and len(lines) < max_lines:
        end = min(pos + chars_per_line, len(text))
        # Try to find a punctuation boundary in (pos, end] (scan from the right)
        split_at = end
        if end < len(text):
            for i in range(end, pos, -1):
                if text[i - 1] in _WRAP_BOUNDARIES:
                    split_at = i
                    break
        line = text[pos:split_at]
        # Verify visually fits; if punctuation choice produced an over-wide line
        # (mixed Latin chars wider than estimate), fall back to hard cut.
        line_w, _ = _measure_text(draw, line, font)
        while line_w > max_width and len(line) > 1:
            line = line[:-1]
            line_w, _ = _measure_text(draw, line, font)
            split_at = pos + len(line)
        lines.append(line)
        pos = split_at

    # If we ran out of lines but still have text, ellipsis-truncate the last line
    if pos < len(text) and lines:
        last = lines[-1].rstrip()
        if not last.endswith("…"):
            # Trim until "last + …" fits
            while True:
                candidate = last + "…"
                cand_w, _ = _measure_text(draw, candidate, font)
                if cand_w <= max_width or len(last) <= 1:
                    lines[-1] = candidate
                    break
                last = last[:-1]
    return lines


def _draw_subtitle_on_image(img, text: str, font, margin_bottom: int,
                            max_width: int, line_spacing: int, max_lines: int) -> None:
    """Draw `text` centered at the bottom of `img` with a black outline.

    Auto-wraps to ≤ max_lines lines, each ≤ max_width pixels. Multiple lines
    stack from top of subtitle area down (last line sits at margin_bottom from
    bottom). Outline ensures readability over any video background.
    """
    from PIL import ImageDraw

    draw = ImageDraw.Draw(img)
    img_w, img_h = img.size

    lines = _wrap_text(draw, text, font, max_width, max_lines)
    line_h = _measure_text(draw, "测Mg", font)[1]  # representative line height
    total_h = len(lines) * line_h + (len(lines) - 1) * line_spacing

    # Top of subtitle block (so the last line ends at margin_bottom from bottom)
    y_top = img_h - margin_bottom - total_h

    outline_w = max(2, font.size // 16)
    for i, line in enumerate(lines):
        line_w, _ = _measure_text(draw, line, font)
        x = (img_w - line_w) // 2
        y = y_top + i * (line_h + line_spacing)
        # Black 8-direction outline + white fill
        for dx in (-outline_w, 0, outline_w):
            for dy in (-outline_w, 0, outline_w):
                if dx == 0 and dy == 0:
                    continue
                draw.text((x + dx, y + dy), line, font=font, fill=(0, 0, 0))
        draw.text((x, y), line, font=font, fill=(255, 255, 255))


def burn_in_video_stream(
    *,
    video_in: "av.container.InputContainer",
    in_v_stream,
    output: "av.container.OutputContainer",
    cues,
    v_base: int,
    video_duration_sec: float,
    options: Optional[BurnInOptions] = None,
    anchor_ms: int = 0,
) -> None:
    """Decode `video_in` → PIL drawtext per-frame → encode H.264 to `output`.

    Caller responsibilities:
      - `video_in` already opened on input mp4 (read-mode)
      - `output` already opened (write-mode); audio + subtitle streams (if any)
        added separately by caller. This function adds ONE h264 video stream.
      - `v_base` computed from caller's first video packet via _pts_baseline
        (so the burned video is anchored to pts=0 same as audio rebase)
      - `cues` may be list[tuple] or list[pyflink.common.Row] — auto-normalized
      - `anchor_ms` shifts all cue timestamps so subtitle pixels align with the
        audio anchor offset.

    No return value; mutates `output` by adding video stream + muxing packets.
    """
    from PIL import ImageFont

    if options is None:
        options = BurnInOptions()

    # Shift cue timestamps by anchor_ms to align subtitle pixels with the
    # audio's anchor offset. Downstream loops still read the (now shifted)
    # cues variable.
    if cues and anchor_ms:
        cues = [(b + anchor_ms, e + anchor_ms, t) for (b, e, t) in _normalize_cues(cues)]

    # Load font (size scaled to video height, clamped to absolute minimum)
    height = in_v_stream.codec_context.height
    width = in_v_stream.codec_context.width
    font_size = max(options.font_size_min, int(height * options.font_size_ratio))
    margin_bottom = max(options.font_size_min, int(height * options.margin_bottom_ratio))
    max_text_width = max(1, int(width * options.max_width_ratio))
    line_spacing = max(2, int(font_size * options.line_spacing_ratio))

    font_bytes = _load_font_bytes(options.font_path)
    if font_bytes is None:
        print(f"[subtitle_burn_in] WARN: font bytes unavailable; "
              f"CJK will render as boxes. Tried path={options.font_path}")
        font = ImageFont.load_default()
    else:
        try:
            font = ImageFont.truetype(io.BytesIO(font_bytes), size=font_size)
        except Exception as exc:
            print(f"[subtitle_burn_in] WARN: ImageFont.truetype failed ({exc!r}); "
                  f"falling back to PIL default.")
            font = ImageFont.load_default()

    # Configure H.264 encoder
    fps = in_v_stream.average_rate or in_v_stream.guessed_rate or 30
    out_v_stream = output.add_stream(options.video_codec, rate=fps)
    out_v_stream.width = in_v_stream.codec_context.width
    out_v_stream.height = in_v_stream.codec_context.height
    out_v_stream.pix_fmt = "yuv420p"
    # Match input time_base so PTS arithmetic stays integer-clean
    out_v_stream.time_base = in_v_stream.time_base
    # Force IDR cadence so nginx-rtmp hls_fragment can cut on regular boundaries
    # (see BurnInOptions.keyframe_interval_sec docstring for why).
    keyint = max(1, int(round(float(fps) * options.keyframe_interval_sec)))
    out_v_stream.codec_context.options = {
        "preset": options.video_preset,
        "crf": str(options.video_crf),
        "g": str(keyint),
        "keyint_min": str(keyint),
    }

    cues_normalized = _normalize_cues(cues) if cues else []

    # Decode → optional draw → encode loop
    for frame in video_in.decode(in_v_stream):
        if frame.pts is None:
            continue
        rebased_pts = frame.pts - v_base
        if rebased_pts < 0:
            continue
        pts_sec = float(rebased_pts * frame.time_base)
        if pts_sec > video_duration_sec:
            break

        active_text = _find_active_cue_text(cues_normalized, int(pts_sec * 1000))
        if active_text:
            img = frame.to_image()
            _draw_subtitle_on_image(
                img, active_text, font, margin_bottom,
                max_width=max_text_width,
                line_spacing=line_spacing,
                max_lines=options.max_lines,
            )
            new_frame = av.VideoFrame.from_image(img)
            new_frame.pts = rebased_pts
            new_frame.time_base = in_v_stream.time_base
            for pkt in out_v_stream.encode(new_frame):
                pkt.stream = out_v_stream
                output.mux(pkt)
        else:
            # No active cue — still must re-encode (frame already decoded;
            # can't go back to packet-copy mid-stream)
            frame.pts = rebased_pts
            for pkt in out_v_stream.encode(frame):
                pkt.stream = out_v_stream
                output.mux(pkt)

    # Flush encoder
    for pkt in out_v_stream.encode():
        pkt.stream = out_v_stream
        output.mux(pkt)
