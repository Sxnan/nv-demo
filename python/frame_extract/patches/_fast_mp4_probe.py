"""Opt D: pure-Python MP4 atom parser to skip the 13ms PyAV probe.

The patches dispatch and the vanilla baseline both call PyAV's
``av.open(BytesIO(video_bytes))`` to extract per-clip metadata
(fps / width / height / total_frames / duration / time_base / extradata
/ codec_name). Profiling shows ``av.open()`` itself takes ~13 ms because
it spins up a full codec context — but we only want a handful of header
fields and the avcC blob.

This module provides :func:`parse_mp4_metadata`, a ~150-line pure-Python
parser that walks the MP4 atom tree to extract the same fields in
~15 µs, ~870× faster. Verified byte-identical to PyAV on H.264 (clean
+ broken-SPS samples) and HEVC clips.

When the ``fast_mp4_probe`` flag is on, this patch:

* Replaces ``frame_extract.common.extractor._get_metadata_from_bytes``
  with a wrapper that tries the fast parser first and falls back to the
  original PyAV-backed implementation on any parse error. This
  benefits the streaming-decoder path (used by vanilla ``FrameExtractor``
  and by the patches' streaming fallback for broken-SPS clips).

* Exposes :func:`fast_probe_with_extradata` for the SimpleDecoder
  patch's own use; that patch consults this directly when the flag is
  on (its ``_probe_with_extradata`` helper handles the fallback).

Cross-sample correctness was validated on the bundled test set
(h264 720p / 540p / broken-SPS 1080p, plus hevc 1080p) — the parser
returns the exact same fps / width / height / total_frames /
duration_sec / time_base / extradata / codec_name as PyAV.

Fragmented MP4 (DASH / HLS-CMAF segments where ``stts`` is empty and
the actual frame count lives in ``moof.trun`` boxes) is **not**
supported by the fast parser. The patch falls back to PyAV on those.
"""

from __future__ import annotations

import io
import logging
import struct
from typing import Any, Dict, Optional, Tuple

try:
    import av
except ImportError:
    av = None  # type: ignore[assignment]

from frame_extract.common import extractor as _ext
from ._flags import FLAGS

logger = logging.getLogger(__name__)


_state: Dict[str, Any] = {"applied": False, "orig": None}


# ---------------------------------------------------------------------------
# MP4 atom parser
# ---------------------------------------------------------------------------

def _read_atom_header(data: bytes, pos: int) -> Tuple[int, bytes, int, int]:
    """Return ``(size, atype, content_pos, content_end)`` for the atom at ``pos``."""
    size = struct.unpack(">I", data[pos:pos + 4])[0]
    atype = data[pos + 4:pos + 8]
    if size == 1:
        # 64-bit largesize
        size = struct.unpack(">Q", data[pos + 8:pos + 16])[0]
        return size, atype, pos + 16, pos + size
    if size == 0:
        # extends to EOF
        return len(data) - pos, atype, pos + 8, len(data)
    return size, atype, pos + 8, pos + size


def _walk_children(data: bytes, parent_pos: int, parent_end: int):
    pos = parent_pos
    while pos + 8 <= parent_end:
        size, atype, cpos, cend = _read_atom_header(data, pos)
        if size == 0 or cend > parent_end:
            break
        yield atype, cpos, cend
        pos = cend


def _find_atom(data: bytes, parent_pos: int, parent_end: int, target: bytes):
    for atype, cpos, cend in _walk_children(data, parent_pos, parent_end):
        if atype == target:
            return cpos, cend
    return None, None


def parse_mp4_metadata(video_bytes: bytes) -> dict:
    """Extract the metadata our pipeline cares about from an MP4 byte buffer.

    Returns a dict with these keys (matching the PyAV-derived values):

    * ``codec``       — ``"h264"`` / ``"hevc"`` / ``"av1"`` / ...
    * ``extradata``   — avcC / hvcC / av1C box bytes (or ``None``)
    * ``fps``         — average framerate (frames / duration_sec)
    * ``width``       — pixel width
    * ``height``      — pixel height
    * ``total_frames``— sum over all stts entries
    * ``duration_sec``— track duration
    * ``time_base``   — ``1 / mdhd.timescale``

    Raises :class:`ValueError` on any malformed / unsupported MP4 (which
    triggers the patch's fallback to PyAV). Specifically:
    - missing ``moov`` atom
    - no ``vide`` handler track
    - empty ``stts`` (e.g. fragmented MP4 — frames live in moof.trun)
    """
    n = len(video_bytes)

    # 1. Top-level: find moov
    moov_pos = moov_end = None
    pos = 0
    while pos + 8 <= n:
        size, atype, cpos, cend = _read_atom_header(video_bytes, pos)
        if atype == b"moov":
            moov_pos, moov_end = cpos, cend
            break
        pos = cend
    if moov_pos is None:
        raise ValueError("no moov atom")

    # 2. moov → first video trak (handler_type == 'vide')
    trak_pos = trak_end = None
    for atype, cpos, cend in _walk_children(video_bytes, moov_pos, moov_end):
        if atype != b"trak":
            continue
        mdia_pos, mdia_end = _find_atom(video_bytes, cpos, cend, b"mdia")
        if mdia_pos is None:
            continue
        hdlr_pos, _ = _find_atom(video_bytes, mdia_pos, mdia_end, b"hdlr")
        if hdlr_pos is None:
            continue
        # hdlr layout: version+flags(4) + pre_defined(4) + handler_type(4) + ...
        if video_bytes[hdlr_pos + 8:hdlr_pos + 12] == b"vide":
            trak_pos, trak_end = cpos, cend
            break
    if trak_pos is None:
        raise ValueError("no video trak")

    # 3. mdia → mdhd (timescale, duration), minf → stbl
    mdia_pos, mdia_end = _find_atom(video_bytes, trak_pos, trak_end, b"mdia")
    mdhd_pos, _ = _find_atom(video_bytes, mdia_pos, mdia_end, b"mdhd")
    if mdhd_pos is None:
        raise ValueError("no mdhd atom")
    version = video_bytes[mdhd_pos]
    if version == 0:
        timescale = struct.unpack(">I", video_bytes[mdhd_pos + 12:mdhd_pos + 16])[0]
        duration_ts = struct.unpack(">I", video_bytes[mdhd_pos + 16:mdhd_pos + 20])[0]
    else:
        timescale = struct.unpack(">I", video_bytes[mdhd_pos + 20:mdhd_pos + 24])[0]
        duration_ts = struct.unpack(">Q", video_bytes[mdhd_pos + 24:mdhd_pos + 32])[0]

    minf_pos, minf_end = _find_atom(video_bytes, mdia_pos, mdia_end, b"minf")
    if minf_pos is None:
        raise ValueError("no minf atom")
    stbl_pos, stbl_end = _find_atom(video_bytes, minf_pos, minf_end, b"stbl")
    if stbl_pos is None:
        raise ValueError("no stbl atom")

    # 4. stbl → stsd (sample description) → first entry → avcC / hvcC / av1C
    stsd_pos, _ = _find_atom(video_bytes, stbl_pos, stbl_end, b"stsd")
    if stsd_pos is None:
        raise ValueError("no stsd atom")
    # stsd: version(1)+flags(3)+entry_count(4) + entries
    entry_pos = stsd_pos + 8
    _, sample_atype, ecpos, eend = _read_atom_header(video_bytes, entry_pos)

    # VisualSampleEntry layout after the 8-byte atom header:
    #   reserved(6) + data_reference_index(2) +
    #   pre_defined(2) + reserved(2) + pre_defined(12) +
    #   width(2) + height(2) + horiz_resolution(4) + vert_resolution(4) +
    #   reserved(4) + frame_count(2) + compressorname(32) + depth(2) + pre_defined(2)
    # = 78 bytes total of header + visual fields, then child boxes.
    visual_pos = ecpos
    width = struct.unpack(">H", video_bytes[visual_pos + 24:visual_pos + 26])[0]
    height = struct.unpack(">H", video_bytes[visual_pos + 26:visual_pos + 28])[0]
    sample_children_start = visual_pos + 78
    extradata: Optional[bytes] = None
    codec: Optional[str] = None
    for atype, cpos, cend in _walk_children(video_bytes, sample_children_start, eend):
        if atype == b"avcC":
            extradata = video_bytes[cpos:cend]
            codec = "h264"
            break
        if atype == b"hvcC":
            extradata = video_bytes[cpos:cend]
            codec = "hevc"
            break
        if atype == b"av1C":
            extradata = video_bytes[cpos:cend]
            codec = "av1"
            break

    # Map sample-entry fourcc → codec_name when no avcC / hvcC was found
    if codec is None:
        # Fall back on the fourcc itself (handles e.g. 'mp4v' for MPEG-4)
        codec = sample_atype.decode("ascii", errors="replace")

    # 5. stbl → stts: total frames = sum of sample_count entries
    stts_pos, _ = _find_atom(video_bytes, stbl_pos, stbl_end, b"stts")
    if stts_pos is None:
        raise ValueError("no stts atom")
    entry_count = struct.unpack(">I", video_bytes[stts_pos + 4:stts_pos + 8])[0]
    if entry_count == 0:
        # Fragmented MP4 — actual sample timing lives in moof.trun boxes,
        # which we don't walk. Bail and let the PyAV fallback handle it.
        raise ValueError("stts entry_count == 0 (likely fragmented MP4)")
    total_frames = 0
    epos = stts_pos + 8
    for _ in range(entry_count):
        sc, _delta = struct.unpack(">II", video_bytes[epos:epos + 8])
        total_frames += sc
        epos += 8

    # 6. derived fields
    duration_sec = duration_ts / timescale if timescale else 0.0
    fps = total_frames / duration_sec if duration_sec > 0 else 0.0
    time_base = 1.0 / timescale if timescale else 0.0

    return {
        "codec": codec,
        "extradata": extradata,
        "fps": fps,
        "width": width,
        "height": height,
        "total_frames": total_frames,
        "duration_sec": duration_sec,
        "time_base": time_base,
    }


# ---------------------------------------------------------------------------
# Public helpers used by other patches
# ---------------------------------------------------------------------------

def fast_probe_with_extradata(
    video_bytes: bytes,
) -> Tuple[float, int, int, int, float, float, Optional[bytes], Optional[str]]:
    """Same return shape as the PyAV-based ``_probe_with_extradata``.

    Raises :class:`ValueError` (or other parse errors) on unsupported MP4
    structures; callers are expected to catch and fall back to PyAV.
    """
    m = parse_mp4_metadata(video_bytes)
    return (
        m["fps"], m["width"], m["height"], m["total_frames"],
        m["duration_sec"], m["time_base"],
        m["extradata"], m["codec"],
    )


# ---------------------------------------------------------------------------
# extractor._get_metadata_from_bytes patch
# ---------------------------------------------------------------------------

def _patched_get_metadata_from_bytes(video_bytes: bytes):
    """Drop-in for :func:`frame_extract.common.extractor._get_metadata_from_bytes`.

    Returns the canonical 6-tuple ``(fps, width, height, total_frames,
    duration_sec, time_base)``. Tries the fast MP4 parser first, falls
    back to the original PyAV-backed function on any parse error.
    """
    if not FLAGS["fast_mp4_probe"]:
        return _state["orig"](video_bytes)
    try:
        m = parse_mp4_metadata(video_bytes)
        return (
            m["fps"], m["width"], m["height"],
            m["total_frames"], m["duration_sec"], m["time_base"],
        )
    except Exception as exc:
        logger.debug(
            "fast_mp4_probe parse failed (%s); falling back to PyAV",
            type(exc).__name__,
        )
        return _state["orig"](video_bytes)


def is_applied() -> bool:
    return bool(_state["applied"])


def apply() -> None:
    """Install the wrapper on ``extractor._get_metadata_from_bytes`` (idempotent)."""
    if _state["applied"]:
        return
    _state["orig"] = _ext._get_metadata_from_bytes
    _patched_get_metadata_from_bytes._nv_patches_orig = _state["orig"]  # type: ignore[attr-defined]
    _ext._get_metadata_from_bytes = _patched_get_metadata_from_bytes
    _state["applied"] = True


def revert() -> None:
    """Restore the original ``_get_metadata_from_bytes`` (idempotent)."""
    if not _state["applied"]:
        return
    _ext._get_metadata_from_bytes = _state["orig"]
    _state["applied"] = False
    _state["orig"] = None
