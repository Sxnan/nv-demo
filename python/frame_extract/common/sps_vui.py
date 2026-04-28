"""H.264 SPS VUI timing pre-scan for SimpleDecoder gating.

Consumed by :mod:`frame_extract.patches._simpledecoder` to decide whether
each incoming clip is safe to feed to ``PyNvVideoCodec.SimpleDecoder``.

Background
----------
``PyNvVideoCodec.SimpleDecoder`` (and ``ThreadedDecoder``) crash with a C++
``SIGFPE`` (floating-point exception, division by zero) during construction
on some otherwise-valid H.264 MP4 files. The SIGFPE cannot be caught from
Python — the worker process dies — so the only safe production strategy
is to pre-screen each clip and route the unsafe ones to the streaming
demuxer fallback.

The known crash pattern is a malformed ``num_units_in_tick`` field in the
H.264 SPS VUI timing info (a real reproducer was a Pexels-derived clip
muxed by L-SMASH circa 2021):

    SPS VUI timing      | broken sample  | healthy sample
    --------------------+----------------+----------------
    num_units_in_tick   |              1 |           1001
    time_scale          |          60000 |          60000
    implied fps         | 30000 (broken) |  29.97 (sane)

Patching the SPS NAL to set ``num_units_in_tick=1001`` and re-muxing turns
the SIGFPE into a successful decode (verified end-to-end). The
container-level ``time_base`` is correct in both files, which is why the
streaming ``CreateDemuxer`` + ``CreateDecoder`` path tolerates the same
bytes — it doesn't pre-allocate decoder cache slots from SPS VUI.

This module does a **pure-Python, < 1 ms** parse of the H.264 ``avcC``
box's embedded SPS NAL up to the VUI timing fields, returning a verdict
suitable for routing each clip to either:

* the SimpleDecoder + ``reconfigure_decoder`` cross-clip-reuse path
  (engaged by the ``simpledecoder_reuse`` patch flag), or
* the always-safe streaming demuxer fallback.

The check is conservative: any parse error or out-of-range implied fps
yields ``False`` (route to the fallback).
"""

from __future__ import annotations

import logging
import struct
from typing import Optional

logger = logging.getLogger(__name__)

# Sane real-video fps range (broadcast: 24 / 25 / 30 / 50 / 60 / 120 / 240).
# Anything outside this window is almost certainly a malformed VUI.
_MIN_SANE_FPS = 1.0
_MAX_SANE_FPS = 240.0


def _strip_emulation_prevention(rbsp_with_ep: bytes) -> bytes:
    """Remove H.264 emulation-prevention bytes (``0x000003`` → ``0x0000``)."""
    out = bytearray()
    i = 0
    n = len(rbsp_with_ep)
    while i < n:
        if (
            i + 2 < n
            and rbsp_with_ep[i] == 0
            and rbsp_with_ep[i + 1] == 0
            and rbsp_with_ep[i + 2] == 3
        ):
            out.extend(rbsp_with_ep[i:i + 2])
            i += 3
        else:
            out.append(rbsp_with_ep[i])
            i += 1
    return bytes(out)


class _BitReader:
    __slots__ = ("data", "pos", "n")

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0
        self.n = len(data) * 8

    def u(self, n: int) -> int:
        if self.pos + n > self.n:
            raise EOFError("BitReader: out of bounds")
        v = 0
        for _ in range(n):
            byte_idx = self.pos // 8
            bit_idx = 7 - (self.pos % 8)
            v = (v << 1) | ((self.data[byte_idx] >> bit_idx) & 1)
            self.pos += 1
        return v

    def ue(self) -> int:
        zeros = 0
        while self.pos < self.n and self.u(1) == 0:
            zeros += 1
            if zeros > 31:
                return 0
        if zeros == 0:
            return 0
        return (1 << zeros) - 1 + self.u(zeros)

    def se(self) -> int:
        v = self.ue()
        return (v + 1) // 2 if v & 1 else -(v // 2)


def _extract_first_sps_nal_from_avcc(extradata: bytes) -> Optional[bytes]:
    """Parse an ``avcC`` box and return the first SPS NAL unit (incl. NAL header).

    Returns ``None`` if extradata is too short, version mismatched, or there is
    no SPS recorded (NumOfSequenceParameterSets == 0).
    """
    if not extradata or len(extradata) < 7:
        return None
    if extradata[0] != 1:
        return None  # not avcC (could be hvcC, av1C, etc.)
    num_sps = extradata[5] & 0x1F
    if num_sps == 0:
        return None
    pos = 6
    if pos + 2 > len(extradata):
        return None
    sps_size = struct.unpack(">H", extradata[pos:pos + 2])[0]
    pos += 2
    if sps_size == 0 or pos + sps_size > len(extradata):
        return None
    return extradata[pos:pos + sps_size]


def _parse_sps_until_vui_timing(rbsp: bytes) -> Optional[dict]:
    """Parse a SPS RBSP up to and including ``num_units_in_tick`` / ``time_scale``.

    Returns a dict with the relevant VUI timing fields if present, or ``None``
    if VUI timing isn't present (in which case there is no SPS-level timing
    that could be malformed). Returns ``None`` on any parse error too.
    """
    try:
        br = _BitReader(rbsp)
        profile_idc = br.u(8)
        br.u(8)  # constraint_set_flags + reserved_zero_2bits
        br.u(8)  # level_idc
        br.ue()  # seq_parameter_set_id
        if profile_idc in (
            100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135
        ):
            chroma_format_idc = br.ue()
            if chroma_format_idc == 3:
                br.u(1)  # separate_colour_plane_flag
            br.ue()  # bit_depth_luma_minus8
            br.ue()  # bit_depth_chroma_minus8
            br.u(1)  # qpprime_y_zero_transform_bypass_flag
            if br.u(1):  # seq_scaling_matrix_present_flag
                # Bail: walking scaling lists is overkill for a sanity check
                return None
        br.ue()  # log2_max_frame_num_minus4
        poc_type = br.ue()
        if poc_type == 0:
            br.ue()  # log2_max_pic_order_cnt_lsb_minus4
        elif poc_type == 1:
            br.u(1)  # delta_pic_order_always_zero_flag
            br.se()  # offset_for_non_ref_pic
            br.se()  # offset_for_top_to_bottom_field
            n = br.ue()
            for _ in range(n):
                br.se()
        br.ue()  # max_num_ref_frames
        br.u(1)  # gaps_in_frame_num_value_allowed_flag
        br.ue()  # pic_width_in_mbs_minus1
        br.ue()  # pic_height_in_map_units_minus1
        if br.u(1) == 0:  # frame_mbs_only_flag
            br.u(1)  # mb_adaptive_frame_field_flag
        br.u(1)  # direct_8x8_inference_flag
        if br.u(1):  # frame_cropping_flag
            br.ue(); br.ue(); br.ue(); br.ue()
        if br.u(1) == 0:  # vui_parameters_present_flag
            return {"vui_present": False}

        if br.u(1):  # aspect_ratio_info_present_flag
            idc = br.u(8)
            if idc == 255:  # Extended_SAR
                br.u(16); br.u(16)
        if br.u(1):  # overscan_info_present_flag
            br.u(1)
        if br.u(1):  # video_signal_type_present_flag
            br.u(3); br.u(1)
            if br.u(1):  # colour_description_present_flag
                br.u(8); br.u(8); br.u(8)
        if br.u(1):  # chroma_loc_info_present_flag
            br.ue(); br.ue()
        if br.u(1) == 0:  # timing_info_present_flag
            return {"vui_present": True, "timing_info_present": False}
        nuit = br.u(32)
        ts = br.u(32)
        return {
            "vui_present": True,
            "timing_info_present": True,
            "num_units_in_tick": nuit,
            "time_scale": ts,
        }
    except (EOFError, ValueError):
        return None


def is_sps_vui_safe_for_simpledecoder(
    extradata: Optional[bytes],
    codec_name: Optional[str] = None,
) -> bool:
    """Decide whether the H.264 SPS VUI timing of this MP4 is safe for SimpleDecoder.

    Args:
        extradata: ``avcC`` bytes from PyAV's
            ``stream.codec_context.extradata`` (or any equivalent source).
        codec_name: Optional PyAV codec name (e.g. ``'h264'``, ``'hevc'``).
            When non-h264, this returns ``True`` (we have no known crash
            pattern outside H.264 in this environment).

    Returns:
        ``True``  → safe to feed to ``SimpleDecoder``.
        ``False`` → known-bad VUI timing pattern; route to streaming fallback.

    Cost: one ``avcC`` parse + a few hundred bits of SPS, **< 1 ms**.

    Heuristic:
        * No extradata or non-H.264 codec → safe (let the decoder try; the
          known crash pattern is H.264-specific).
        * No VUI timing → safe (without VUI timing the C++ side cannot derive
          a fps, so it won't divide by anything weird).
        * VUI timing present but ``num_units_in_tick == 0`` → unsafe.
        * VUI timing implies ``fps = time_scale / (2 * num_units_in_tick)``
          outside ``[1, 240]`` → unsafe.
    """
    if codec_name is not None and codec_name.lower() not in ("h264", "avc", "avc1"):
        return True
    sps_nal = _extract_first_sps_nal_from_avcc(extradata or b"")
    if sps_nal is None:
        return True  # no parsable avcC; let the decoder decide
    if len(sps_nal) < 2:
        return True
    rbsp = _strip_emulation_prevention(bytes(sps_nal[1:]))  # skip NAL header
    info = _parse_sps_until_vui_timing(rbsp)
    if info is None:
        # Couldn't parse cleanly — be conservative (stream fallback is safe
        # but slower). Logged at DEBUG so production can opt-in.
        logger.debug(
            "SPS parse failed for SimpleDecoder gating; defaulting to unsafe"
        )
        return False
    if not info.get("vui_present") or not info.get("timing_info_present"):
        return True
    nuit = info["num_units_in_tick"]
    ts = info["time_scale"]
    if nuit <= 0 or ts <= 0:
        return False
    fps = ts / (2.0 * nuit)
    if not (_MIN_SANE_FPS <= fps <= _MAX_SANE_FPS):
        logger.info(
            "SPS VUI timing implies fps=%.3f (outside [%g, %g]); "
            "routing to streaming decoder fallback",
            fps, _MIN_SANE_FPS, _MAX_SANE_FPS,
        )
        return False
    return True
