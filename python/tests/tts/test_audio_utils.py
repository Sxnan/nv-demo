# -*- coding: utf-8 -*-
"""Regression tests for audio_utils.

CRITICAL — pad_audio is the RTMP V/A drift fix (C5 in plan). If padding
breaks, downstream HLS fragments flap with EXT-X-DISCONTINUITY between every
TS file. These tests are the safety net against accidental regression.
"""

from __future__ import annotations

import io
import struct

import pytest

from nv_demo.tts.audio_utils import (
    detect_codec,
    extract_pcm_from_wav,
    pad_audio,
    pad_pcm_wav,
    wrap_pcm_as_wav,
)


SAMPLE_RATE = 24000


def _make_wav(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    return wrap_pcm_as_wav(pcm, sample_rate=sample_rate, channels=1, bits=16)


class TestWrapAndExtract:
    def test_round_trip_byte_identical(self):
        pcm = b"\x12\x34" * 1000  # 1000 samples
        wav = _make_wav(pcm)
        recovered = extract_pcm_from_wav(wav)
        assert recovered == pcm

    def test_extract_returns_none_for_non_wav(self):
        assert extract_pcm_from_wav(b"not a wav file at all") is None
        assert extract_pcm_from_wav(b"") is None

    def test_wrap_header_size_correct(self):
        pcm = b"\x00" * 100
        wav = _make_wav(pcm)
        # RIFF size = total - 8
        riff_size = int.from_bytes(wav[4:8], "little")
        assert riff_size == len(wav) - 8

    def test_wrap_fmt_chunk_advertises_correct_format(self):
        wav = _make_wav(b"\x00" * 100)
        # fmt chunk at offset 12, payload starts at 20
        assert wav[12:16] == b"fmt "
        fmt_size = int.from_bytes(wav[16:20], "little")
        assert fmt_size == 16
        audio_format = int.from_bytes(wav[20:22], "little")
        channels = int.from_bytes(wav[22:24], "little")
        sample_rate = int.from_bytes(wav[24:28], "little")
        bits = int.from_bytes(wav[34:36], "little")
        assert audio_format == 1   # PCM
        assert channels == 1
        assert sample_rate == SAMPLE_RATE
        assert bits == 16


class TestPadPcmWav:
    def test_pad_appends_silence(self):
        pcm = b"\xff\x7f" * 1000  # non-zero samples
        wav = _make_wav(pcm)
        original_len = len(wav)
        padded = pad_pcm_wav(wav, sample_rate=SAMPLE_RATE, n_channels=1, pad_seconds=1.0)
        # 1 sec * 24000 samples * 2 bytes = 48000 bytes appended
        assert len(padded) == original_len + 48000

    def test_pad_updates_riff_and_data_size(self):
        pcm = b"\xff\x7f" * 100
        wav = _make_wav(pcm)
        padded = pad_pcm_wav(wav, sample_rate=SAMPLE_RATE, n_channels=1, pad_seconds=0.5)
        riff_size = int.from_bytes(padded[4:8], "little")
        assert riff_size == len(padded) - 8
        # data chunk size: find at offset 36 (after fmt chunk)
        assert padded[36:40] == b"data"
        data_size = int.from_bytes(padded[40:44], "little")
        # expect original 200 bytes + 0.5s × 24000 × 2 = 24000 bytes silence
        assert data_size == 200 + 24000

    def test_pad_passthrough_for_non_wav(self):
        garbage = b"this is not a wav file"
        assert pad_pcm_wav(garbage, sample_rate=SAMPLE_RATE, n_channels=1) == garbage


class TestPadAudioRegression:
    """C5 regression guard: pad_audio MUST extend short TTS audio to ≥ 20s of
    silence so RTMP downstream V/A drift stays bounded."""

    def test_short_pcm_wav_is_padded_to_at_least_20s(self):
        # 100ms of audio (2400 samples × 2 bytes)
        pcm = b"\x10\x20" * 2400
        wav = _make_wav(pcm)
        padded = pad_audio(wav)
        # 20s × 24000Hz × 1 ch × 2 bytes = 960000 PCM bytes minimum
        # (plus header). Total length should be much greater than original.
        recovered_pcm = extract_pcm_from_wav(padded)
        assert recovered_pcm is not None
        assert len(recovered_pcm) >= 20 * SAMPLE_RATE * 2

    def test_pad_audio_preserves_original_audio_data(self):
        """Padding appends silence; the head bytes must match the original PCM."""
        pcm = b"\x10\x20" * 2400
        wav = _make_wav(pcm)
        padded = pad_audio(wav)
        recovered_pcm = extract_pcm_from_wav(padded)
        # First 4800 bytes of PCM should match (the original 100ms of audio)
        assert recovered_pcm[:len(pcm)] == pcm
        # Tail should be zeros (silence)
        assert all(b == 0 for b in recovered_pcm[len(pcm):len(pcm) + 100])


class TestDetectCodec:
    def test_detects_pcm_wav(self):
        wav = _make_wav(b"\x00\x00" * 100)
        codec, rate, ch = detect_codec(wav)
        # PyAV reports pcm_s16le for our standard wrap
        assert codec == "pcm_s16le"
        assert rate == SAMPLE_RATE
        assert ch == 1

    def test_returns_zeros_for_garbage(self):
        codec, rate, ch = detect_codec(b"garbage")
        assert codec is None
        assert rate == 0
        assert ch == 0
