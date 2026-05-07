# -*- coding: utf-8 -*-
"""Regression: mux_video_audio_with_subtitle must close every PyAV container
on the exception path. Pre-ExitStack code leaked fd + libav buffers under
production TM long-running jobs.
"""

from __future__ import annotations

import io

import av
import numpy as np
import pytest

from nv_demo.mux_udf import MuxConfig, mux_video_audio_with_subtitle


@pytest.fixture(scope="module")
def silent_video_mp4() -> bytes:
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as out:
        v = out.add_stream("h264", rate=30)
        v.width, v.height, v.pix_fmt = 64, 64, "yuv420p"
        for i in range(15):
            arr = np.full((64, 64, 3), i * 8 % 256, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in v.encode(frame):
                out.mux(pkt)
        for pkt in v.encode(None):
            out.mux(pkt)
    return buf.getvalue()


@pytest.fixture(scope="module")
def short_audio_wav() -> bytes:
    from nv_demo.tts.audio_utils import wrap_pcm_as_wav
    pcm = (np.zeros(16000, dtype=np.int16)).tobytes()
    return wrap_pcm_as_wav(pcm, sample_rate=16000, channels=1)


class _TrackedContainer:
    """Pass-through proxy for an av.container.Container that records when its
    ``__exit__`` / ``close`` runs. PyAV's container types are immutable C
    classes, so wrapping is the only way to observe close events.
    """

    def __init__(self, real, on_close):
        object.__setattr__(self, "_real", real)
        object.__setattr__(self, "_on_close", on_close)
        object.__setattr__(self, "_marker", id(real))

    def __enter__(self):
        self._real.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._on_close(self._marker)
        return self._real.__exit__(exc_type, exc, tb)

    def close(self):
        self._on_close(self._marker)
        return self._real.close()

    def __getattr__(self, name):
        return getattr(self._real, name)


def test_exitstack_closes_open_containers_on_mid_function_failure(
    monkeypatch, silent_video_mp4, short_audio_wav,
):
    """Force the writer-mode ``av.open`` (output container) to raise. Earlier
    read-mode containers — video_in and audio_in — must have their close path
    invoked by ExitStack unwind, even though the failure happens before the
    function's normal close trio at the bottom.
    """
    real_open = av.open
    closed_marks: list[int] = []

    def tracking_open(*args, **kwargs):
        mode = kwargs.get("mode") or (args[1] if len(args) > 1 else "r")
        if mode == "w":
            raise RuntimeError("simulated output open failure")
        real = real_open(*args, **kwargs)
        return _TrackedContainer(real, closed_marks.append)

    monkeypatch.setattr(av, "open", tracking_open)

    with pytest.raises(RuntimeError, match="simulated output open failure"):
        mux_video_audio_with_subtitle(
            silent_video_mp4, short_audio_wav, None, MuxConfig(enable_subtitle=False),
        )

    # Two read-mode opens entered the ExitStack (video_in, audio_in) before
    # the writer failure. Both must be unwound.
    assert len(set(closed_marks)) == 2, (
        f"expected ExitStack to close exactly 2 containers, got marks={closed_marks}"
    )
