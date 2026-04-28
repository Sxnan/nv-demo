"""Real-GPU parity tests for the monkey-patch package.

Asserts that for every flag combination, the patched ``FrameExtractor``
produces **byte-identical** JPEG output to the **vanilla baseline**
(`patches.revert()` first → no monkey patches installed). This is the
production-safety guarantee: no flag combination changes visible output;
patches only change wall-clock speed.

These tests need a real GPU + real sample MP4s. They're skipped
automatically when either is unavailable. Sample locations searched, in
priority order:

1. ``$NV_PATCH_TEST_SAMPLES`` (override for CI)
2. ``<repo_root>/sample_video/`` (when contributed inside a parent repo
   that ships sample MP4s)
3. Sibling ``sample_video/`` directories one or two levels up the tree
   (handles nested layouts, e.g. ``final/`` contributed inside ``nv-demo``)

Run::

    PYTHONPATH=. CUDA_VISIBLE_DEVICES=7 \\
        python -m pytest frame_extract/tests/test_patches_parity.py -v -s
"""

from __future__ import annotations

import io
import os
from itertools import product
from pathlib import Path
from typing import List

import pytest

from frame_extract.common.config import ExtractionConfig

np = pytest.importorskip("numpy")
PIL_Image = pytest.importorskip("PIL.Image")
pytest.importorskip("PyNvVideoCodec")
pytest.importorskip("cvcuda")
pytest.importorskip("nvidia.nvimgcodec")
pytest.importorskip("torch")


def _candidate_sample_dirs() -> List[Path]:
    """Yield directories that may contain sample MP4 fixtures.

    Order matters — the first existing directory wins. Designed to be
    portable across local checkouts (where ``sample_video/`` typically
    lives next to or above the package) and CI environments (where the
    test runner can inject ``$NV_PATCH_TEST_SAMPLES``).
    """
    paths: List[Path] = []
    env_dir = os.environ.get("NV_PATCH_TEST_SAMPLES")
    if env_dir:
        paths.append(Path(env_dir))
    here = Path(__file__).resolve()
    # Walk up the tree looking for "sample_video/" siblings of any ancestor.
    for ancestor in (*here.parents, here.parents[-1]):
        candidate = ancestor / "sample_video"
        if candidate not in paths:
            paths.append(candidate)
    return paths


_HEALTHY_SAMPLES = [
    "sample_720p.mp4",
    "sample_540p.mp4",
    "elephants_01_early.mp4",
]
_BROKEN_SAMPLE = "7624652-hd_1920_1080_30fps.mp4"


def _find_sample(name: str):
    for d in _candidate_sample_dirs():
        p = d / name
        if p.is_file():
            return p
    return None


def _default_cfg():
    return ExtractionConfig(
        backend="gpu",
        strategy="uniform_n",
        sample_n=6,
        target_width=1280,
        target_height=720,
        jpeg_quality=85,
    )


def _keyframe_cfg():
    """Config that drives ``strategy='keyframe'`` (sample only IDR positions)."""
    return ExtractionConfig(
        backend="gpu",
        strategy="keyframe",
        target_width=1280,
        target_height=720,
        jpeg_quality=85,
    )


def _jpeg_to_rgb(b: bytes):
    return np.asarray(PIL_Image.open(io.BytesIO(b)).convert("RGB"))


def _psnr(a, b) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mse = float(((a - b) ** 2).mean())
    return float("inf") if mse < 1e-12 else float(10.0 * np.log10(255.0 ** 2 / mse))


@pytest.fixture
def patches_clean():
    """Each test starts with a clean, fully-reverted patches state."""
    import frame_extract.patches as patches
    patches.revert()
    yield patches
    patches.revert()


def _run_vanilla(video_bytes: bytes, cfg) -> List[bytes]:
    """Vanilla baseline — patches reverted, no monkey patches installed."""
    import frame_extract.patches as patches
    patches.revert()  # ensure no patches active
    from frame_extract.common.extractor import FrameExtractor
    ex = FrameExtractor(cfg)
    try:
        return [fr.jpeg_bytes for fr in ex.process_bytes(video_bytes).frames]
    finally:
        ex.close()


def _run_with_flags(video_bytes: bytes, cfg, **flags) -> List[bytes]:
    """``FrameExtractor`` after ``patches.apply(**flags)``."""
    import frame_extract.patches as patches
    patches.apply(**flags)
    from frame_extract.common.extractor import FrameExtractor
    ex = FrameExtractor(cfg)
    try:
        return [fr.jpeg_bytes for fr in ex.process_bytes(video_bytes).frames]
    finally:
        ex.close()


def _assert_byte_identical(
    a: List[bytes], b: List[bytes],
    label_a: str, label_b: str,
):
    assert len(a) == len(b), f"{label_a}={len(a)} vs {label_b}={len(b)}"
    diffs = []
    for i, (ja, jb) in enumerate(zip(a, b)):
        if ja != jb:
            ra, rb = _jpeg_to_rgb(ja), _jpeg_to_rgb(jb)
            diffs.append((i, _psnr(ra, rb)))
    assert not diffs, (
        f"frame parity {label_a} vs {label_b}: "
        f"{len(diffs)} of {len(a)} frames differ "
        f"(per-frame PSNR: {diffs[:3]}...)"
    )


# ---------------------------------------------------------------------------
# 1. patches_off ≡ vanilla
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sample_name", _HEALTHY_SAMPLES)
def test_patches_off_is_byte_identical_to_vanilla(sample_name, patches_clean):
    """``install()`` with no flags → vanilla behavior, byte-identical output."""
    sample = _find_sample(sample_name)
    if sample is None:
        pytest.skip(f"sample not found: {sample_name}")
    cfg = _default_cfg()
    video_bytes = sample.read_bytes()

    j_vanilla = _run_vanilla(video_bytes, cfg)
    j_patched_off = _run_with_flags(video_bytes, cfg)  # all flags off

    _assert_byte_identical(
        j_vanilla, j_patched_off,
        "vanilla", "patches_installed_all_off",
    )
    print(
        f"\n[{sample_name}] vanilla ≡ patches_installed_all_off "
        f"({len(j_vanilla)} frames byte-identical)"
    )


# ---------------------------------------------------------------------------
# 2. Per-flag ablation parity (every subset → same JPEG bytes as vanilla)
# ---------------------------------------------------------------------------

_FLAG_NAMES = (
    "low_latency",
    "cached_encode_params",
    "simpledecoder_reuse",
    "fast_mp4_probe",
)


def _flag_subsets():
    """Yield all 2^N flag combinations as kwargs dicts, plus a label."""
    for combo in product([False, True], repeat=len(_FLAG_NAMES)):
        flags = dict(zip(_FLAG_NAMES, combo))
        label = "+".join(name[0].upper() for name, on in flags.items() if on) or "none"
        yield label, flags


@pytest.mark.parametrize("sample_name", [_HEALTHY_SAMPLES[0]])  # 1 sample × 16 combos
def test_all_flag_combos_byte_identical_to_vanilla(sample_name, patches_clean):
    """All 2^4 = 16 flag combinations must produce byte-identical JPEG output.

    Anchor: vanilla (patches reverted). For each subset, install patches
    with that subset enabled, run, compare to anchor. JPEG encoding in
    this stack is deterministic, so even when SimpleDecoder routes
    differently from the streaming demuxer (and even when the fast MP4
    probe replaces PyAV's metadata reader), the output bytes match.
    """
    sample = _find_sample(sample_name)
    if sample is None:
        pytest.skip(f"sample not found: {sample_name}")
    cfg = _default_cfg()
    video_bytes = sample.read_bytes()

    anchor = _run_vanilla(video_bytes, cfg)
    summary = []
    for label, flags in _flag_subsets():
        import frame_extract.patches as patches
        patches.revert()
        out = _run_with_flags(video_bytes, cfg, **flags)
        _assert_byte_identical(anchor, out, "vanilla", f"patched_{label}")
        summary.append(f"{label}={'OK' if out == anchor else 'DIFF'}")
    print(f"\n[{sample_name}] ablation parity (8 combos): " + ", ".join(summary))


# ---------------------------------------------------------------------------
# 3. Routing stats reflect per-clip dispatch
# ---------------------------------------------------------------------------

def test_routing_stats_track_safe_vs_broken_clips(patches_clean):
    """Process one healthy + one broken clip, expect ``sd=1, fallback=1``."""
    healthy = _find_sample(_HEALTHY_SAMPLES[0])
    broken = _find_sample(_BROKEN_SAMPLE)
    if healthy is None or broken is None:
        pytest.skip("both healthy + broken samples needed")
    cfg = _default_cfg()
    import frame_extract.patches as patches
    patches.apply(simpledecoder_reuse=True)

    from frame_extract.common.extractor import FrameExtractor
    ex = FrameExtractor(cfg)
    try:
        ex.process_bytes(healthy.read_bytes())
        ex.process_bytes(broken.read_bytes())
    finally:
        ex.close()

    inst_routing = ex._patches_state["routing"]
    assert inst_routing["sd"] == 1
    assert inst_routing["fallback"] == 1
    assert inst_routing["total"] == 2

    global_stats = patches.get_routing_stats()
    assert global_stats["sd"] == 1
    assert global_stats["fallback"] == 1
    assert global_stats["total"] == 2

    print(f"\nrouting: instance={inst_routing}, global={global_stats}")


def test_safe_mode_runtime_routes_healthy_clip_to_streaming(patches_clean):
    """``set_flag('safe_mode', True)`` flips routing on the next call."""
    sample = _find_sample(_HEALTHY_SAMPLES[0])
    if sample is None:
        pytest.skip(f"sample not found: {_HEALTHY_SAMPLES[0]}")
    cfg = _default_cfg()
    video_bytes = sample.read_bytes()

    import frame_extract.patches as patches
    patches.apply(simpledecoder_reuse=True)

    from frame_extract.common.extractor import FrameExtractor
    ex = FrameExtractor(cfg)
    try:
        ex.process_bytes(video_bytes)  # SD
        patches.set_flag("safe_mode", True)
        ex.process_bytes(video_bytes)  # streaming via safe_mode
        patches.set_flag("safe_mode", False)
        ex.process_bytes(video_bytes)  # SD again
    finally:
        ex.close()

    routing = ex._patches_state["routing"]
    assert routing["sd"] == 2
    assert routing["fallback"] == 1
    print(f"\nsafe_mode toggle routing: {routing}")


# ---------------------------------------------------------------------------
# 4. keyframe strategy parity (default-off and opt-in)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sample_name", _HEALTHY_SAMPLES)
def test_keyframe_byte_identical_default_off(sample_name, patches_clean):
    """``strategy='keyframe'`` with ``keyframe_acceleration=False`` (default)
    must produce vanilla-equivalent output.

    Both vanilla and patched should route to the streaming decoder for
    keyframe (the SimpleDecoder fast path is gated behind explicit opt-in
    because the resulting frame count depends on upstream GOP and is
    typically too sparse for downstream tasks).
    """
    sample = _find_sample(sample_name)
    if sample is None:
        pytest.skip(f"sample not found: {sample_name}")
    cfg = _keyframe_cfg()
    video_bytes = sample.read_bytes()

    j_vanilla = _run_vanilla(video_bytes, cfg)
    if not j_vanilla:
        pytest.skip(f"keyframe strategy returned no frames for {sample_name}")

    j_patched = _run_with_flags(
        video_bytes, cfg,
        low_latency=True, cached_encode_params=True, simpledecoder_reuse=True,
        fast_mp4_probe=True,
        # keyframe_acceleration intentionally OMITTED → default False
    )
    _assert_byte_identical(
        j_vanilla, j_patched,
        "vanilla-keyframe", "patched_LCS-keyframe (fallback)",
    )
    print(
        f"\n[{sample_name}] keyframe parity (default off): "
        f"vanilla ≡ patched_LCS ({len(j_vanilla)} frames byte-identical)"
    )


@pytest.mark.parametrize("sample_name", _HEALTHY_SAMPLES)
def test_keyframe_byte_identical_acceleration_on(sample_name, patches_clean):
    """``keyframe_acceleration=True`` (opt-in fast path): patched output
    must still be byte-identical to vanilla, just produced via
    SimpleDecoder + ``get_batch_frames_by_index`` instead of the
    streaming demuxer."""
    sample = _find_sample(sample_name)
    if sample is None:
        pytest.skip(f"sample not found: {sample_name}")
    cfg = _keyframe_cfg()
    video_bytes = sample.read_bytes()

    j_vanilla = _run_vanilla(video_bytes, cfg)
    if not j_vanilla:
        pytest.skip(f"keyframe strategy returned no frames for {sample_name}")

    j_patched_fast = _run_with_flags(
        video_bytes, cfg,
        low_latency=True, cached_encode_params=True, simpledecoder_reuse=True,
        fast_mp4_probe=True, keyframe_acceleration=True,
    )
    _assert_byte_identical(
        j_vanilla, j_patched_fast,
        "vanilla-keyframe", "patched_LCS-keyframe (accel ON)",
    )
    print(
        f"\n[{sample_name}] keyframe parity (accel ON): "
        f"vanilla ≡ patched ({len(j_vanilla)} frames byte-identical via SD fast path)"
    )


def test_keyframe_default_routes_to_streaming_fallback(patches_clean):
    """Routing accounting: keyframe + default flags → streaming fallback,
    NOT SimpleDecoder. Anti-regression for the safety-by-default behavior."""
    sample = _find_sample(_HEALTHY_SAMPLES[0])
    if sample is None:
        pytest.skip(f"sample not found: {_HEALTHY_SAMPLES[0]}")
    cfg = _keyframe_cfg()
    video_bytes = sample.read_bytes()

    import frame_extract.patches as patches
    patches.apply(simpledecoder_reuse=True)  # keyframe_acceleration=False (default)

    from frame_extract.common.extractor import FrameExtractor
    ex = FrameExtractor(cfg)
    try:
        ex.process_bytes(video_bytes)
    finally:
        ex.close()

    routing = ex._patches_state["routing"]
    assert routing["sd"] == 0, (
        f"keyframe with keyframe_acceleration=False must NOT use "
        f"SimpleDecoder, got routing={routing}"
    )
    assert routing["fallback"] == 1
    assert routing["keyframe_fallback"] == 1
    assert routing["last"] == "streaming_keyframe"
    print(f"\nkeyframe default routing: {routing}")


def test_keyframe_with_acceleration_routes_to_simpledecoder(patches_clean):
    """``keyframe_acceleration=True`` opt-in: keyframe clips DO use the
    SimpleDecoder fast path (the 9-20× wall-clock speedup)."""
    sample = _find_sample(_HEALTHY_SAMPLES[0])
    if sample is None:
        pytest.skip(f"sample not found: {_HEALTHY_SAMPLES[0]}")
    cfg = _keyframe_cfg()
    video_bytes = sample.read_bytes()

    import frame_extract.patches as patches
    patches.apply(simpledecoder_reuse=True, keyframe_acceleration=True)

    from frame_extract.common.extractor import FrameExtractor
    ex = FrameExtractor(cfg)
    try:
        ex.process_bytes(video_bytes)
    finally:
        ex.close()

    routing = ex._patches_state["routing"]
    assert routing["sd"] == 1
    assert routing["fallback"] == 0
    assert routing["last"] == "simpledecoder"
    print(f"\nkeyframe accel-on routing: {routing}")
