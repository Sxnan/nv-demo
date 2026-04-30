"""GPU import guard tests.

Verify that frame_extract.common.extractor / compressor can be imported in
Python environments without the NVIDIA driver (e.g. PyFlink JobManager pod,
CI, local dev machine). GPU libraries are lazy-initialized only when the
GPU code path is actually executed on TaskManager workers.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
import textwrap


def _run_in_subprocess(script: str) -> subprocess.CompletedProcess:
    """Run a script in a fresh Python subprocess so sys.modules is clean."""
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
    )


class TestModuleImportWithoutGPU:
    """Top-level import must not touch PyNvVideoCodec / cvcuda / nvimgcodec / torch."""

    def test_extractor_module_imports_without_gpu_libs(self):
        script = textwrap.dedent(
            """
            import sys
            # Block GPU libs from being importable even if installed
            for name in ("PyNvVideoCodec", "cvcuda", "nvidia.nvimgcodec", "torch"):
                sys.modules[name] = None
            import frame_extract.common.extractor as m
            assert m.nvc is None, f"nvc should be None after import, got {m.nvc}"
            assert m.torch is None, f"torch should be None after import, got {m.torch}"
            # Public API still resolvable
            from frame_extract.common.extractor import (
                FrameExtractor, decode_frames, extract_frames,
                decode_frames_from_bytes, extract_frames_from_bytes,
            )
            print("OK")
            """
        )
        result = _run_in_subprocess(script)
        assert result.returncode == 0, f"stderr: {result.stderr}"
        assert "OK" in result.stdout

    def test_compressor_module_imports_without_gpu_libs(self):
        script = textwrap.dedent(
            """
            import sys
            for name in ("PyNvVideoCodec", "cvcuda", "nvidia.nvimgcodec", "torch"):
                sys.modules[name] = None
            import frame_extract.common.compressor as m
            assert m.torch is None
            assert m.cvcuda is None
            assert m.nvimgcodec is None
            from frame_extract.common.compressor import (
                FrameCompressor, compress_frame, compute_resize_dims, FrameResult,
            )
            print("OK")
            """
        )
        result = _run_in_subprocess(script)
        assert result.returncode == 0, f"stderr: {result.stderr}"
        assert "OK" in result.stdout


class TestCpuBackendWithoutGPU:
    """CPU backend must be constructible and usable without GPU libs present."""

    def test_frame_compressor_cpu_backend_constructs_without_gpu(self):
        script = textwrap.dedent(
            """
            import sys
            for name in ("PyNvVideoCodec", "cvcuda", "nvidia.nvimgcodec", "torch"):
                sys.modules[name] = None
            from frame_extract.common.compressor import FrameCompressor
            from frame_extract.common.config import ExtractionConfig
            comp = FrameCompressor(ExtractionConfig(backend="cpu"))
            assert comp.encoder is None, "CPU backend must not create GPU encoder"
            comp.close()
            print("OK")
            """
        )
        result = _run_in_subprocess(script)
        assert result.returncode == 0, f"stderr: {result.stderr}"
        assert "OK" in result.stdout

    def test_frame_extractor_cpu_backend_constructs_without_gpu(self):
        script = textwrap.dedent(
            """
            import sys
            for name in ("PyNvVideoCodec", "cvcuda", "nvidia.nvimgcodec", "torch"):
                sys.modules[name] = None
            from frame_extract.common.extractor import FrameExtractor
            from frame_extract.common.config import ExtractionConfig
            ext = FrameExtractor(ExtractionConfig(backend="cpu"))
            ext.close()
            print("OK")
            """
        )
        result = _run_in_subprocess(script)
        assert result.returncode == 0, f"stderr: {result.stderr}"
        assert "OK" in result.stdout


class TestLazyInitBehavior:
    """Verify _ensure_gpu_libs helpers only bind on first call and respect existing values."""

    def test_ensure_helpers_are_idempotent(self):
        from frame_extract.common import compressor

        # Pre-populate with sentinels so ensure* is a no-op (simulating already-bound state).
        sentinel_torch = object()
        sentinel_cvcuda = object()
        sentinel_nvimgcodec = object()
        original = (compressor.torch, compressor.cvcuda, compressor.nvimgcodec)
        try:
            compressor.torch = sentinel_torch
            compressor.cvcuda = sentinel_cvcuda
            compressor.nvimgcodec = sentinel_nvimgcodec
            compressor._ensure_torch()
            compressor._ensure_cvcuda()
            compressor._ensure_nvimgcodec()
            compressor._ensure_gpu_libs()
            assert compressor.torch is sentinel_torch
            assert compressor.cvcuda is sentinel_cvcuda
            assert compressor.nvimgcodec is sentinel_nvimgcodec
        finally:
            compressor.torch, compressor.cvcuda, compressor.nvimgcodec = original

    def test_extractor_ensure_is_idempotent(self):
        from frame_extract.common import extractor

        sentinel_nvc = object()
        sentinel_torch = object()
        original = (extractor.nvc, extractor.torch)
        try:
            extractor.nvc = sentinel_nvc
            extractor.torch = sentinel_torch
            extractor._ensure_gpu_libs()
            assert extractor.nvc is sentinel_nvc
            assert extractor.torch is sentinel_torch
        finally:
            extractor.nvc, extractor.torch = original
