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

    def test_frame_extractor_cpu_decode_bytes_without_gpu(self, sample_video_path):
        """End-to-end CPU decode_bytes / process_bytes never touches GPU libs.

        Regression for the bug where FrameExtractor.process_bytes /
        decode_bytes called _decode_pipeline_streaming directly, bypassing
        the backend dispatch and breaking CPU-only deployments.
        """
        script = textwrap.dedent(
            f"""
            import sys
            for name in ("PyNvVideoCodec", "cvcuda", "nvidia.nvimgcodec", "torch"):
                sys.modules[name] = None

            from frame_extract.common.extractor import FrameExtractor
            from frame_extract.common.config import ExtractionConfig
            with open(r"{sample_video_path}", "rb") as f:
                video_bytes = f.read()
            ext = FrameExtractor(ExtractionConfig(backend="cpu", strategy="uniform_n", sample_n=2))
            try:
                decoded = ext.decode_bytes(video_bytes)
                assert decoded.frames, "decode_bytes returned no frames"
                processed = ext.process_bytes(video_bytes)
                assert processed.frames_sampled > 0
            finally:
                ext.close()
            print("OK")
            """
        )
        result = _run_in_subprocess(script)
        assert result.returncode == 0, f"stderr: {result.stderr}"
        assert "OK" in result.stdout
