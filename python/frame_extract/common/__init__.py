"""Production GPU frame extraction pipeline.

Public entry point: :func:`create_extractor`.

The package ships a single GPU pipeline (PyNvVideoCodec + CV-CUDA +
nvImageCodec). Optional runtime optimizations live in
:mod:`frame_extract.patches`; importing that subpackage installs the
monkey patches lazily — every patch is a transparent passthrough until
its corresponding flag is enabled, so the import itself has no
measurable cost. See ``frame_extract/README.md`` for the full inventory
and trade-off analysis.

Typical usage in a Flink worker (see ``nv_demo/job.py``)::

    import frame_extract.patches as patches  # auto-installs monkey patches
    from frame_extract.common import create_extractor
    from frame_extract.common.config import ExtractionConfig

    cfg = ExtractionConfig(strategy="uniform_fps", sample_fps=2.0)
    patches.apply(low_latency=True, cached_encode_params=True,
                  simpledecoder_reuse=True)
    extractor = create_extractor(cfg)
"""

from frame_extract.common.config import ExtractionConfig


def create_extractor(config: ExtractionConfig):
    """Build the GPU :class:`FrameExtractor` for the given configuration.

    The extractor is a pooled instance — reuse it across many
    ``process_bytes(...)`` calls (one per HLS clip) so the underlying
    :class:`nvImageCodec.Encoder` is amortized. Not thread-safe; allocate
    one instance per Flink task slot.
    """
    config.validate()
    from frame_extract.common.extractor import FrameExtractor
    return FrameExtractor(config)


__all__ = ["create_extractor", "ExtractionConfig"]
