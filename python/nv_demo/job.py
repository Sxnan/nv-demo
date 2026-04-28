"""NV Demo Flink Job — real-time video commentary pipeline.

Pipeline:
    HLS Source → Extract+Compress → Commentary → TTS → Mux → RTMP Sink

UDF implementation status:
    - ExtractAndCompressUDF: implemented (NV team — GPU frame extraction)
    - GenerateCommentaryUDF: stub
    - SynthesizeAudioUDF:    stub
    - MuxVideoAudioUDF:      stub

ExtractAndCompressUDF wires :class:`frame_extract.common.extractor.FrameExtractor`
(production GPU pipeline) into a Flink Table API ``ScalarFunction``.
Optional runtime optimizations (NVDEC LOW-latency, cached EncodeParams,
cross-clip SimpleDecoder reuse, fast MP4 atom parser) are governed by the
:mod:`frame_extract.patches` flags — by default driven from environment
variables. See ``frame_extract/README.md`` for the full inventory and the
trade-off analysis (notably ``keyframe_acceleration`` which is opt-in
because it makes frame coverage GOP-dependent).

Environment variables for ExtractAndCompressUDF (all optional; sensible
defaults shown in parentheses):

* ``NV_SAMPLE_STRATEGY``   — ``uniform_fps`` / ``uniform_n`` /
                             ``interval`` / ``keyframe`` (``uniform_fps``)
* ``NV_SAMPLE_FPS``        — target fps for ``uniform_fps`` (``2.0``)
* ``NV_SAMPLE_N``          — frame count for ``uniform_n`` (``10``)
* ``NV_SAMPLE_INTERVAL_SEC`` — interval seconds for ``interval`` (``1.0``)
* ``NV_TARGET_W`` / ``NV_TARGET_H`` — JPEG max dim (``1280`` / ``720``)
* ``NV_JPEG_Q``            — JPEG quality 1–100 (``85``)
* ``NV_GPU_ID``            — CUDA device id (``0``)
* ``NV_PATCH_LOW_LATENCY``        — opt A switch (default off)
* ``NV_PATCH_CACHED_PARAMS``      — opt B switch (default off)
* ``NV_PATCH_SD_REUSE``           — opt C switch (default off)
* ``NV_PATCH_SAFE_MODE``          — opt C runtime circuit-breaker
* ``NV_PATCH_KEYFRAME_ACCEL``     — opt-in keyframe fast path
* ``NV_PATCH_FAST_MP4``           — opt D pure-Python MP4 atom parser
"""

import json
import logging
import os
import sys

from pyflink.datastream import StreamExecutionEnvironment
from pyflink.table import DataTypes, StreamTableEnvironment
from pyflink.table.expressions import col
from pyflink.table.udf import udf, ScalarFunction


# ── UDF declarations ──────────────────────────────────────────────────────────


class ExtractAndCompressUDF(ScalarFunction):
    """Extract frames from video bytes and compress to JPEG.

    GPU-accelerated implementation backed by
    :mod:`frame_extract.common.extractor.FrameExtractor`. Decoding goes
    through PyNvVideoCodec (NVDEC), resize through CV-CUDA, JPEG encode
    through nvImageCodec (nvJPEG). Optional runtime optimizations live
    in :mod:`frame_extract.patches` and are switched on via env vars
    (see module docstring + ``frame_extract/README.md``).

    Args:
        segment_id (str): Unique segment identifier.
        video_bytes (bytes): MP4 video binary from HLS source.

    Returns:
        str: JSON array string. Each element:
            {
                "frame_seq": int,        # frame index in video
                "frame_offset_ms": int,  # timestamp offset in milliseconds
                "frame_bytes": str       # base64-encoded JPEG bytes
            }
    """

    def open(self, function_context):
        # GPU library imports are deferred to the worker process so the
        # JobManager (which doesn't need GPU libs) can still submit the
        # job. Importing the patches package here also auto-installs the
        # monkey patches; their flags default to the env-var values
        # documented at the top of this module.
        import frame_extract.patches as patches  # noqa: F401  (auto-install)
        from frame_extract.common import create_extractor
        from frame_extract.common.config import ExtractionConfig

        cfg = ExtractionConfig(
            strategy=os.getenv("NV_SAMPLE_STRATEGY", "uniform_fps"),
            sample_fps=float(os.getenv("NV_SAMPLE_FPS", "2.0")),
            sample_n=int(os.getenv("NV_SAMPLE_N", "10")),
            sample_interval_sec=float(os.getenv("NV_SAMPLE_INTERVAL_SEC", "1.0")),
            target_width=int(os.getenv("NV_TARGET_W", "1280")),
            target_height=int(os.getenv("NV_TARGET_H", "720")),
            jpeg_quality=int(os.getenv("NV_JPEG_Q", "85")),
            gpu_id=int(os.getenv("NV_GPU_ID", "0")),
        )
        self._logger = logging.getLogger("ExtractAndCompressUDF")
        self._extractor = create_extractor(cfg)
        flags_on = {k: v for k, v in patches.get_flags().items() if v}
        self._logger.info(
            "FrameExtractor initialised: strategy=%s gpu=%s target=%sx%s "
            "patches=%s",
            cfg.strategy, cfg.gpu_id,
            cfg.target_width, cfg.target_height,
            flags_on,
        )

    def eval(self, segment_id, video_bytes):
        if not video_bytes:
            return "[]"
        try:
            result = self._extractor.process_bytes(bytes(video_bytes))
        except Exception as exc:  # pragma: no cover — defensive logging
            self._logger.exception(
                "Frame extraction failed for segment_id=%s (bytes=%d): %s",
                segment_id, len(video_bytes), exc,
            )
            return "[]"

        frames_out = [
            {
                "frame_seq": fr.index,
                "frame_offset_ms": int(fr.timestamp_ms),
                "frame_bytes": fr.base64_str,
            }
            for fr in result.frames
        ]
        self._logger.info(
            "segment_id=%s frames=%d payload=%d bytes",
            segment_id, len(frames_out), result.total_payload_bytes,
        )
        return json.dumps(frames_out)

    def close(self):
        extractor = getattr(self, "_extractor", None)
        if extractor is not None:
            extractor.close()
            self._extractor = None


extract_and_compress_udf = udf(
    ExtractAndCompressUDF(),
    result_type=DataTypes.STRING(),
)


class GenerateCommentaryUDF(ScalarFunction):
    """Generate commentary script from extracted frames. (stub)"""

    def eval(self, segment_id, segment_start_ts, segment_end_ts, frames):
        return f"Commentary for segment {segment_id}"


generate_commentary_udf = udf(
    GenerateCommentaryUDF(),
    result_type=DataTypes.STRING(),
)


class SynthesizeAudioUDF(ScalarFunction):
    """Convert commentary text to speech audio. (stub)"""

    def eval(self, segment_id, commentary_script):
        return b""


synthesize_audio_udf = udf(
    SynthesizeAudioUDF(),
    result_type=DataTypes.BYTES(),
)


class MuxVideoAudioUDF(ScalarFunction):
    """Mux original video with generated audio track. (stub)"""

    def eval(self, segment_id, video_bytes, generated_audio_bytes):
        return video_bytes if video_bytes else b""


mux_video_audio_udf = udf(
    MuxVideoAudioUDF(),
    result_type=DataTypes.BYTES(),
)


# ── main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    env = StreamExecutionEnvironment.get_execution_environment()
    t_env = StreamTableEnvironment.create(env)

    # Ensure Flink workers use the same Python interpreter (venv-aware).
    t_env.get_config().set("python.client.executable", sys.executable)
    t_env.get_config().set("python.executable", sys.executable)

    # ── Add connector JAR to classpath ────────────────────────────────────────

    _project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    connector_jar = os.getenv(
        "MEDIASTREAM_CONNECTOR_JAR",
        os.path.join(_project_root, "lib", "flink-connector-mediastream-0.0.1.jar"),
    )
    if not os.path.isfile(connector_jar):
        raise FileNotFoundError(
            f"Connector JAR not found: {connector_jar}\n"
            "Set MEDIASTREAM_CONNECTOR_JAR env var or place the JAR in lib/"
        )
    env.add_jars(f"file://{connector_jar}")

    # ── Source ────────────────────────────────────────────────────────────────

    source_url = os.environ.get("NV_SOURCE_URL")
    if not source_url:
        raise EnvironmentError(
            "NV_SOURCE_URL must be set to the HLS stream URL "
            "(e.g. http://host/stream.m3u8)"
        )
    clip_duration = os.getenv("NV_CLIP_DURATION", "10 s")

    t_env.execute_sql(f"""
        CREATE TABLE source_segments (
            segment_id           STRING,
            segment_start_ts     TIMESTAMP_LTZ(3),
            segment_end_ts       TIMESTAMP_LTZ(3),
            video_bytes          BYTES,
            original_audio_bytes BYTES
        ) WITH (
            'connector'     = 'mediastream',
            'source.url'    = '{source_url}',
            'clip.duration' = '{clip_duration}'
        )
    """)

    source_segments = t_env.from_path("source_segments")

    # ── Sink ──────────────────────────────────────────────────────────────────

    sink_url = os.environ.get("NV_SINK_URL")
    if not sink_url:
        raise EnvironmentError(
            "NV_SINK_URL must be set to the RTMP server URL "
            "(e.g. rtmp://host/live/stream)"
        )

    t_env.execute_sql(f"""
        CREATE TABLE encoded_output (
            segment_id          STRING,
            segment_start_ts    TIMESTAMP_LTZ(3),
            segment_end_ts      TIMESTAMP_LTZ(3),
            encoded_video_bytes BYTES
        ) WITH (
            'connector' = 'mediastream',
            'sink.url'  = '{sink_url}'
        )
    """)

    # ── Extract + Compress frames ─────────────────────────────────────────────

    with_frames = (
        source_segments
        .add_columns(
            extract_and_compress_udf(
                col("segment_id"), col("video_bytes")
            ).alias("frames")
        )
        .select(
            col("segment_id"),
            col("segment_start_ts").cast(DataTypes.STRING()).alias("segment_start_ts"),
            col("segment_end_ts").cast(DataTypes.STRING()).alias("segment_end_ts"),
            col("frames"),
        )
    )

    # ── Generate commentary ───────────────────────────────────────────────────

    with_commentary = (
        with_frames
        .add_columns(
            generate_commentary_udf(
                col("segment_id"),
                col("segment_start_ts"),
                col("segment_end_ts"),
                col("frames"),
            ).alias("commentary_script")
        )
        .select(
            col("segment_id"),
            col("segment_start_ts"),
            col("segment_end_ts"),
            col("commentary_script"),
        )
    )

    # ── Synthesize audio ──────────────────────────────────────────────────────

    with_audio = (
        with_commentary
        .add_columns(
            synthesize_audio_udf(
                col("segment_id"),
                col("commentary_script"),
            ).alias("generated_audio_bytes")
        )
        .select(col("segment_id"), col("generated_audio_bytes"))
    )

    # ── Join source + narration audio ─────────────────────────────────────────

    mux_inputs = (
        source_segments
        .join(
            with_audio.rename_columns(
                col("segment_id").alias("_segment_id")
            ),
            col("segment_id") == col("_segment_id"),
        )
        .select(
            col("segment_id"),
            col("segment_start_ts"),
            col("segment_end_ts"),
            col("video_bytes"),
            col("generated_audio_bytes"),
        )
    )

    # ── Mux video + audio ────────────────────────────────────────────────────

    encoded_segments = (
        mux_inputs
        .add_columns(
            mux_video_audio_udf(
                col("segment_id"),
                col("video_bytes"),
                col("generated_audio_bytes"),
            ).alias("encoded_video_bytes")
        )
        .select(
            col("segment_id"),
            col("segment_start_ts"),
            col("segment_end_ts"),
            col("encoded_video_bytes"),
        )
    )

    # ── Write to RTMP sink ────────────────────────────────────────────────────

    env.set_parallelism(1)
    encoded_segments.execute_insert("encoded_output").wait()
