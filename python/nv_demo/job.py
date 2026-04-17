"""NV Demo Flink Job — real-time video commentary pipeline.

Pipeline:
    HLS Source → Extract+Compress → Commentary → TTS → Mux → RTMP Sink

UDF implementation status:
    - ExtractAndCompressUDF: TODO (NV team)
    - GenerateCommentaryUDF: stub
    - SynthesizeAudioUDF:    stub
    - MuxVideoAudioUDF:      stub
"""

import base64
import json
import os
import sys

from pyflink.datastream import StreamExecutionEnvironment
from pyflink.table import DataTypes, StreamTableEnvironment
from pyflink.table.expressions import col
from pyflink.table.udf import udf, ScalarFunction


# ── UDF declarations ──────────────────────────────────────────────────────────


class ExtractAndCompressUDF(ScalarFunction):
    """Extract frames from video bytes and compress to JPEG.

    This UDF performs GPU-accelerated video decoding and frame compression.
    See the adaptation guide and POC reference code for implementation details.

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
        # TODO: Initialize GPU resources (decoder, encoder, etc.)
        pass

    def eval(self, segment_id, video_bytes):
        # TODO: Implement GPU frame extraction + compression
        if not video_bytes:
            return "[]"
        return "[]"

    def close(self):
        # TODO: Release GPU resources
        pass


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
