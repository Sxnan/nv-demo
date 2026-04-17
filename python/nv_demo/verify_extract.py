"""Verification job: run ExtractAndCompressUDF and dump frames to local files.

This job uses the same mediastream source as the main pipeline, but stops
after frame extraction and writes the output to disk for manual inspection.

Usage:
    export NV_SOURCE_URL="http://your-hls-server/stream.m3u8"
    python -m nv_demo.verify_extract

Output (in output/frames/):
    {segment_id}/
        frame_000.jpg
        frame_001.jpg
        ...
        metadata.jsonl      # frame_seq, frame_offset_ms per frame
    summary.jsonl           # one line per segment: segment_id, frame_count, total_bytes
"""

import base64
import json
import os
import sys

from pyflink.datastream import StreamExecutionEnvironment
from pyflink.table import DataTypes, StreamTableEnvironment
from pyflink.table.expressions import col
from pyflink.table.udf import udf, ScalarFunction

from nv_demo.job import extract_and_compress_udf


class DumpFramesUDF(ScalarFunction):
    """Write extracted frames to disk and pass through the frames JSON.

    For each segment, creates a directory with JPEG files and metadata.
    """

    def __init__(self, output_dir: str):
        self._output_dir = output_dir

    def open(self, function_context):
        os.makedirs(self._output_dir, exist_ok=True)
        self._summary_path = os.path.join(self._output_dir, "summary.jsonl")

    def eval(self, segment_id, frames_json):
        frames = json.loads(frames_json) if frames_json else []

        # Create segment directory
        seg_dir = os.path.join(self._output_dir, segment_id)
        os.makedirs(seg_dir, exist_ok=True)

        total_bytes = 0
        metadata_lines = []

        for i, frame in enumerate(frames):
            jpeg_bytes = base64.b64decode(frame["frame_bytes"])
            total_bytes += len(jpeg_bytes)

            # Write JPEG
            jpg_path = os.path.join(seg_dir, f"frame_{i:03d}.jpg")
            with open(jpg_path, "wb") as f:
                f.write(jpeg_bytes)

            metadata_lines.append(json.dumps({
                "frame_seq": frame["frame_seq"],
                "frame_offset_ms": frame["frame_offset_ms"],
                "jpeg_size": len(jpeg_bytes),
            }))

        # Write metadata
        meta_path = os.path.join(seg_dir, "metadata.jsonl")
        with open(meta_path, "w") as f:
            f.write("\n".join(metadata_lines) + "\n" if metadata_lines else "")

        # Append to summary
        with open(self._summary_path, "a") as f:
            f.write(json.dumps({
                "segment_id": segment_id,
                "frame_count": len(frames),
                "total_bytes": total_bytes,
            }) + "\n")

        print(f"[verify] segment={segment_id}  frames={len(frames)}  bytes={total_bytes:,}")

        return frames_json


def main() -> None:
    env = StreamExecutionEnvironment.get_execution_environment()
    t_env = StreamTableEnvironment.create(env)

    t_env.get_config().set("python.client.executable", sys.executable)
    t_env.get_config().set("python.executable", sys.executable)

    # ── Connector JAR ─────────────────────────────────────────────────────────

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

    # ── Extract + Compress ────────────────────────────────────────────────────

    with_frames = (
        source_segments
        .add_columns(
            extract_and_compress_udf(
                col("segment_id"), col("video_bytes")
            ).alias("frames")
        )
        .select(col("segment_id"), col("frames"))
    )

    # ── Dump to disk ──────────────────────────────────────────────────────────

    output_dir = os.getenv("NV_VERIFY_OUTPUT_DIR", "output/frames")
    dump_frames_udf = udf(DumpFramesUDF(output_dir), result_type=DataTypes.STRING())

    result = with_frames.add_columns(
        dump_frames_udf(col("segment_id"), col("frames")).alias("_dumped")
    )

    # ── Print sink (discard results, side-effect is the file output) ──────────

    t_env.execute_sql("""
        CREATE TABLE print_sink (
            segment_id STRING,
            frames     STRING,
            _dumped    STRING
        ) WITH ('connector' = 'print')
    """)

    env.set_parallelism(1)
    result.execute_insert("print_sink").wait()


if __name__ == "__main__":
    main()
