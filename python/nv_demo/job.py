import base64
import ctypes
import json
import os
import sys
import time

import pyflink.dataframe as pf
from pyflink.datastream import StreamExecutionEnvironment
from pyflink.table import DataTypes, StreamTableEnvironment
from pyflink.table.udf import ScalarFunction

from flink_agents.api.execution_environment import AgentsExecutionEnvironment
from flink_agents.api.resource import ResourceType

from frame_extract.common.config import ExtractionConfig
from frame_extract.common.extractor import FrameExtractor

from nv_demo.commentary import generate_commentary
from nv_demo.commentary.config import LLM_CONNECTION, CommentaryConfig
from nv_demo.tts_udf import TTSConfig, create_synthesize_audio_udf
from nv_demo.mux_udf import MuxConfig, create_mux_video_audio_udf
from nv_demo.log_commentary_udf import create_log_commentary_udf
from nv_demo.timing import log_timing


# ── UDF declarations ──────────────────────────────────────────────────────────


class _ExtractAndCollectUDF(ScalarFunction):
    """Extract frames from video bytes, compress to JPEG, return as array.

    Replaces the separate extract_frames_udtf → compress_frame_udf →
    make_frame_record → group_by + COLLECT pipeline with a single scalar UDF.
    This keeps the stream append-only (1 row in → 1 row out), avoiding the
    changelog stream that group_by produces in streaming mode.
    """

    def __init__(self, config: ExtractionConfig, timing_log_path: str):
        self._config = config
        self._timing_log_path = timing_log_path
        self._extractor = None

    def open(self, function_context):
        # Auto-install runtime patches (NVDEC LOW-latency, cached EncodeParams,
        # SimpleDecoder reuse, fast MP4 atom parser). Flags default to OFF; opt
        # in via NV_PATCH_* env vars. Imported in worker process so JobManager
        # (which doesn't load GPU libs) can still submit the job.
        import frame_extract.patches  # noqa: F401  (auto-install)

        from frame_extract.common.extractor import _decode_pipeline_streaming, _chain_pipeline
        self._decode = _decode_pipeline_streaming
        self._chain = _chain_pipeline
        self._extractor = FrameExtractor(self._config)
        # Save CUDA context handle so we can re-bind it on thread switches.
        # Beam Python worker may process different bundles on different threads,
        # but CUDA contexts are thread-local. Without re-binding, decode on a
        # new thread sees ctx=NULL and segfaults.
        self._cuda = None
        self._cuda_ctx = None
        try:
            self._cuda = ctypes.CDLL("libcuda.so")
            ctx = ctypes.c_void_p()
            self._cuda.cuCtxGetCurrent(ctypes.byref(ctx))
            if ctx.value:
                self._cuda_ctx = ctx
        except Exception:
            pass

    def eval(self, segment_id, video_bytes):
        if not video_bytes:
            return "[]"

        # Re-bind CUDA context to current thread (may have changed between bundles)
        if self._cuda and self._cuda_ctx:
            self._cuda.cuCtxSetCurrent(self._cuda_ctx)

        # Stage 1: decode (GPU video decode + frame extraction)
        t0 = time.perf_counter()
        decode_result = self._decode(video_bytes, self._config)
        log_timing(segment_id, "decode", time.perf_counter() - t0, self._timing_log_path)

        # Stage 2: compress (JPEG encoding)
        t0 = time.perf_counter()
        result = self._chain(decode_result, self._config, encoder=self._extractor._compressor.encoder)
        log_timing(segment_id, "compress", time.perf_counter() - t0, self._timing_log_path)

        frames_json = json.dumps([
            {"frame_seq": frame.index,
             "frame_offset_ms": int(frame.timestamp_ms),
             "frame_bytes": base64.b64encode(frame.jpeg_bytes).decode()}
            for frame in result.frames
        ])

        return frames_json

    def close(self):
        if self._extractor:
            self._extractor.close()


def _make_extract_and_collect_udf(config: ExtractionConfig, timing_log_path: str):
    return pf.udf(_ExtractAndCollectUDF(config, timing_log_path), return_dtype=pf.DataType.string())


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    env = StreamExecutionEnvironment.get_execution_environment()
    # Set parallelism=1 globally BEFORE any operator is created.
    # This ensures all operators (including flink-agents action-execute-operator)
    # use parallelism=1. With parallelism>1 and constant key_selector, idle
    # instances prevent the job from finishing on bounded sources.
    env.set_parallelism(1)
    t_env = StreamTableEnvironment.create(env)
    pf.set_table_environment(t_env)

    # Ensure Flink workers use the same Python interpreter (venv-aware).
    pf.config.set("python.client.executable", sys.executable)
    pf.config.set("python.executable", sys.executable)

    # Process one element at a time in Beam Python worker bundles.
    # With the default large bundle size, the worker buffers many elements,
    # which can cause deadlock with the agent's endInput/mailbox handling
    # when processing bounded sources.
    pf.config.set("python.fn-execution.bundle.size", "1")
    pf.config.set("python.fn-execution.bundle.time", "1000")

    # uv's standalone Python embeds '/install' as sys.prefix in libpython,
    # which breaks pemja (JVM-embedded Python) because it can't find the
    # standard library.  Setting PYTHONHOME to the real install directory
    # fixes the prefix resolution.
    _python_home = os.path.dirname(os.path.dirname(os.path.realpath(sys.executable)))
    if not os.environ.get("PYTHONHOME"):
        os.environ["PYTHONHOME"] = _python_home

    # ── Add connector JAR to classpath ────────────────────────────────────────

    _project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    connector_jar = os.getenv(
        "NV_CONNECTOR_JAR",
        os.path.join(_project_root, "java", "target", "ververica-connector-mediastream-0.0.1.jar"),
    )
    if not os.path.isfile(connector_jar):
        raise FileNotFoundError(f"Connector JAR not found: {connector_jar}")
    env.add_jars(f"file://{connector_jar}")

    # Build commentary config and register LLM connection
    commentary_config = CommentaryConfig.from_env()
    agents_env = AgentsExecutionEnvironment.get_execution_environment(env, t_env=t_env)
    agents_env.add_resource(
        LLM_CONNECTION,
        ResourceType.CHAT_MODEL_CONNECTION,
        commentary_config.connection_descriptor(),
    )

    # ── Frame extraction + collection UDF ──────────────────────────────────────

    extraction_config = ExtractionConfig(
        gpu_id=int(os.getenv("NV_FRAME_GPU_ID", "-1")),
        strategy="uniform_fps",
        sample_fps=float(os.getenv("NV_FRAME_SAMPLE_FPS", "2.0")),
    )
    timing_log_path = os.getenv("NV_TIMING_LOG_PATH", "output/timing_log.jsonl")

    extract_and_collect_udf = _make_extract_and_collect_udf(extraction_config, timing_log_path)

    # ── TTS UDF ───────────────────────────────────────────────────────────────

    tts_config = TTSConfig(
        model=os.getenv("NV_TTS_MODEL", "qwen3-tts-flash"),
        voice=os.getenv("NV_TTS_VOICE", "Peter"),
        api_key=os.getenv("BAILIAN_APIKEY"),
        timing_log_path=timing_log_path,
    )
    synthesize_audio_udf = create_synthesize_audio_udf(tts_config)

    # ── Mux UDF ───────────────────────────────────────────────────────────────

    mux_config = MuxConfig(timing_log_path=timing_log_path)
    mux_video_audio_udf = create_mux_video_audio_udf(mux_config)

    # ── Commentary logging UDF ────────────────────────────────────────────────
    commentary_log_path = os.getenv("NV_COMMENTARY_LOG_PATH", "output/commentary_log.jsonl")
    log_commentary_udf = create_log_commentary_udf(commentary_log_path)

    # ── Source ────────────────────────────────────────────────────────────────

    source_url = os.environ.get("NV_SOURCE_URL")
    if not source_url:
        raise EnvironmentError(
            "NV_SOURCE_URL must be set to the HLS stream URL (e.g. http://host/stream.m3u8)"
        )
    if "'" in source_url:
        raise ValueError(f"NV_SOURCE_URL must not contain single quotes: {source_url!r}")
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

    source_segments = pf.from_table(t_env.from_path("source_segments"))

    # ── Sink ──────────────────────────────────────────────────────────────────

    sink_url = os.environ.get("NV_SINK_URL")
    if not sink_url:
        raise EnvironmentError(
            "NV_SINK_URL must be set to the RTMP server URL (e.g. rtmp://host/live/stream)"
        )
    if "'" in sink_url:
        raise ValueError(f"NV_SINK_URL must not contain single quotes: {sink_url!r}")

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

    # ── Extract, compress, and collect frames (single UDF, append-only) ───────

    agent_inputs = (
        source_segments
        .with_column("frames", extract_and_collect_udf(pf.col("segment_id"), pf.col("video_bytes")))
        .select(
            "segment_id",
            segment_start_ts=pf.col("segment_start_ts").cast(DataTypes.STRING()),
            segment_end_ts=pf.col("segment_end_ts").cast(DataTypes.STRING()),
            frames=pf.col("frames"),
        )
    )

    # ── Generate commentary ───────────────────────────────────────────────────

    commentary_df = generate_commentary(agents_env, agent_inputs, commentary_config)

    # ── Synthesize audio (with JSONL logging) ────────────────────────────────
    # log_commentary_udf is a pass-through that writes to JSONL as a
    # side-effect.  We nest it inside the TTS call so the optimizer cannot
    # prune it (the TTS UDF consumes its return value directly).

    narration_audio = (
        commentary_df
        .with_column(
            "generated_audio_bytes",
            synthesize_audio_udf(
                pf.col("segment_id"),
                log_commentary_udf(pf.col("segment_id"), pf.col("segment_start_ts"), pf.col("commentary_script"))
            )
        )
        .select("segment_id", "generated_audio_bytes")
    )

    # ── Join source + narration audio ─────────────────────────────────────────

    mux_inputs = (
        source_segments
        .join(
            narration_audio.rename({"segment_id": "_segment_id"}),
            left_on="segment_id",
            right_on="_segment_id",
        )
        .select(
            "segment_id",
            "segment_start_ts",
            "segment_end_ts",
            "video_bytes",
            "generated_audio_bytes",
        )
    )

    # ── Mux video + audio ─────────────────────────────────────────────────────

    encoded_segments = (
        mux_inputs
        .with_column(
            "encoded_video_bytes",
            mux_video_audio_udf(
                pf.col("segment_id"),
                pf.col("video_bytes"),
                pf.col("generated_audio_bytes"),
            )
        )
        .select(
            "segment_id",
            "segment_start_ts",
            "segment_end_ts",
            "encoded_video_bytes",
        )
    )

    # ── Write to RTMP sink ────────────────────────────────────────────────────

    encoded_segments.to_table().execute_insert("encoded_output").wait()
