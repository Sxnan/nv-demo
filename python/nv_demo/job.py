import base64
import ctypes
import glob as _glob
import json
import os
import sys
import time
from typing import Optional

import pyflink.dataframe as pf
from pyflink.common import Row
from pyflink.common.typeinfo import Types
from pyflink.datastream import (
    MapFunction,
    SlotSharingGroup,
    StreamExecutionEnvironment,
)
from pyflink.table import DataTypes, Schema, StreamTableEnvironment
from pyflink.table.expressions import col
from pyflink.table.udf import ScalarFunction

from flink_agents.api.execution_environment import AgentsExecutionEnvironment
from flink_agents.api.resource import ResourceType

from frame_extract.common.config import ExtractionConfig
from frame_extract.common.extractor import FrameExtractor

from nv_demo.commentary import generate_commentary
from nv_demo.commentary.config import LLM_CONNECTION, CommentaryConfig
from nv_demo.tts_udf import (
    TTSConfig,
    create_synthesize_audio_udf,
    create_synthesize_cues_udf,
)
from nv_demo.mux_udf import (
    MuxConfig,
    create_mux_video_audio_udf,
    create_mux_video_audio_with_cues_udf,
)
from nv_demo.log_commentary_udf import create_log_commentary_udf
from nv_demo.timing import log_timing


# ── UDF declarations ──────────────────────────────────────────────────────────


def _parse_optional_float(value: Optional[str]) -> Optional[float]:
    """Parse optional float string, return None if empty or not set."""
    if not value:
        return None
    return float(value)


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
        self._backend = config.backend  # "gpu" or "cpu"; honors NV_FRAME_BACKEND override below

    def open(self, function_context):
        # Final backend resolution. ExtractionConfig.backend is already a
        # serialized field; NV_FRAME_BACKEND env on the TM still wins so an
        # operator deployed to a CPU-only TM can opt out of GPU paths even
        # if the JobManager built the config with backend='gpu'.
        env_backend = os.getenv("NV_FRAME_BACKEND", "").strip().lower()
        if env_backend in ("gpu", "cpu"):
            self._backend = env_backend
            self._config.backend = env_backend

        if self._backend == "gpu":
            # Auto-install runtime patches (NVDEC LOW-latency, cached EncodeParams,
            # SimpleDecoder reuse, fast MP4 atom parser). GPU-only — patches
            # touch nvc / nvimgcodec at import time, would crash on CPU TMs.
            import frame_extract.patches  # noqa: F401  (auto-install)

            from frame_extract.common.extractor import _decode_pipeline_streaming, _chain_pipeline
            self._decode = _decode_pipeline_streaming
            self._chain = _chain_pipeline
            self._extractor = FrameExtractor(self._config)
            # Save CUDA context handle so we can re-bind it on thread switches.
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
        else:  # cpu
            from frame_extract.common.extractor import _decode_pipeline_cpu, _chain_pipeline
            self._decode = _decode_pipeline_cpu
            self._chain = _chain_pipeline
            self._extractor = FrameExtractor(self._config)
            self._cuda = None
            self._cuda_ctx = None

    def eval(self, segment_id, video_bytes):
        if not video_bytes:
            return "[]"

        # Re-bind CUDA context to current thread (gpu only; may have changed between bundles)
        if self._cuda and self._cuda_ctx:
            self._cuda.cuCtxSetCurrent(self._cuda_ctx)

        # Stage 1: decode (GPU video decode + frame extraction; or CPU PyAV)
        t0 = time.perf_counter()
        decode_result = self._decode(video_bytes, self._config)
        log_timing(segment_id, "decode", time.perf_counter() - t0, self._timing_log_path)

        # Stage 2: compress (JPEG encoding; encoder=None on CPU backend)
        t0 = time.perf_counter()
        encoder = self._extractor._compressor.encoder if self._backend == "gpu" else None
        result = self._chain(decode_result, self._config, encoder=encoder)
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


class ExtractFramesMap(MapFunction):
    """DataStream MapFunction wrapper around _ExtractAndCollectUDF.

    Used for the GPU backend so the extraction operator can be assigned to
    a dedicated SlotSharingGroup with `gpu.A10` external resource —
    isolating GPU work to a TM pod that NVIDIA Container Toolkit will
    actually inject driver libs (libnvidia-encode.so.1, libcuda.so.1)
    into. Without this declaration the TM pod is generic CPU and
    PyNvVideoCodec import fails at _get_driver_version().
    """

    def __init__(self, udf_instance: _ExtractAndCollectUDF):
        self._udf = udf_instance

    def open(self, runtime_context):
        # ScalarFunction.open expects FunctionContext; DataStream passes
        # RuntimeContext. _ExtractAndCollectUDF.open ignores the arg.
        self._udf.open(None)

    def map(self, value):
        # value is Row(segment_id, segment_start_ts, segment_end_ts, video_bytes)
        # — timestamps already cast to STRING in upstream Table .select()
        # so we pass through unchanged.
        segment_id = value[0]
        video_bytes = value[3]
        frames = self._udf.eval(segment_id, video_bytes)
        # Must return Row (not tuple) — RowCoderImpl.encode_to_stream
        # calls .get_fields_by_names(), only Row has it.
        return Row(
            segment_id=segment_id,
            segment_start_ts=value[1],
            segment_end_ts=value[2],
            frames=frames,
        )

    def close(self):
        self._udf.close()


def _bool_env(name: str, default: bool) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on") if os.getenv(name) else default


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    # Validate all required env vars at once → one error covers them all.
    required = {
        "NV_SOURCE_URL":   "HLS upstream URL, e.g. http://host/stream.m3u8",
        "NV_SINK_URL":     "RTMP downstream URL, e.g. rtmp://host/live/stream",
        "NV_LLM_API_KEY":  "commentary LLM API key",
        "BAILIAN_APIKEY":  "dashscope API key for TTS",
    }
    missing = [f"  {k}: {v}" for k, v in required.items() if not os.environ.get(k, "").strip()]
    if missing:
        raise EnvironmentError(
            "[job.py] missing required env vars (set under containerized.{master,taskmanager}.env.*):\n"
            + "\n".join(missing)
        )

    # ── Flink env ────────────────────────────────────────────────────────────
    env = StreamExecutionEnvironment.get_execution_environment()
    # parallelism=1 BEFORE any operator is created so flink-agents
    # action-execute-operator inherits it. With parallelism>1 + constant
    # key_selector, idle instances prevent finish on bounded sources.
    env.set_parallelism(1)
    t_env = StreamTableEnvironment.create(env)
    pf.set_table_environment(t_env)

    # Set python.executable to sys.executable ONLY when not running on a Flink
    # extracted archive (VVP / `flink run -pyarch`). On VVP, sys.executable is
    # /tmp/pyflink/<uuid>/python-archives/nv-demo-wrapper-*.tar.gz/bin/python3.11
    # — a JM-only path that does NOT exist on TM pods. Baking it into the
    # JobGraph kills UDF workers ("python: not found"). VVP form already
    # sets python.executable to the correct relative archive path, which Flink
    # resolves per-pod after extraction; let that win in the cluster case.
    if "/python-archives/" not in sys.executable:
        pf.config.set("python.client.executable", sys.executable)
        pf.config.set("python.executable", sys.executable)
    # Process one element at a time — large bundles deadlock the agent's endInput.
    pf.config.set("python.fn-execution.bundle.size", "1")
    pf.config.set("python.fn-execution.bundle.time", "1000")

    # PYTHONHOME: wrapper run_python.sh sets it on cluster, this is the local-dev
    # uv-fallback (sys.executable=<install>/install/bin/python → parent×2 = real root).
    if not os.environ.get("PYTHONHOME"):
        guess = os.path.dirname(os.path.dirname(os.path.realpath(sys.executable)))
        if os.path.isdir(os.path.join(guess, "lib")):
            os.environ["PYTHONHOME"] = guess
    print(f"[job.py] PYTHONHOME={os.environ.get('PYTHONHOME', '<unset>')}", flush=True)

    # Connector JAR: env var → /flink/usrlib (VVP 附加依赖文件 落点) → 本地 java/target
    # 找不到不报错 — VVP 通过附加依赖可能已注入 classpath。
    _root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    candidates = [os.getenv("NV_CONNECTOR_JAR", "").strip()] + sorted(
        _glob.glob("/flink/usrlib/*connector-mediastream*.jar")
    ) + [os.path.join(_root, "java/target/ververica-connector-mediastream-0.0.1.jar")]
    connector_jar = next((c for c in candidates if c and os.path.isfile(c)), "")
    if connector_jar:
        env.add_jars(f"file://{connector_jar}")
        print(f"[job.py] connector JAR added: {connector_jar}", flush=True)
    else:
        print("[job.py] connector JAR not found locally; relying on VVP-injected classpath", flush=True)

    # ── commentary + agents ──────────────────────────────────────────────────
    # flink-agents 0.2.1 在 RemoteExecutionEnvironment.__init__ 里用 PyYAML 严格解析
    # $FLINK_CONF_DIR/flink-conf.yaml；但 VVP 镜像里那个 yaml 是 Flink legacy 格式
    # （值里带 ":" 不加引号），PyYAML 直接 ScannerError。临时 unset 让 flink-agents 走
    # early-return 跳过 yaml load —— 我们的所有 agents 配置都通过 add_resource() 直传，
    # 不依赖那个文件。还原 FLINK_CONF_DIR 给后续可能用到的代码（pyflink Java 端不靠
    # 这个 env，已经 load 完了）。
    commentary_config = CommentaryConfig.from_env()
    _flink_conf_dir = os.environ.pop("FLINK_CONF_DIR", None)
    try:
        agents_env = AgentsExecutionEnvironment.get_execution_environment(env, t_env=t_env)
    finally:
        if _flink_conf_dir is not None:
            os.environ["FLINK_CONF_DIR"] = _flink_conf_dir
    agents_env.add_resource(
        LLM_CONNECTION,
        ResourceType.CHAT_MODEL_CONNECTION,
        commentary_config.connection_descriptor(),
    )

    # ── Frame extraction + collection UDF ──────────────────────────────────────

    backend = os.getenv("NV_FRAME_BACKEND", "gpu").strip().lower()
    if backend not in ("gpu", "cpu"):
        print(f"[job.py] WARN: NV_FRAME_BACKEND={backend!r} → falling back to gpu", flush=True)
        backend = "gpu"

    extraction_config = ExtractionConfig(
        backend=backend,
        gpu_id=int(os.getenv("NV_FRAME_GPU_ID") or 0),  # cpu-extract default (parity)
        strategy="uniform_fps",
        sample_fps=float(os.getenv("NV_FRAME_SAMPLE_FPS") or 2.0),
    )
    timing_log_path = os.getenv("NV_TIMING_LOG_PATH", "output/timing_log.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(timing_log_path)) or ".", exist_ok=True)

    # ── TTS / subtitle config ────────────────────────────────────────────────
    # NV_SUBTITLE_ENABLED=1 → CosyVoice with word-level cues + cues_json mux path.
    # Otherwise → Qwen-TTS, master's plain v/a mux.
    # 兼容 cpu-extract 时代的旧 env 名字（NV_ENABLE_SUBTITLE / NV_BURN_IN_SUBTITLE）。
    # 旧名仅作为 fallback；新名优先。
    subtitle_enabled = _bool_env(
        "NV_SUBTITLE_ENABLED",
        default=_bool_env("NV_ENABLE_SUBTITLE", default=False),
    )
    subtitle_burn_in = _bool_env(
        "NV_SUBTITLE_BURN_IN",
        default=_bool_env("NV_BURN_IN_SUBTITLE", default=True),
    )
    print(
        f"[job.py] backend={backend} subtitle_enabled={subtitle_enabled} "
        f"subtitle_burn_in={subtitle_burn_in}",
        flush=True,
    )

    if subtitle_enabled:
        tts_config = TTSConfig(
            model=os.getenv("NV_TTS_MODEL", "cosyvoice-v3-flash"),
            voice=os.getenv("NV_TTS_VOICE", "longanyang"),
            api_key=os.getenv("BAILIAN_APIKEY"),
            enable_subtitle=True,
            word_timestamp_enabled=True,
            instruction=os.getenv("NV_TTS_INSTRUCTION") or None,
            # 本地文本调整参数
            adjust_model=os.getenv("NV_ADJUST_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"),
            adjust_model_path=os.getenv("NV_ADJUST_MODEL_PATH"),
            enable_text_adjust=os.getenv("NV_ENABLE_TEXT_ADJUST", "true").lower() != "false",
            adjust_style=os.getenv("NV_ADJUST_STYLE", ""),
            target_duration=_parse_optional_float(os.getenv("NV_TARGET_DURATION")),
            chars_per_second=float(os.getenv("NV_CHARS_PER_SECOND", "3.5")),
            adjust_gpu_memory=float(os.getenv("NV_ADJUST_GPU_MEMORY", "0.4")),
            adjust_max_model_len=int(os.getenv("NV_ADJUST_MAX_MODEL_LEN", "2048")),
            adjust_backend=os.getenv("NV_ADJUST_BACKEND", "auto"),
            timing_log_path=timing_log_path,
        )
    else:
        tts_config = TTSConfig(
            model=os.getenv("NV_TTS_MODEL", "qwen3-tts-flash"),
            voice=os.getenv("NV_TTS_VOICE", "Peter"),
            api_key=os.getenv("BAILIAN_APIKEY"),
            enable_subtitle=False,
            # 本地文本调整参数
            adjust_model=os.getenv("NV_ADJUST_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"),
            adjust_model_path=os.getenv("NV_ADJUST_MODEL_PATH"),
            enable_text_adjust=os.getenv("NV_ENABLE_TEXT_ADJUST", "true").lower() != "false",
            adjust_style=os.getenv("NV_ADJUST_STYLE", ""),
            target_duration=_parse_optional_float(os.getenv("NV_TARGET_DURATION")),
            chars_per_second=float(os.getenv("NV_CHARS_PER_SECOND", "3.5")),
            adjust_gpu_memory=float(os.getenv("NV_ADJUST_GPU_MEMORY", "0.4")),
            adjust_max_model_len=int(os.getenv("NV_ADJUST_MAX_MODEL_LEN", "2048")),
            adjust_backend=os.getenv("NV_ADJUST_BACKEND", "auto"),
            timing_log_path=timing_log_path,
        )

    synthesize_audio_udf = create_synthesize_audio_udf(tts_config)
    synthesize_cues_udf = create_synthesize_cues_udf(tts_config) if subtitle_enabled else None

    # ── Mux UDF ───────────────────────────────────────────────────────────────

    mux_config = MuxConfig(
        timing_log_path=timing_log_path,
        enable_subtitle=subtitle_enabled,
        burn_in_subtitle=subtitle_enabled and subtitle_burn_in,
        subtitle_language=os.getenv("NV_SUBTITLE_LANG", "zho"),  # cpu-extract parity
        carryover_limit=_parse_optional_float(os.getenv("NV_CARRYOVER_LIMIT")),
    )
    if subtitle_enabled:
        mux_video_audio_udf = create_mux_video_audio_with_cues_udf(mux_config)
    else:
        mux_video_audio_udf = create_mux_video_audio_udf(mux_config)

    # ── Commentary logging UDF ────────────────────────────────────────────────
    commentary_log_path = os.getenv("NV_COMMENTARY_LOG_PATH", "output/commentary_log.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(commentary_log_path)) or ".", exist_ok=True)
    log_commentary_udf = create_log_commentary_udf(commentary_log_path)

    # ── Source / Sink (URL single-quote escaped, not rejected) ────────────────

    source_url = os.environ["NV_SOURCE_URL"].replace("'", "''")  # presence checked above
    clip_duration = os.getenv("NV_CLIP_DURATION", "10 s").replace("'", "''")
    sink_url = os.environ["NV_SINK_URL"].replace("'", "''")

    t_env.execute_sql(f"""
        CREATE TABLE source_segments (
            segment_id           STRING,
            segment_start_ts     TIMESTAMP_LTZ(3),
            segment_end_ts       TIMESTAMP_LTZ(3),
            video_bytes          BYTES,
            original_audio_bytes BYTES
        ) WITH (
            'connector'           = 'mediastream',
            'source.url'          = '{source_url}',
            'clip.duration'       = '{clip_duration}',
            'source.auto-recover' = 'true'
        )
    """)
    # ⚠️ CRITICAL: pin the connector to a single physical operator.
    # The Table is referenced in two downstream branches (extract→commentary→tts,
    # and the join feeding mux→sink). The Table planner re-instantiates the
    # `mediastream` SourceFunctionProvider per branch, which spawns TWO independent
    # HlsSourceFunction grabbers against the live HLS playlist. After the first
    # asymmetric reconnect their epoch anchors diverge, segment_ids stop matching,
    # and the inner join silently starves with zero output (job stays "RUNNING"
    # but never produces anything). Symptom: vertex graph shows 2 separate
    # `Source: source_segments[N]` operators.
    # Routing through a DataStream once forces both branches to share a single
    # upstream source operator. Same trick is applied in cpu-extract; required
    # in DataFrame API too because it inherits Table planner's lineage rewrite.
    _source_table = t_env.from_path("source_segments")
    _source_ds = t_env.to_data_stream(_source_table)
    _source_table_pinned = t_env.from_data_stream(
        _source_ds,
        Schema.new_builder()
            .column("segment_id", DataTypes.STRING())
            .column("segment_start_ts", DataTypes.TIMESTAMP_LTZ(3))
            .column("segment_end_ts", DataTypes.TIMESTAMP_LTZ(3))
            .column("video_bytes", DataTypes.BYTES())
            .column("original_audio_bytes", DataTypes.BYTES())
            .build(),
    )
    source_segments = pf.from_table(_source_table_pinned)

    # ── Command source (optional; gated on NV_COMMAND_SOCKET) ─────────────
    # PyFlink's built-in socketTextStream is an unbounded Java SourceFunction.
    # Lines (`<type>\t<text>`) sent over the socket arrive mid-pipeline and
    # reach CommandMergeFunction in real time. Reach the Java method through
    # py4j since PyFlink doesn't expose it on the Python DataStream API.
    # When NV_COMMAND_SOCKET isn't set, leave cmd_df=None so
    # generate_commentary bypasses merge_commands entirely.
    #
    # stream_id ties every command and segment to the live source they belong
    # to (CoProcess keys both streams by it). Single-stream demo: default to
    # NV_STREAM_ID env, fall back to a stable derivative of NV_SOURCE_URL.
    stream_id = os.getenv("NV_STREAM_ID") or source_url.rsplit("/", 1)[-1] or "default"
    sock_spec = os.getenv("NV_COMMAND_SOCKET")
    if sock_spec:
        from pyflink.datastream import DataStream
        from nv_demo.command_source import COMMAND_TYPE_INFO, ParseSocketLineFlatMap
        host, port_str = sock_spec.split(":")
        # Reach into the underlying Java env via py4j — PyFlink doesn't expose
        # socketTextStream on its Python DataStream API. The 4-arg overload
        # takes (host, port, delimiter, maxNumRetries); -1 = infinite retries
        # so the source survives nc/socat restarts on the producer side.
        j_str_ds = env._j_stream_execution_environment.socketTextStream(
            host, int(port_str), "\n", -1,
        )
        cmd_ds = (
            DataStream(j_data_stream=j_str_ds)
            .flat_map(ParseSocketLineFlatMap(stream_id), output_type=COMMAND_TYPE_INFO)
        )
        cmd_df = pf.from_table(t_env.from_data_stream(cmd_ds))
    else:
        cmd_df = None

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
    #
    # GPU backend: 单独走 DataStream Map 算子 + 独立 SlotSharingGroup +
    # gpu.A10 external resource。pf.udf 的 with_column 路径会让 Table planner
    # 把 extraction chain 进 source/calc 同一个 PythonCalc 算子，VVP/k8s 调度
    # 时就拿不到 GPU pod，NVIDIA Container Toolkit 不注入 libnvidia-encode.so.1，
    # PyNvVideoCodec 在 _get_driver_version() 里 dlopen 报错。
    #
    # CPU backend: pf.udf chain 没事，让 planner 自由 chain，节省一次序列化。
    if backend == "gpu":
        # 1) Cast timestamps to STRING at Table level so the DataStream
        #    carries strings directly (downstream from_data_stream schema is
        #    all-STRING; matches what generate_commentary expects).
        _source_for_extract = _source_table_pinned.select(
            col("segment_id"),
            col("segment_start_ts").cast(DataTypes.STRING()).alias("segment_start_ts"),
            col("segment_end_ts").cast(DataTypes.STRING()).alias("segment_end_ts"),
            col("video_bytes"),
        )
        _extract_input_ds = t_env.to_data_stream(_source_for_extract)

        # 2) Map via dedicated DataStream operator. output_type MUST be
        #    explicit — default PICKLED_BYTE_ARRAY makes downstream
        #    from_data_stream unable to align fields against schema.
        _extract_output_type = Types.ROW_NAMED(
            ["segment_id", "segment_start_ts", "segment_end_ts", "frames"],
            [Types.STRING(), Types.STRING(), Types.STRING(), Types.STRING()],
        )
        _extracted_ds = _extract_input_ds.map(
            ExtractFramesMap(_ExtractAndCollectUDF(extraction_config, timing_log_path)),
            output_type=_extract_output_type,
        )

        # 3) Slot sharing group + gpu.A10 external resource.
        #    VVP (`/python-archives/` in sys.executable) → fine-grained slot
        #    with set_external_resource("gpu.A10", 1.0) so k8s picks GPU pod.
        #    Local MiniCluster has no gpu.A10 registered; skip the resource
        #    declaration to avoid NoResourceAvailableException.
        if "/python-archives/" in sys.executable:
            _gpu_slot_group = (
                SlotSharingGroup.builder("gpu-extract")
                .set_cpu_cores(1.0)
                .set_task_heap_memory_mb(512)
                .set_external_resource("gpu.A10", 1.0)
                .build()
            )
        else:
            _gpu_slot_group = SlotSharingGroup.builder("gpu-extract").build()
        _extracted_ds = _extracted_ds.slot_sharing_group(_gpu_slot_group)

        # 4) Back to Table → dataframe.
        _extracted_schema = (
            Schema.new_builder()
            .column("segment_id", DataTypes.STRING())
            .column("segment_start_ts", DataTypes.STRING())
            .column("segment_end_ts", DataTypes.STRING())
            .column("frames", DataTypes.STRING())
            .build()
        )
        _agent_inputs_table = t_env.from_data_stream(_extracted_ds, _extracted_schema)
        agent_inputs = pf.from_table(_agent_inputs_table)
    else:
        # CPU: pf.udf chain — planner fuses with adjacent ops, no GPU
        # resource isolation needed.
        extract_pf_udf = pf.udf(
            _ExtractAndCollectUDF(extraction_config, timing_log_path),
            return_dtype=pf.DataType.string(),
        )
        agent_inputs = (
            source_segments
            .with_column("frames", extract_pf_udf(pf.col("segment_id"), pf.col("video_bytes")))
            .select(
                "segment_id",
                segment_start_ts=pf.col("segment_start_ts").cast(DataTypes.STRING()),
                segment_end_ts=pf.col("segment_end_ts").cast(DataTypes.STRING()),
                frames=pf.col("frames"),
            )
        )

    # ── Generate commentary ───────────────────────────────────────────────────

    commentary_df = generate_commentary(
        agents_env, agent_inputs, cmd_df, commentary_config, stream_id=stream_id,
    )

    # ── Synthesize audio (with JSONL logging) ────────────────────────────────
    # log_commentary_udf is a pass-through that writes to JSONL as a
    # side-effect.  We nest it inside the TTS call so the optimizer cannot
    # prune it (the TTS UDF consumes its return value directly).

    if subtitle_enabled:
        narration_audio = (
            commentary_df
            .with_column(
                "generated_audio_bytes",
                synthesize_audio_udf(
                    pf.col("segment_id"),
                    log_commentary_udf(pf.col("segment_id"), pf.col("segment_start_ts"), pf.col("commentary_script"))
                )
            )
            .with_column(
                "cues_json",
                synthesize_cues_udf(pf.col("segment_id"), pf.col("commentary_script"))
            )
            .select("segment_id", "generated_audio_bytes", "cues_json", "anchor_ms")
        )
    else:
        narration_audio = (
            commentary_df
            .with_column(
                "generated_audio_bytes",
                synthesize_audio_udf(
                    pf.col("segment_id"),
                    log_commentary_udf(pf.col("segment_id"), pf.col("segment_start_ts"), pf.col("commentary_script"))
                )
            )
            .select("segment_id", "generated_audio_bytes", "anchor_ms")
        )

    # ── Join source + narration audio ─────────────────────────────────────────

    if subtitle_enabled:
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
                "cues_json",
                "anchor_ms",
            )
        )
    else:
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
                "anchor_ms",
            )
        )

    # ── Mux video + audio (+ optional cues) ──────────────────────────────────

    if subtitle_enabled:
        encoded_segments = (
            mux_inputs
            .with_column(
                "encoded_video_bytes",
                mux_video_audio_udf(
                    pf.col("segment_id"),
                    pf.col("video_bytes"),
                    pf.col("generated_audio_bytes"),
                    pf.col("cues_json"),
                    pf.col("anchor_ms").cast(DataTypes.INT()),
                )
            )
            .select(
                "segment_id",
                "segment_start_ts",
                "segment_end_ts",
                "encoded_video_bytes",
            )
        )
    else:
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
