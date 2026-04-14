import os

from pyflink.datastream import StreamExecutionEnvironment
from pyflink.table import DataTypes, StreamTableEnvironment
from pyflink.table.expressions import col, call
from pyflink.table.udf import udf, udtf

from flink_agents.api.execution_environment import AgentsExecutionEnvironment
from flink_agents.api.resource import ResourceType

from nv_demo.commentary import generate_commentary
from nv_demo.commentary.config import LLM_CONNECTION, CommentaryConfig
from operators.mux_udf import MuxConfig, create_mux_video_audio_udf
from operators.tts_udf import TTSConfig, create_synthesize_audio_udf


# ── UDF declarations ──────────────────────────────────────────────────────────

@udtf(result_types=[DataTypes.INT(), DataTypes.BIGINT(), DataTypes.BYTES()])
def extract_frames_udtf(video_bytes): ...  # yields (frame_seq, frame_offset_ms, frame_bytes)

@udf(result_type=DataTypes.BYTES())
def compress_frame_udf(frame_bytes): ...

# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    env = StreamExecutionEnvironment.get_execution_environment()
    t_env = StreamTableEnvironment.create(env)

    # Build commentary config and register LLM connection
    commentary_config = CommentaryConfig.from_env()
    agents_env = AgentsExecutionEnvironment.get_execution_environment(env, t_env=t_env)
    agents_env.add_resource(
        LLM_CONNECTION,
        ResourceType.CHAT_MODEL_CONNECTION,
        commentary_config.connection_descriptor(),
    )

    # ── TTS Configuration ─────────────────────────────────────────────────────

    tts_config = TTSConfig(
        model="qwen3-tts-flash",
        voice="Peter",
        api_key=os.getenv("BAILIAN_APIKEY"),  # 或直接指定: "sk-xxx"
        language_type="Chinese",
    )
    synthesize_audio_udf = create_synthesize_audio_udf(tts_config)
    
    # ── Mux Configuration ─────────────────────────────────────────────────────

    mux_config = MuxConfig(
        output_format="mp4"
    )
    mux_video_audio_udf = create_mux_video_audio_udf(mux_config)

    # ── Source ────────────────────────────────────────────────────────────────

    t_env.execute_sql("""
        CREATE TABLE source_segments (
            segment_id          STRING,
            segment_start_ts    TIMESTAMP_LTZ(3),
            segment_end_ts      TIMESTAMP_LTZ(3),
            video_bytes         BYTES,
            original_audio_bytes BYTES
        ) WITH ( 'connector' = '...' )
    """)

    source_segments = t_env.from_path("source_segments")

    # ── Extract frames ────────────────────────────────────────────────────────

    extracted_frames = (
        source_segments
        .join_lateral(
            extract_frames_udtf(col("video_bytes"))
            .alias("frame_seq", "frame_offset_ms", "frame_bytes")
        )
        .select(
            col("segment_id"), col("segment_start_ts"), col("segment_end_ts"),
            col("frame_seq"), col("frame_offset_ms"), col("frame_bytes"),
        )
    )

    # ── Compress frames ───────────────────────────────────────────────────────

    compressed_frames = (
        extracted_frames
        .add_columns(compress_frame_udf(col("frame_bytes")).alias("compressed_bytes"))
        .select(
            col("segment_id"), col("segment_start_ts"), col("segment_end_ts"),
            col("frame_seq"), col("frame_offset_ms"),
            col("compressed_bytes").alias("frame_bytes"),
        )
    )

    # ── Build agent inputs (group frames back per segment) ────────────────────

    agent_inputs = (
        compressed_frames
        .group_by(col("segment_id"), col("segment_start_ts"), col("segment_end_ts"))
        .select(
            col("segment_id"),
            col("segment_start_ts"),
            col("segment_end_ts"),
            call("COLLECT", col("frame_bytes")).alias("frames"),
        )
    )

    # ── Generate commentary ───────────────────────────────────────────────────

    agent_outputs = generate_commentary(agents_env, agent_inputs, commentary_config)

    # ── Synthesize audio ──────────────────────────────────────────────────────

    narration_audio = (
        agent_outputs
        .add_columns(synthesize_audio_udf(col("commentary_script")).alias("generated_audio_bytes"))
        .select(col("segment_id"), col("segment_start_ts"), col("segment_end_ts"), col("generated_audio_bytes"))
    )

    # ── Join source + narration audio ─────────────────────────────────────────

    mux_inputs = (
        source_segments
        .join(
            narration_audio.rename_columns(col("segment_id").alias("_segment_id")),
            col("segment_id") == col("_segment_id"),
        )
        .select(
            col("segment_id"), col("segment_start_ts"), col("segment_end_ts"),
            col("video_bytes"), col("generated_audio_bytes"),
        )
    )

    # ── Mux video and audio ───────────────────────────────────────────────────

    encoded_segments = (
        mux_inputs
        .add_columns(
            mux_video_audio_udf(
                col("video_bytes"),
                col("generated_audio_bytes"),
            ).alias("encoded_video_bytes")
        )
        .select(col("segment_id"), col("segment_start_ts"), col("segment_end_ts"), col("encoded_video_bytes"))
    )

    # ── Sink ──────────────────────────────────────────────────────────────────

    t_env.execute_sql("""
        CREATE TABLE encoded_segments (
            segment_id          STRING,
            segment_start_ts    TIMESTAMP_LTZ(3),
            segment_end_ts      TIMESTAMP_LTZ(3),
            encoded_video_bytes BYTES
        ) WITH ( 'connector' = '...' )
    """)

    encoded_segments.execute_insert("encoded_segments")
