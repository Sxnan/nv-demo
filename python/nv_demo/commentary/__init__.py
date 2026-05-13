"""commentary — two-stage sports video commentary pipeline.

Public API:
    generate_commentary(agents_env, source_df, cmd_df, config, stream_id) -> DataFrame
"""
import json

import pyflink.dataframe as pf
from pyflink.common import Row, Types

from flink_agents.api.execution_environment import AgentsExecutionEnvironment

from nv_demo.commentary.config import CommentaryConfig


@pf.udf(return_dtype=pf.DataType.string())
def _validate_fds_udf(fds_json):
    """Apply cross-frame validation rules on JSON-serialized frame descriptions."""
    from nv_demo.commentary.validation import validate_frame_descriptions
    fds = json.loads(fds_json)
    validated = validate_frame_descriptions(fds)
    return json.dumps(validated, ensure_ascii=False)


def generate_commentary(
    agents_env: AgentsExecutionEnvironment,
    source_df: pf.DataFrame,
    cmd_df,  # pf.DataFrame | None
    config: CommentaryConfig,
    stream_id: str = "default",
) -> pf.DataFrame:
    """Transform a DataFrame of video segments into a DataFrame of commentary scripts.

    Pipeline: frame_description UDF → validate UDF → (optional) command merge → CommentaryAgent.

    Args:
        agents_env: flink-agents execution environment (LLM connection already registered).
        source_df: upstream DataFrame; each row must contain:
            segment_id, segment_start_ts, segment_end_ts, frames.
        cmd_df: user-command DataFrame with columns
            stream_id, cmd_id, cmd_proc_time, type, text.
            Pass None to skip command merge.
        config: commentary pipeline configuration.
        stream_id: live-source identifier this job is processing. CoProcess
            keys both seg and cmd streams by this value. Default "default" is
            fine for single-stream demos.

    Returns:
        DataFrame with columns:
            segment_id (STRING), segment_start_ts (STRING),
            segment_end_ts (STRING), commentary_script (STRING).
    """
    # Lazy imports to avoid pemja deadlock
    from nv_demo.commentary.frame_description_udf import (
        FrameDescriptionConfig, create_frame_description_udf,
    )
    from nv_demo.commentary.commentary_agent import CommentaryAgent

    t_env = agents_env.t_env

    # ── Step 1: Frame descriptions (parallel VLM UDF) ─────────────────────
    fd_config = FrameDescriptionConfig(
        api_key=config.llm_api_key,
        base_url=config.llm_base_url,
        model=config.frame_desc_model,
        additional_kwargs=config.frame_desc_additional_kwargs,
        parallelism=config.frame_desc_parallelism,
        timing_log_path=config.timing_log_path,
    )
    frame_desc_udf = create_frame_description_udf(fd_config)

    desc_df = (
        source_df
        .with_column(
            "frame_descriptions",
            frame_desc_udf(pf.col("segment_id"), pf.col("frames"))
        )
        .select("segment_id", "segment_start_ts", "segment_end_ts", "frame_descriptions")
    )

    # ── Step 2: Validation UDF ────────────────────────────────────────────
    validated_df = desc_df.with_column(
        "frame_descriptions",
        _validate_fds_udf(pf.col("frame_descriptions"))
    )

    # ── Step 3: Command merge (only when cmd_df is provided) ──────────────
    # CommentaryAgent reads pending_questions/style_state via _row_get_optional;
    # missing columns are tolerated (default to None → "" / []) on the bypass
    # path where validated_df doesn't go through merge_commands.
    if cmd_df is None:
        enriched_df = validated_df
    else:
        from nv_demo.commentary.command_merge import merge_commands
        enriched_df = merge_commands(validated_df, cmd_df, t_env, stream_id)

    # ── Step 4: Commentary (flink-agents) ─────────────────────────────────
    # key_selector partitions short_term_memory (prev_scripts, prev_frame_descs,
    # current_frame_descs) by stream_id, matching how merge_commands keys its
    # ValueState/ListState. Closure captures the job-level stream_id since
    # validated_df doesn't always carry stream_id as a column on the bypass
    # path (cmd_df=None). Single-stream demo: same as a constant; multi-stream
    # would also need to plumb stream_id through validated_df and switch to
    # `lambda x: x.stream_id`.
    commentary_stream = (
        agents_env
        .from_table(enriched_df.to_table(), key_selector=lambda _: stream_id)
        .apply(CommentaryAgent(config))
        .to_datastream()
    )

    commentary_row_stream = commentary_stream.map(
        lambda s: Row(s["segment_id"], s["segment_start_ts"],
                      s["segment_end_ts"], s["commentary_script"]),
        output_type=Types.ROW_NAMED(
            ["segment_id", "segment_start_ts", "segment_end_ts", "commentary_script"],
            [Types.STRING(), Types.STRING(), Types.STRING(), Types.STRING()],
        ),
    )
    return pf.from_table(t_env.from_data_stream(commentary_row_stream))
