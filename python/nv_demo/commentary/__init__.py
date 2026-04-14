"""commentary — two-stage sports video commentary pipeline.

Public API:
    generate_commentary(agents_env, source_table, config) -> Table
"""
import json

from pyflink.common import Row, Types
from pyflink.table import DataTypes, Table
from pyflink.table.expressions import col
from pyflink.table.udf import udf

from flink_agents.api.execution_environment import AgentsExecutionEnvironment

from nv_demo.commentary.config import CommentaryConfig


@udf(result_type=DataTypes.STRING())
def _validate_fds_udf(fds_json):
    """Apply cross-frame validation rules on JSON-serialized frame descriptions."""
    from nv_demo.commentary.validation import validate_frame_descriptions
    fds = json.loads(fds_json)
    validated = validate_frame_descriptions(fds)
    return json.dumps(validated, ensure_ascii=False)


def generate_commentary(
    agents_env: AgentsExecutionEnvironment,
    source_table: Table,
    config: CommentaryConfig,
) -> Table:
    """Transform a table of video segments into a table of commentary scripts.

    Pipeline: frame_description UDF → validate UDF → CommentaryAgent

    Args:
        agents_env: flink-agents execution environment (LLM connection already registered).
        source_table: upstream table; each row must contain:
            segment_id, segment_start_ts, segment_end_ts, frames.
        config: commentary pipeline configuration.

    Returns:
        Table with columns:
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
        additional_kwargs=config.model_additional_kwargs,
        parallelism=config.frame_desc_parallelism,
        timing_log_path=config.timing_log_path,
    )
    frame_desc_udf = create_frame_description_udf(fd_config)

    desc_table = source_table.select(
        col("segment_id"),
        col("segment_start_ts"),
        col("segment_end_ts"),
        frame_desc_udf(col("segment_id"), col("frames")).alias("frame_descriptions"),
    )

    # ── Step 2: Validation UDF ────────────────────────────────────────────
    validated_table = desc_table.select(
        col("segment_id"),
        col("segment_start_ts"),
        col("segment_end_ts"),
        _validate_fds_udf(col("frame_descriptions")).alias("frame_descriptions"),
    )

    # ── Step 3: Commentary (flink-agents) ─────────────────────────────────
    commentary_stream = (
        agents_env
        .from_table(validated_table, key_selector=lambda x: "stream")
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
    return t_env.from_data_stream(commentary_row_stream)
