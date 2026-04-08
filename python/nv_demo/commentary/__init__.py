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
from nv_demo.commentary.frame_description_agent import BatchFrameDescriptionAgent
from nv_demo.commentary.commentary_agent import CommentaryAgent
from nv_demo.commentary.validation import validate_frame_descriptions


# ── Schema for BatchFrameDescriptionAgent output ─────────────────────────────
# frame_descriptions is JSON-serialized as STRING for Table compatibility.

_DESC_ROW_TYPE = Types.ROW_NAMED(
    ["segment_id", "segment_start_ts", "segment_end_ts", "frame_descriptions"],
    [Types.STRING(), Types.STRING(), Types.STRING(), Types.STRING()],
)


@udf(result_type=DataTypes.STRING())
def _validate_fds_udf(fds_json):
    """Apply cross-frame validation rules on JSON-serialized frame descriptions."""
    fds = json.loads(fds_json)
    validated = validate_frame_descriptions(fds)
    return json.dumps(validated, ensure_ascii=False)


def generate_commentary(
    agents_env: AgentsExecutionEnvironment,
    source_table: Table,
    config: CommentaryConfig,
) -> Table:
    """Transform a table of video segments into a table of commentary scripts.

    Pipeline: BatchFrameDescriptionAgent → validate (Table UDF) → CommentaryAgent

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
    t_env = agents_env.t_env

    # Agent 1: frame descriptions (Table → DataStream → typed Row → Table)
    desc_stream = (
        agents_env
        .from_table(source_table, key_selector=lambda x: x["segment_id"])
        .apply(BatchFrameDescriptionAgent(config))
        .to_datastream()
    )
    desc_row_stream = desc_stream.map(
        lambda s: Row(s["segment_id"], s["segment_start_ts"],
                      s["segment_end_ts"], s["frame_descriptions"]),
        output_type=_DESC_ROW_TYPE,
    )
    desc_table = t_env.from_data_stream(desc_row_stream)

    # Validation: Table UDF
    validated_table = desc_table.select(
        col("segment_id"),
        col("segment_start_ts"),
        col("segment_end_ts"),
        _validate_fds_udf(col("frame_descriptions")).alias("frame_descriptions"),
    )

    # Agent 2: commentary (Table → DataStream)
    commentary_stream = (
        agents_env
        .from_table(validated_table, key_selector=lambda x: x["segment_id"])
        .apply(CommentaryAgent(config))
        .to_datastream()
    )

    # Convert commentary output to Table
    commentary_row_stream = commentary_stream.map(
        lambda s: Row(s["segment_id"], s["segment_start_ts"],
                      s["segment_end_ts"], s["commentary_script"]),
        output_type=Types.ROW_NAMED(
            ["segment_id", "segment_start_ts", "segment_end_ts", "commentary_script"],
            [Types.STRING(), Types.STRING(), Types.STRING(), Types.STRING()],
        ),
    )
    return t_env.from_data_stream(commentary_row_stream)
