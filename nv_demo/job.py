from pyflink.datastream import StreamExecutionEnvironment
from pyflink.table import DataTypes, Schema, Table, TableEnvironment, StreamTableEnvironment

FRAME_PAYLOAD_TYPE = DataTypes.ROW(
    [
        DataTypes.FIELD("frame_seq", DataTypes.INT()),
        DataTypes.FIELD("frame_offset_ms", DataTypes.BIGINT()),
        DataTypes.FIELD("frame_bytes", DataTypes.BYTES()),
    ]
)

VIEW_SCHEMAS = {
    "source_segments": (
        Schema.new_builder()
        .column("segment_id", DataTypes.STRING())
        .column("segment_start_ts", DataTypes.TIMESTAMP_LTZ(3))
        .column("segment_end_ts", DataTypes.TIMESTAMP_LTZ(3))
        .column("video_bytes", DataTypes.BYTES())
        .column("original_audio_bytes", DataTypes.BYTES())
        .build()
    ),
    "extracted_frames": (
        Schema.new_builder()
        .column("segment_id", DataTypes.STRING())
        .column("segment_start_ts", DataTypes.TIMESTAMP_LTZ(3))
        .column("segment_end_ts", DataTypes.TIMESTAMP_LTZ(3))
        .column("frame_seq", DataTypes.INT())
        .column("frame_offset_ms", DataTypes.BIGINT())
        .column("frame_bytes", DataTypes.BYTES())
        .build()
    ),
    "compressed_frames": (
        Schema.new_builder()
        .column("segment_id", DataTypes.STRING())
        .column("segment_start_ts", DataTypes.TIMESTAMP_LTZ(3))
        .column("segment_end_ts", DataTypes.TIMESTAMP_LTZ(3))
        .column("frame_seq", DataTypes.INT())
        .column("frame_offset_ms", DataTypes.BIGINT())
        .column("frame_bytes", DataTypes.BYTES())
        .build()
    ),
    "agent_inputs": (
        Schema.new_builder()
        .column("segment_id", DataTypes.STRING())
        .column("segment_start_ts", DataTypes.TIMESTAMP_LTZ(3))
        .column("segment_end_ts", DataTypes.TIMESTAMP_LTZ(3))
        .column("frames", DataTypes.ARRAY(FRAME_PAYLOAD_TYPE))
        .build()
    ),
    "agent_outputs": (
        Schema.new_builder()
        .column("segment_id", DataTypes.STRING())
        .column("segment_start_ts", DataTypes.TIMESTAMP_LTZ(3))
        .column("segment_end_ts", DataTypes.TIMESTAMP_LTZ(3))
        .column("commentary_script", DataTypes.STRING())
        .build()
    ),
    "narration_audio": (
        Schema.new_builder()
        .column("segment_id", DataTypes.STRING())
        .column("segment_start_ts", DataTypes.TIMESTAMP_LTZ(3))
        .column("segment_end_ts", DataTypes.TIMESTAMP_LTZ(3))
        .column("generated_audio_bytes", DataTypes.BYTES())
        .build()
    ),
    "encode_inputs": (
        Schema.new_builder()
        .column("segment_id", DataTypes.STRING())
        .column("segment_start_ts", DataTypes.TIMESTAMP_LTZ(3))
        .column("segment_end_ts", DataTypes.TIMESTAMP_LTZ(3))
        .column("video_bytes", DataTypes.BYTES())
        .column("original_audio_bytes", DataTypes.BYTES())
        .column("generated_audio_bytes", DataTypes.BYTES())
        .build()
    ),
    "encoded_segments": (
        Schema.new_builder()
        .column("segment_id", DataTypes.STRING())
        .column("segment_start_ts", DataTypes.TIMESTAMP_LTZ(3))
        .column("segment_end_ts", DataTypes.TIMESTAMP_LTZ(3))
        .column("encoded_video_bytes", DataTypes.BYTES())
        .build()
    ),
}


def register_source_table(t_env: TableEnvironment) -> Table:
    """Declare the source boundary that produces `source_segments`."""
    return None


def extract_frames(t_env: TableEnvironment, source_segments: Table) -> Table:
    """Declare the edge `source_segments -> extracted_frames`."""
    return None


def compress_frames(t_env: TableEnvironment, extracted_frames: Table) -> Table:
    """Declare the edge `extracted_frames -> compressed_frames`."""
    return None


def build_agent_inputs(t_env: TableEnvironment, compressed_frames: Table) -> Table:
    """Declare the edge `compressed_frames -> agent_inputs`."""
    return None


def generate_commentary(t_env: TableEnvironment, agent_inputs: Table) -> Table:
    """Declare the edge `agent_inputs -> agent_outputs`."""
    return None


def synthesize_audio(t_env: TableEnvironment, agent_outputs: Table) -> Table:
    """Declare the edge `agent_outputs -> narration_audio`."""
    return None


def build_encode_inputs(
    t_env: TableEnvironment,
    source_segments: Table,
    narration_audio: Table,
) -> Table:
    """Declare the join `source_segments + narration_audio -> encode_inputs`."""
    return None


def encode_segments(t_env: TableEnvironment, encode_inputs: Table) -> Table:
    """Declare the edge `encode_inputs -> encoded_segments`."""
    return None


def sink(t_env: TableEnvironment, encoded_segments: Table) -> None:
    """Declare the sink boundary that consumes `encoded_segments`."""
    return None


def build_job_pipeline(t_env: TableEnvironment) -> None:
    """Declare the PyFlink job topology in stage order."""
    source_segments = register_source_table(t_env)
    extracted_frames = extract_frames(t_env, source_segments)
    compressed_frames = compress_frames(t_env, extracted_frames)
    agent_inputs = build_agent_inputs(t_env, compressed_frames)
    agent_outputs = generate_commentary(t_env, agent_inputs)
    narration_audio = synthesize_audio(t_env, agent_outputs)
    encode_inputs = build_encode_inputs(t_env, source_segments, narration_audio)
    encoded_segments = encode_segments(t_env, encode_inputs)
    sink(t_env, encoded_segments)

def main() -> None:
    """Build the job skeleton inside a streaming TableEnvironment."""
    env = StreamExecutionEnvironment.get_execution_environment()
    t_env = StreamTableEnvironment.create(env)

    build_job_pipeline(t_env)
