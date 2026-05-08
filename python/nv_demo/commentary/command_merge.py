"""CoProcess that merges user commands into the segment stream."""
from __future__ import annotations

import logging

import pyflink.dataframe as pf
from pyflink.common import Row
from pyflink.common.typeinfo import Types
from pyflink.datastream import KeyedCoProcessFunction
from pyflink.datastream.state import ListStateDescriptor, ValueStateDescriptor
from pyflink.table import StreamTableEnvironment

_LOG = logging.getLogger(__name__)


_KEYED_SEG_TYPE = Types.ROW_NAMED(
    ["stream_id", "segment_id", "segment_start_ts", "segment_end_ts", "frame_descriptions"],
    [Types.STRING(), Types.STRING(), Types.STRING(), Types.STRING(), Types.STRING()],
)

_MERGED_OUTPUT_TYPE = Types.ROW_NAMED(
    ["stream_id", "segment_id", "segment_start_ts", "segment_end_ts",
     "frame_descriptions", "pending_questions", "style_state"],
    [Types.STRING(), Types.STRING(), Types.STRING(), Types.STRING(),
     Types.STRING(), Types.LIST(Types.STRING()), Types.STRING()],
)


class CommandMergeFunction(KeyedCoProcessFunction):
    """Merge user-command stream into segment stream.

    Keyed by `stream_id` — the live source / channel identifier carried by both
    inputs. Each keyed instance owns the `style_state` (ValueState) and the
    `pending_questions` queue (ListState) for its stream.

    Left input (process_element1): segments. Drains pending_questions and
    snapshots style_state into the emitted row.

    Right input (process_element2): commands. type=='question' appends to
    pending; type=='style' overwrites style_state. Never emits to downstream.
    """

    def open(self, runtime_context):
        self._style = runtime_context.get_state(
            ValueStateDescriptor("style_state", Types.STRING())
        )
        self._pending = runtime_context.get_list_state(
            ListStateDescriptor("pending_questions", Types.STRING())
        )

    def process_element1(self, segment, ctx):
        questions = list(self._pending.get() or [])
        # NOTE: clear-on-drain — if downstream commentary fails for this
        # segment, questions are lost. Acceptable for demo (questions are
        # time-sensitive); production needs ack-after-success.
        self._pending.clear()
        style = self._style.value() or ""

        # Only log when there's something interesting to report. drain fires
        # once per segment (every ~10s); without the guard a long-running
        # job with no commands would spam INFO every segment forever.
        if questions or style:
            _LOG.info(
                "command_merge.drain stream_id=%s segment_id=%s pending_count=%d style_set=%s",
                segment.stream_id, segment.segment_id, len(questions), bool(style),
            )

        yield Row(
            stream_id=segment.stream_id,
            segment_id=segment.segment_id,
            segment_start_ts=segment.segment_start_ts,
            segment_end_ts=segment.segment_end_ts,
            frame_descriptions=segment.frame_descriptions,
            pending_questions=questions,
            style_state=style,
        )

    def process_element2(self, command, ctx):
        if command.type == "question":
            self._pending.add(command.text)
            _LOG.info("command_merge.enqueue stream_id=%s cmd_id=%s text=%r",
                      command.stream_id, command.cmd_id, command.text)
        elif command.type == "style":
            self._style.update(command.text)
            _LOG.info("command_merge.style_update stream_id=%s cmd_id=%s text=%r",
                      command.stream_id, command.cmd_id, command.text)
        # No yield: commands do not emit downstream.
        return
        yield  # pragma: no cover  -- makes this a generator


class _SegInjectStreamId:
    """Picklable map function: prepend stream_id to a seg row."""
    def __init__(self, stream_id: str):
        self._stream_id = stream_id

    def __call__(self, r):
        return Row(
            stream_id=self._stream_id,
            segment_id=r.segment_id,
            segment_start_ts=r.segment_start_ts,
            segment_end_ts=r.segment_end_ts,
            frame_descriptions=r.frame_descriptions,
        )


def merge_commands(
    seg_df: pf.DataFrame,
    cmd_df: pf.DataFrame,
    t_env: StreamTableEnvironment,
    stream_id: str,
) -> pf.DataFrame:
    """Bridge DataFrame ↔ DataStream to apply CommandMergeFunction.

    Both seg_ds and cmd_ds are keyed by `stream_id`. In the single-stream PoC
    the value is constant (job-level config), so all events route to one
    keyed instance — required for global ordering and shared style/pending
    state. Multi-stream extension would have the source emit varying
    stream_id per row; the keying logic stays the same.

    Output adds `pending_questions` (LIST<STRING>) and `style_state` (STRING)
    to the segment row, plus passes through `stream_id`.
    """
    seg_ds_raw = t_env.to_data_stream(seg_df.to_table())
    cmd_ds = t_env.to_data_stream(cmd_df.to_table())

    # Inject stream_id into seg rows (one Python map op, ~1 record per 10s —
    # negligible overhead). When the source eventually carries stream_id
    # natively, drop this map and forward seg_ds_raw directly.
    seg_ds = seg_ds_raw.map(
        _SegInjectStreamId(stream_id),
        output_type=_KEYED_SEG_TYPE,
    )

    enriched_ds = (
        seg_ds.key_by(lambda r: r.stream_id)
        .connect(cmd_ds.key_by(lambda r: r.stream_id))
        .process(CommandMergeFunction(), output_type=_MERGED_OUTPUT_TYPE)
    )
    return pf.from_table(t_env.from_data_stream(enriched_ds))
