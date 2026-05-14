"""Lookahead buffer: per-stream KeyedProcessFunction that emits (current, next)
segment pairs to downstream CommentaryAgent.

Architecture:
  - Process element N: buffer it, register idle timer
  - Process element N+1: emit (buffered_N, next_frame_descriptions=N+1.frame_descriptions), replace
    buffer with N+1
  - Idle timer fires: drop buffered segment silently, no emit (let commentary
    end naturally at last successfully-paired segment)

State per key:
  - buffered_row: PICKLED_BYTE_ARRAY — the segment waiting for its lookahead
  - entered_at_ms: LONG — processing time when it entered the buffer

State invariant (single-parallelism + single stream_id):
  - LookaheadBuffer is per-key; with set_parallelism(1) and one stream_id,
    there's effectively one key. Multi-stream support requires adding a
    stream_id column to the row schema and keyBy on that column (follow-up).
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Generator, Optional, Tuple

from pyflink.common import Row, Types
from pyflink.datastream import KeyedProcessFunction
from pyflink.datastream.state import ValueStateDescriptor


IDLE_DROP_DEFAULT_MS = 60_000


def _pending_questions_to_json(prev: Any) -> str:
    """Coerce prev.pending_questions to a JSON string regardless of shape.

    Upstream sources may put it as a Python list (DataStream LIST<STRING>) or
    a JSON-encoded string (bypass-path UDF, or after a previous lookahead
    round). commentary_agent always json.loads on read, so always emit JSON.
    """
    import json as _json
    pq = getattr(prev, "pending_questions", None)
    if pq is None or pq == "":
        return "[]"
    if isinstance(pq, str):
        # already JSON (or close enough); pass through unchanged
        return pq
    try:
        return _json.dumps(list(pq), ensure_ascii=False)
    except (TypeError, ValueError):
        return "[]"


LOOKAHEAD_OUTPUT_TYPE = Types.ROW_NAMED(
    ["segment_id", "segment_start_ts", "segment_end_ts",
     "frame_descriptions", "next_frame_descriptions",
     "pending_questions", "style_state"],
    # pending_questions: JSON-encoded STRING (not LIST<STRING>). PyFlink's
    # Table→DataStream conversion materializes LIST as
    # LegacyTypeInformationType which then can't be cast to ArrayType during
    # key_by serializer setup (InternalSerializers.createInternal
    # ClassCastException). JSON-STRING avoids the cast path entirely;
    # commentary_agent parses on read via json.loads.
    [Types.STRING(), Types.STRING(), Types.STRING(),
     Types.STRING(), Types.STRING(),
     Types.STRING(), Types.STRING()],
)


def _lookahead_step(
    prev: Optional[Any],
    prev_entered_at: Optional[int],
    current: Any,
    now_ms: int,
) -> Tuple[Optional[Any], Any, int]:
    """Pure step function.

    Inputs: prev / current are objects (Row or SimpleNamespace) carrying
    attributes: segment_id, segment_start_ts, segment_end_ts,
    frame_descriptions. Optionally: pending_questions, style_state (added
    by command_merge; absent on bypass path — getattr with defaults handles
    both cases).

    Returns (emit, new_prev, new_entered_at):
      - emit: a SimpleNamespace with segment_id, segment_start_ts,
        segment_end_ts, frame_descriptions, next_frame_descriptions,
        pending_questions, style_state —
        or None if no emission this step.
      - new_prev: the segment to buffer going forward (= current).
      - new_entered_at: timestamp (now_ms) for the buffered segment.
    """
    if prev is None:
        return None, current, now_ms

    emit = SimpleNamespace(
        segment_id=prev.segment_id,
        segment_start_ts=prev.segment_start_ts,
        segment_end_ts=prev.segment_end_ts,
        frame_descriptions=prev.frame_descriptions,
        next_frame_descriptions=current.frame_descriptions,
        # Normalize pending_questions to JSON STRING regardless of input shape
        # (PyFlink may surface it as Python list when command_merge upstream
        # emits LIST<STRING>; for that case, json.dumps converts to STRING).
        pending_questions=_pending_questions_to_json(prev),
        style_state=getattr(prev, "style_state", "") or "",
    )
    return emit, current, now_ms


def _is_idle_expired(
    entered_at_ms: Optional[int],
    now_ms: int,
    idle_drop_ms: int,
) -> bool:
    """Whether the buffered segment has been idle past the threshold."""
    if entered_at_ms is None:
        return False
    return now_ms >= entered_at_ms + idle_drop_ms


class LookaheadBuffer(KeyedProcessFunction):
    """Per-key 1-segment buffer producing (current, next) pairs.

    See module docstring for state invariants.
    """

    def __init__(self, idle_drop_ms: int = IDLE_DROP_DEFAULT_MS):
        self._idle_drop_ms = idle_drop_ms

    def open(self, runtime_context):
        self._buffered = runtime_context.get_state(
            ValueStateDescriptor("buffered_row", Types.PICKLED_BYTE_ARRAY())
        )
        self._entered_at = runtime_context.get_state(
            ValueStateDescriptor("entered_at_ms", Types.LONG())
        )

    def process_element(self, value, ctx) -> Generator[Row, None, None]:
        prev = self._buffered.value()
        prev_entered = self._entered_at.value()
        now_ms = ctx.timer_service().current_processing_time()

        emit, new_prev, new_entered = _lookahead_step(prev, prev_entered, value, now_ms)
        if emit is not None:
            # Named Row construction — downstream commentary_agent reads
            # segment["frame_descriptions"] etc via dict-style access which
            # requires _fields metadata on the Row instance. Positional
            # Row(...) loses field names → AttributeError: _fields when
            # __getitem__ tries to map key→index.
            yield Row(
                segment_id=emit.segment_id,
                segment_start_ts=emit.segment_start_ts,
                segment_end_ts=emit.segment_end_ts,
                frame_descriptions=emit.frame_descriptions,
                next_frame_descriptions=emit.next_frame_descriptions,
                pending_questions=emit.pending_questions,
                style_state=emit.style_state,
            )

        self._buffered.update(new_prev)
        self._entered_at.update(new_entered)
        ctx.timer_service().register_processing_time_timer(now_ms + self._idle_drop_ms)

    def on_timer(self, timestamp, ctx):
        # PyFlink runtime calls `yield from on_timer(...)` so this must be
        # a generator (return None → TypeError 'NoneType' is not iterable).
        # The body emits nothing; the trailing `yield` after `return` keeps
        # CPython parsing this as a generator function.
        entered = self._entered_at.value()
        if not _is_idle_expired(entered, timestamp, self._idle_drop_ms):
            # Stale timer (buffer was refreshed); ignore.
            return
        buffered = self._buffered.value()
        seg_id = getattr(buffered, "segment_id", None) if buffered else None
        print(f"[lookahead] idle_drop key={ctx.get_current_key()} segment_id={seg_id}")
        self._buffered.clear()
        self._entered_at.clear()
        return
        yield  # unreachable; marker that makes this a generator


def apply_lookahead(
    df,
    t_env,
    stream_id: str,
    idle_drop_ms: int = IDLE_DROP_DEFAULT_MS,
):
    """Insert 1-step lookahead between current `df` and downstream consumer.

    Input df columns:  segment_id, segment_start_ts, segment_end_ts,
                       frame_descriptions[, pending_questions, style_state]
    Output df columns: same + next_frame_descriptions (STRING JSON),
                       pending_questions (ARRAY<STRING>), style_state (STRING)

    pending_questions / style_state are passed through from the input row when
    present (merge_commands path). On the bypass path (cmd_df=None) callers
    should add empty defaults before calling; _lookahead_step uses getattr
    with safe defaults so tests without those columns also work.

    The output replaces commentary_agent's input. Downstream reads
    next_frame_descriptions as the "future context" hint.
    """
    import pyflink.dataframe as pf
    from pyflink.table import Schema, DataTypes

    # Table → DataStream
    input_table = df.to_table()
    input_ds = t_env.to_data_stream(input_table)

    # KeyBy stream_id (constant under single-stream pipeline)
    keyed = input_ds.key_by(
        lambda _row: stream_id,
        key_type=Types.STRING(),
    )
    out_ds = keyed.process(
        LookaheadBuffer(idle_drop_ms=idle_drop_ms),
        output_type=LOOKAHEAD_OUTPUT_TYPE,
    )

    out_schema = (
        Schema.new_builder()
        .column("segment_id", DataTypes.STRING())
        .column("segment_start_ts", DataTypes.STRING())
        .column("segment_end_ts", DataTypes.STRING())
        .column("frame_descriptions", DataTypes.STRING())
        .column("next_frame_descriptions", DataTypes.STRING())
        # pending_questions = JSON-encoded list (see LOOKAHEAD_OUTPUT_TYPE comment)
        .column("pending_questions", DataTypes.STRING())
        .column("style_state", DataTypes.STRING())
        .build()
    )
    return pf.from_table(t_env.from_data_stream(out_ds, out_schema))
