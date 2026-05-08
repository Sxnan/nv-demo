"""Command source for interactive commentary input.

The cmd source is a TCP socket reading `<type>\\t<text>` lines, fed by
`env.socket_text_stream` (Java SourceFunction, unbounded). This is the only
supported wiring — earlier prototypes used `env.from_collection` + a custom
`DelayedEmitFn` KeyedProcessFunction with processing-time timers, but bounded
sources cause `StreamTask.timerService.quiesce()` to cancel pending timers
before they fire. See README "可选：交互式解说" for the operational shape.
"""
from __future__ import annotations

import time
from typing import Optional

from pyflink.common import Row
from pyflink.common.typeinfo import Types
from pyflink.datastream import FlatMapFunction

_VALID_TYPES = frozenset({"question", "style"})

COMMAND_TYPE_INFO = Types.ROW_NAMED(
    ["stream_id", "cmd_id", "cmd_proc_time", "type", "text"],
    [Types.STRING(), Types.STRING(), Types.LONG(), Types.STRING(), Types.STRING()],
)


def parse_socket_line(line: str, stream_id: str) -> Optional[Row]:
    """Parse a single `<type>\\t<text>` socket line into a command Row.

    `stream_id` is the live-source identifier the command is bound to (in the
    single-stream PoC it's the job-level configured constant; multi-stream
    extensions could embed it in the line protocol and parse it here).

    Returns None for blank, comment, or malformed input. `cmd_id` is derived
    from wall-clock nanoseconds to keep collisions unlikely under bursts.
    """
    stripped = line.rstrip("\r\n").strip()
    if not stripped or stripped.startswith("#"):
        return None
    parts = stripped.split("\t", 1)
    if len(parts) != 2:
        return None
    type_ = parts[0].strip()
    text = parts[1]
    if type_ not in _VALID_TYPES:
        return None
    now_ns = time.time_ns()
    return Row(
        stream_id=stream_id,
        cmd_id=f"sock-{now_ns}",
        cmd_proc_time=now_ns // 1_000_000,
        type=type_,
        text=text,
    )


class ParseSocketLineFlatMap(FlatMapFunction):
    """Map each socket line to 0 or 1 command Row(s); skip malformed lines.

    Tags every emitted command with the configured `stream_id` so the
    downstream CoProcess can key both segs and cmds by the same field.
    """

    def __init__(self, stream_id: str):
        self._stream_id = stream_id

    def flat_map(self, line):
        parsed = parse_socket_line(line, self._stream_id)
        if parsed is not None:
            yield parsed
