"""Unit tests for CommandMergeFunction.

The PyFlink runtime wires real ValueState/ListState in `open()`. We test the
pure logic by attaching fake state objects directly to a constructed instance,
mirroring the protocol the real Flink state would expose.
"""
from pyflink.common import Row

from nv_demo.commentary.command_merge import CommandMergeFunction


class FakeValueState:
    def __init__(self, initial=None):
        self._v = initial

    def value(self):
        return self._v

    def update(self, v):
        self._v = v


class FakeListState:
    def __init__(self):
        self._items = []

    def get(self):
        return iter(list(self._items))

    def add(self, v):
        self._items.append(v)

    def clear(self):
        self._items = []


def _make_fn():
    fn = CommandMergeFunction()
    fn._style = FakeValueState()
    fn._pending = FakeListState()
    return fn


def _segment(seg_id="s1", stream_id="match-A"):
    return Row(
        stream_id=stream_id,
        segment_id=seg_id,
        segment_start_ts="2026-04-30T10:00:00",
        segment_end_ts="2026-04-30T10:00:10",
        frame_descriptions="[]",
    )


def _command(type_, text, cmd_id="cmd1", stream_id="match-A"):
    return Row(stream_id=stream_id, cmd_id=cmd_id, cmd_proc_time=0, type=type_, text=text)


def test_question_accumulates_in_pending():
    fn = _make_fn()
    list(fn.process_element2(_command("question", "Q1"), ctx=None))
    list(fn.process_element2(_command("question", "Q2"), ctx=None))
    assert list(fn._pending.get()) == ["Q1", "Q2"]


def test_style_overwrites_previous():
    fn = _make_fn()
    list(fn.process_element2(_command("style", "S1"), ctx=None))
    list(fn.process_element2(_command("style", "S2"), ctx=None))
    assert fn._style.value() == "S2"


def test_command_does_not_emit():
    fn = _make_fn()
    out = list(fn.process_element2(_command("question", "Q1"), ctx=None))
    assert out == []


def test_segment_drains_pending_and_snapshots_style():
    fn = _make_fn()
    list(fn.process_element2(_command("question", "Q1"), ctx=None))
    list(fn.process_element2(_command("question", "Q2"), ctx=None))
    list(fn.process_element2(_command("style", "S1"), ctx=None))

    out = list(fn.process_element1(_segment("s1"), ctx=None))
    assert len(out) == 1
    row = out[0]
    assert row.stream_id == "match-A"
    assert row.segment_id == "s1"
    assert list(row.pending_questions) == ["Q1", "Q2"]
    assert row.style_state == "S1"
    # Pending cleared after drain
    assert list(fn._pending.get()) == []
    # Style persists
    assert fn._style.value() == "S1"


def test_style_persists_across_multiple_segments():
    fn = _make_fn()
    list(fn.process_element2(_command("style", "S1"), ctx=None))

    out1 = list(fn.process_element1(_segment("s1"), ctx=None))
    out2 = list(fn.process_element1(_segment("s2"), ctx=None))

    assert out1[0].style_state == "S1"
    assert out2[0].style_state == "S1"


def test_empty_state_emits_defaults():
    fn = _make_fn()
    out = list(fn.process_element1(_segment("s1"), ctx=None))
    assert list(out[0].pending_questions) == []
    assert out[0].style_state == ""


def test_segment_after_drain_starts_fresh_queue():
    fn = _make_fn()
    list(fn.process_element2(_command("question", "Q1"), ctx=None))
    list(fn.process_element1(_segment("s1"), ctx=None))
    # New question after drain
    list(fn.process_element2(_command("question", "Q2"), ctx=None))
    out = list(fn.process_element1(_segment("s2"), ctx=None))
    assert list(out[0].pending_questions) == ["Q2"]


def test_emitted_row_carries_stream_id_from_segment():
    fn = _make_fn()
    out = list(fn.process_element1(_segment("s1", stream_id="match-B"), ctx=None))
    assert out[0].stream_id == "match-B"
