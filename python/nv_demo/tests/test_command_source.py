"""Unit tests for the socket-line parser used by the command source."""
from nv_demo.command_source import parse_socket_line


def test_parses_valid_question_line():
    row = parse_socket_line("question\t现在比分多少？", stream_id="match-A")
    assert row is not None
    assert row.stream_id == "match-A"
    assert row.type == "question"
    assert row.text == "现在比分多少？"


def test_parses_valid_style_line():
    row = parse_socket_line("style\t用更激情的语气", stream_id="match-A")
    assert row is not None
    assert row.stream_id == "match-A"
    assert row.type == "style"
    assert row.text == "用更激情的语气"


def test_text_with_embedded_tab_keeps_split_to_two_columns():
    row = parse_socket_line("question\tA\tB", stream_id="s")
    assert row is not None
    assert row.text == "A\tB"


def test_skips_blank_and_comment():
    assert parse_socket_line("", stream_id="s") is None
    assert parse_socket_line("   ", stream_id="s") is None
    assert parse_socket_line("# this is a comment", stream_id="s") is None


def test_rejects_missing_tab():
    assert parse_socket_line("questionhello", stream_id="s") is None


def test_rejects_unknown_type():
    assert parse_socket_line("foo\tbar", stream_id="s") is None


def test_strips_trailing_newline_and_cr():
    row = parse_socket_line("question\thi\r\n", stream_id="s")
    assert row is not None
    assert row.text == "hi"


def test_cmd_id_unique_across_calls():
    a = parse_socket_line("style\tA", stream_id="s")
    b = parse_socket_line("style\tB", stream_id="s")
    assert a is not None and b is not None
    assert a.cmd_id != b.cmd_id


def test_stream_id_threaded_through():
    row1 = parse_socket_line("style\tA", stream_id="match-A")
    row2 = parse_socket_line("style\tA", stream_id="match-B")
    assert row1.stream_id == "match-A"
    assert row2.stream_id == "match-B"
