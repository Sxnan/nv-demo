#!/usr/bin/env bash
# Replay a TSV command file into a TCP socket served by `nc -l <port>`.
#
# Usage:
#   # Terminal 1: start the listener BEFORE launching the Flink job
#   nc -l 9999 < /tmp/cmd_pipe &
#   mkfifo /tmp/cmd_pipe                              # one-time
#
#   # Terminal 2: launch the Flink job (it connects to 9999 as client)
#   NV_COMMAND_SOCKET=127.0.0.1:9999 python main.py
#
#   # Terminal 3: replay TSV with absolute offsets (after Flink connects)
#   ./cmd_socket_replay.sh examples/sample_commands.tsv > /tmp/cmd_pipe
#
# Each line is "<type>\t<text>" written at start_wall + offset_seconds.
# Lines starting with `#` and blank lines are skipped.
set -eu
TSV=${1:?usage: cmd_socket_replay.sh <tsv-path>}
START=$(date +%s)
while IFS=$'\t' read -r offset type text; do
  case "${offset:-#}" in
    \#*|"") continue ;;
  esac
  target=$(awk -v s="$START" -v o="$offset" 'BEGIN { print int(s + o) }')
  while [ "$(date +%s)" -lt "$target" ]; do
    sleep 0.2
  done
  printf "%s\t%s\n" "$type" "$text"
  printf "[replay] sent type=%s text=%s at +%ss\n" "$type" "$text" "$offset" >&2
done < "$TSV"
