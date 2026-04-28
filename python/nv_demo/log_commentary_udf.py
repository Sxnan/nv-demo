# -*- coding: utf-8 -*-
"""Side-effect UDF that logs commentary_script to a JSONL file."""

import json
import os
import pyflink.dataframe as pf
from pyflink.table.udf import ScalarFunction


class _LogCommentaryUDF(ScalarFunction):
    """Logs segment_id + commentary_script to JSONL, returns commentary_script unchanged."""

    def __init__(self, log_path: str):
        self._log_path = log_path
        self._file = None

    def open(self, function_context):
        os.makedirs(os.path.dirname(self._log_path) or ".", exist_ok=True)
        self._file = open(self._log_path, "a", encoding="utf-8")

    def eval(self, segment_id, segment_start_ts, commentary_script):
        if self._file and commentary_script:
            record = json.dumps(
                {
                    "segment_id": segment_id,
                    "segment_start_ts": segment_start_ts,
                    "commentary_script": commentary_script,
                },
                ensure_ascii=False,
            )
            self._file.write(record + "\n")
            self._file.flush()
        return commentary_script

    def close(self):
        if self._file:
            self._file.close()


def create_log_commentary_udf(log_path: str):
    return pf.udf(_LogCommentaryUDF(log_path), return_dtype=pf.DataType.string())
