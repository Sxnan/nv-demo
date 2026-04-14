#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verify RTMP output audio matches commentary_script via ASR."""

import argparse
import difflib
import json
import os
import subprocess
import sys
import tempfile

from dashscope.audio.asr import Recognition, RecognitionCallback, RecognitionResult


def record_audio(rtmp_url: str, duration: int, output_path: str) -> None:
    """Record audio from RTMP stream using ffmpeg."""
    cmd = [
        "ffmpeg", "-y",
        "-i", rtmp_url,
        "-t", str(duration),
        "-vn",                  # no video
        "-acodec", "pcm_s16le", # 16-bit PCM
        "-ar", "16000",         # 16kHz for ASR
        "-ac", "1",             # mono
        output_path,
    ]
    print(f"Recording {duration}s from {rtmp_url} ...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ffmpeg stderr:\n{result.stderr}", file=sys.stderr)
        raise RuntimeError(f"ffmpeg exited with code {result.returncode}")
    print(f"Audio saved to {output_path}")


def transcribe_audio(audio_path: str, api_key: str) -> str:
    """Transcribe a local audio file via Dashscope Recognition ASR.

    Uses synchronous call() which returns the full result directly.
    The callback is required by the constructor but the transcription
    comes from the return value, not the callback events.
    """
    print("Transcribing via Dashscope ASR ...")
    callback = RecognitionCallback()
    recognition = Recognition(
        model="paraformer-realtime-v2",
        callback=callback,
        format="wav",
        sample_rate=16000,
        api_key=api_key,
    )
    resp = recognition.call(audio_path)

    # Extract text from synchronous response
    if resp.status_code != 200:
        raise RuntimeError(f"ASR error: code={resp.status_code} msg={resp.message}")

    sentences = resp.output.get("sentence", []) if resp.output else []
    texts = [s["text"] for s in sentences if s.get("text")]
    return "".join(texts)


def load_commentary_scripts(jsonl_path: str) -> str:
    """Load and concatenate commentary_script from JSONL file, sorted by segment_start_ts."""
    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("commentary_script"):
                records.append(record)
    # Sort by segment_start_ts to match playback order
    records.sort(key=lambda r: r.get("segment_start_ts", ""))
    scripts = [r["commentary_script"] for r in records]
    print(f"Loaded commentary scripts ({len(scripts)} segments)")
    return "".join(scripts)


def compare_texts(asr_text: str, script_text: str, threshold: float) -> bool:
    """Compare ASR transcription with commentary scripts."""
    import re
    def normalize(t):
        return re.sub(r"\s+", "", t)

    asr_norm = normalize(asr_text)
    script_norm = normalize(script_text)

    ratio = difflib.SequenceMatcher(None, asr_norm, script_norm).ratio()

    print(f"\n=== Verification Result ===")
    print(f"Similarity: {ratio:.2f}")
    print(f"ASR text length: {len(asr_norm)} chars")
    print(f"Script text length: {len(script_norm)} chars")

    matcher = difflib.SequenceMatcher(None, asr_norm, script_norm)
    diffs = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            diffs.append(f"  {tag}: ASR[{i1}:{i2}]={asr_norm[i1:i2]!r}  Script[{j1}:{j2}]={script_norm[j1:j2]!r}")

    if diffs:
        print(f"\nDifferences (first 20):")
        for d in diffs[:20]:
            print(d)
        if len(diffs) > 20:
            print(f"  ... and {len(diffs) - 20} more")

    passed = ratio >= threshold
    print(f"\nResult: {'PASS' if passed else 'FAIL'} (threshold: {threshold:.2f})")
    return passed


def main():
    parser = argparse.ArgumentParser(description="Verify RTMP audio matches commentary scripts")
    parser.add_argument("--rtmp-url", required=True, help="RTMP stream URL")
    parser.add_argument("--duration", type=int, default=60, help="Recording duration in seconds (default: 60)")
    parser.add_argument("--commentary-log", default="output/commentary_log.jsonl", help="Path to commentary JSONL")
    parser.add_argument("--api-key", default=None, help="Dashscope API key (default: BAILIAN_APIKEY env)")
    parser.add_argument("--threshold", type=float, default=0.80, help="Similarity threshold (default: 0.80)")
    args = parser.parse_args()

    api_key = args.api_key or os.getenv("BAILIAN_APIKEY")
    if not api_key:
        print("Error: --api-key or BAILIAN_APIKEY env required", file=sys.stderr)
        sys.exit(1)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        audio_path = tmp.name

    try:
        record_audio(args.rtmp_url, args.duration, audio_path)
        asr_text = transcribe_audio(audio_path, api_key)
        script_text = load_commentary_scripts(args.commentary_log)
        passed = compare_texts(asr_text, script_text, args.threshold)
        sys.exit(0 if passed else 1)
    finally:
        if os.path.exists(audio_path):
            os.unlink(audio_path)


if __name__ == "__main__":
    main()
