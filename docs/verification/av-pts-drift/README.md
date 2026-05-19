# AV PTS Drift Verification (run_28 root-cause)

## Hypothesis under test

VVP long-run AV-sync drift is caused by per-stream independent `globalVideoPts`/`globalAudioPts`
continuation in `RtmpSinkFunction.java:615-617`:

```java
globalVideoPts = lastVideoDtsOut + 1;
globalAudioPts = lastAudioDtsOut + 1;   // line 617
```

The two streams have different natural per-segment PTS advance (video ~9961, audio ~9985 in 1/1000 tb)
so updating them independently lets the gap accumulate every segment.

## Method

The existing `RtmpSinkSmokeTest` already replicates the exact rebase + remux logic (lines 30-159).
We ran it against a synthetic 10s clip (250 video frames @ 25 fps + 235 AAC frames @ 24 kHz mono —
same shape as production segments) for 200 iterations, and compared three continuation strategies.

Input: `/tmp/av_drift_seg.mp4` (built via the `ffmpeg` command in `build_input.sh`).

## Result

| Strategy | Per-seg cross-stream drift | After 200 segs | Verdict |
| --- | --- | --- | --- |
| BROKEN — `lastDts + 1` (current code) | **24 ms** | 4800 ms | matches run_28 prod symptom |
| Naive — `lastDts + frame_duration` | **27 ms** | 5400 ms | worse — exposes AAC frame quantization (235 × 1024/24000 = 10027 ms per 10s segment) |
| **SNAP-TO-MAX — both = max(lastVdOut + vDur, lastAdOut + aDur)** | **0 ms** | **0 ms** | clean fix |

Per-iteration step is **exactly constant** in every strategy → drift is purely deterministic
algorithmic accumulation, not jitter / source noise. Hypothesis confirmed.

## Why naive `+frame_duration` is not enough

AAC at 24 kHz uses 1024 samples/frame ⇒ each frame is 1024/24000 ≈ 42.667 ms. A 10 s
segment encodes to 235 frames covering 10026.67 ms (the last ~27 ms is encoder padding silence).
So the audio stream's natural PTS advance per segment is 10027 ms, not 10000 ms.

If the two streams update independently, *any* `last + per-stream-frame-duration` rule will
diverge them by 27 ms/seg. The only correct rule is "advance both streams together to the same
segment-end value".

## Real prod cross-check (run_28)

- 174 segments observed; constant `next_video_pts` delta = 9961 ms/seg.
- Predicted drift = 174 × 24 ms ≈ **4.2 s** at end of run.
- Matches "long-running 音画不同步" symptom.

## Status

**Applied** in this branch:
- `RtmpSinkFunction.advanceGlobalPtsAfterSegment(...)` static helper added; old `+1` block
  in the streamSegment loop replaced with a call to it.
- Per-packet loop now tracks `lastVideoDurOut` / `lastAudioDurOut` alongside the DTS so the
  helper has the data it needs.
- `RtmpSinkSmokeTest` updated to call the same helper (no behavioral copy).
- New JUnit test `RtmpSinkPtsContinuityTest` (3 cases) asserts the helper:
  1. Snaps both streams to segment end (single segment)
  2. Holds drift = 0 across 200 simulated segments
  3. Handles video-only input

End-to-end smoke run after fix (100 segments × the same input clip):
```
[smoke] iter=0   next_video_pts=10000   next_audio_pts=10000
[smoke] iter=49  next_video_pts=500000  next_audio_pts=500000
[smoke] iter=99  next_video_pts=1000000 next_audio_pts=1000000
```
Output FLV: duration = 999.96 s, 25000 video pkts + 23500 audio pkts (= 100 × 250/235).

## Recommended fix in `RtmpSinkFunction.java`

```java
// Replace lines 615-618:
long segEnd = Math.max(
        lastVideoDtsOut + videoFrameDurOutTb,
        lastAudioDtsOut + audioFrameDurOutTb);
globalVideoPts = segEnd;
if (outAudioIdx >= 0) {
    globalAudioPts = segEnd;
}
```

Where `videoFrameDurOutTb` and `audioFrameDurOutTb` are computed once at `openOutput()`:
- video: `outStream.time_base.den / (outStream.time_base.num * fps)`
- audio: `1024 * outStream.time_base.den / (outStream.time_base.num * sample_rate)`

Or — equivalently and slightly more robust — track segment index and snap to
`(segIdx + 1) * segmentDurationMs` directly (avoids any per-frame rounding).

## Reproducing

The canonical regression coverage lives in `RtmpSinkPtsContinuityTest` (unit-level on the
helper) and in `RtmpSinkSmokeTest` (end-to-end through the actual remux loop). To reproduce
the drift trap on demand:

1. Build a 10 s prod-shape clip:
   ```
   ffmpeg -y -ss 0 -t 10 -i <source.mp4> \
     -vf "fps=25,scale=1280:720" -c:v libx264 -preset ultrafast \
     -ar 24000 -ac 1 -b:a 96k -c:a aac /tmp/seg.mp4
   ```
2. Run the smoke test: `java ... RtmpSinkSmokeTest /tmp/seg.mp4 /tmp/out.flv 200`
3. Per-iter log lines print `next_video_pts` and `next_audio_pts`; their diff must stay 0.
4. To re-observe the original `+1` bug, temporarily change
   `advanceGlobalPtsAfterSegment` to `return new long[]{lastVideoDtsOut + 1, lastAudioDtsOut + 1}` —
   diff grows by exactly 24 ms per iteration.
