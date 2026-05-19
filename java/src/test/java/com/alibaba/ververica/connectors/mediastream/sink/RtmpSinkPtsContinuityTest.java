/*
 * Regression test for cross-segment PTS continuation in RtmpSinkFunction.
 *
 * <p>Before fc28683 the sink decoded + re-encoded segments and the recorder assigned PTS itself.
 * The packet-remux rewrite made the sink responsible for stitching PTS across consecutive
 * segments, and the initial implementation used {@code lastDts + 1} independently per stream.
 *
 * <p>That rule is silently wrong: video and audio have different natural per-segment PTS
 * advances (e.g. 25 fps video = 9961 ms/seg in 1/1000 tb; AAC@24 kHz audio with 235 frames
 * = 9985 ms/seg). Per-stream independent continuation lets the gap accumulate ~24 ms per
 * segment — invisible at 3 segments (the old smoke-test default), painful at hundreds.
 *
 * <p>This test exercises the per-segment PTS-advance helper directly with realistic
 * production-shape inputs and asserts the two streams never drift apart over 200 segments.
 */
package com.alibaba.ververica.connectors.mediastream.sink;

import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;

class RtmpSinkPtsContinuityTest {

    /**
     * Production-shape per-segment values, all in 1/1000 (FLV) output time_base.
     *
     * <p>Source video: 25 fps h264 → 250 frames of duration 40 ms each. Last frame's DTS (rebased
     * to 0 at segment start) = 249 * 40 = 9960; its duration = 40, so the natural "next available
     * video PTS within this segment" = 9960 + 40 = 10000.
     *
     * <p>Source audio: AAC @ 24 kHz mono, 1024 samples/frame → ~42.667 ms per frame. The mux UDF
     * produces a 10 000 ms PCM input; the AAC encoder yields 235 frames whose last DTS (rebased) is
     * round(234 * 1024 * 1000 / 24000) = 9984 with duration round(1024 * 1000 / 24000) = 43.
     * Natural "next available audio PTS within this segment" = 9984 + 43 = 10027.
     */
    private static final long VIDEO_LAST_DTS = 9960L;

    private static final long VIDEO_LAST_DUR = 40L;
    private static final long AUDIO_LAST_DTS = 9984L;
    private static final long AUDIO_LAST_DUR = 43L;

    /** A single segment must advance both streams to the same end-of-segment value. */
    @Test
    void snapsBothStreamsToSegmentEnd() {
        long[] next =
                RtmpSinkFunction.advanceGlobalPtsAfterSegment(
                        VIDEO_LAST_DTS,
                        VIDEO_LAST_DUR,
                        AUDIO_LAST_DTS,
                        AUDIO_LAST_DUR,
                        /* hasAudio */ true);

        assertThat(next[0])
                .as("video next global PTS")
                .isEqualTo(next[1])
                .as("audio next global PTS")
                .isEqualTo(
                        Math.max(VIDEO_LAST_DTS + VIDEO_LAST_DUR, AUDIO_LAST_DTS + AUDIO_LAST_DUR));
    }

    /**
     * Over 200 simulated segments — equivalent to ~33 minutes of 10 s segments — the cross-stream
     * PTS drift must stay at zero. The current bug (lastDts + 1, per-stream) produces +24 ms /
     * segment, hitting 4.8 s of audio-ahead-of-video by segment 200.
     */
    @Test
    void noDriftAcross200Segments() {
        long videoGlobal = 0L;
        long audioGlobal = 0L;
        for (int seg = 0; seg < 200; seg++) {
            long lastVdOut = videoGlobal + VIDEO_LAST_DTS;
            long lastAdOut = audioGlobal + AUDIO_LAST_DTS;
            long[] next =
                    RtmpSinkFunction.advanceGlobalPtsAfterSegment(
                            lastVdOut, VIDEO_LAST_DUR, lastAdOut, AUDIO_LAST_DUR, true);
            videoGlobal = next[0];
            audioGlobal = next[1];
        }

        assertThat(audioGlobal - videoGlobal).as("cross-stream drift after 200 segments").isZero();
    }

    /** Audio-less inputs must just snap to video's end-of-segment value. */
    @Test
    void handlesVideoOnlyInputs() {
        long[] next =
                RtmpSinkFunction.advanceGlobalPtsAfterSegment(
                        VIDEO_LAST_DTS, VIDEO_LAST_DUR, /* unused */ 0L, 0L, /* hasAudio */ false);

        assertThat(next[0]).isEqualTo(VIDEO_LAST_DTS + VIDEO_LAST_DUR);
        assertThat(next[1]).isEqualTo(VIDEO_LAST_DTS + VIDEO_LAST_DUR);
    }
}
