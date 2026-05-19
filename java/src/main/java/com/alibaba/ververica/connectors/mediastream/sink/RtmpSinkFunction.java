/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.alibaba.ververica.connectors.mediastream.sink;

import org.apache.flink.streaming.api.functions.sink.RichSinkFunction;
import org.apache.flink.table.data.RowData;
import org.apache.flink.util.Preconditions;

import org.bytedeco.ffmpeg.avcodec.AVCodecParameters;
import org.bytedeco.ffmpeg.avcodec.AVPacket;
import org.bytedeco.ffmpeg.avformat.AVFormatContext;
import org.bytedeco.ffmpeg.avformat.AVIOContext;
import org.bytedeco.ffmpeg.avformat.AVStream;
import org.bytedeco.ffmpeg.avutil.AVDictionary;
import org.bytedeco.ffmpeg.avutil.AVRational;
import org.bytedeco.ffmpeg.global.avcodec;
import org.bytedeco.ffmpeg.global.avformat;
import org.bytedeco.ffmpeg.global.avutil;
import org.bytedeco.javacpp.PointerPointer;
import org.bytedeco.javacv.FFmpegLogCallback;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.time.Instant;
import java.time.ZoneId;
import java.time.format.DateTimeFormatter;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.TimeUnit;

/**
 * Sink function for RTMP streaming — packet-remux implementation.
 *
 * <p>Reads upstream mp4 blobs and forwards each AVPacket to RTMP/FLV without re-decoding or
 * re-encoding. Uses native libavformat directly (bytedeco), NOT JavaCV's
 * FFmpegFrameGrabber/FFmpegFrameRecorder wrappers, because those wrappers serialize on a
 * synchronized(FFmpegFrameGrabber.class) static lock during start()/release(), which dead-locks
 * against the HLS source (also using FFmpegFrameGrabber) when source's avformat_open_input blocks
 * for tens of seconds on a slow HLS reload.
 *
 * <p>IMPORTANT: input mp4 audio MUST be FLV-compatible (e.g. AAC). FLV does NOT support pcm_s16le;
 * if mux outputs raw PCM, avformat_write_header here will fail with ENOSYS. The mux UDF re-encodes
 * PCM → AAC before muxing for this reason.
 *
 * <p>RowData schema:
 *
 * <ul>
 *   <li>0 STRING: segment_id (UUID)
 *   <li>1 TIMESTAMP_LTZ(3): segment_start_ts
 *   <li>2 TIMESTAMP_LTZ(3): segment_end_ts
 *   <li>3 BYTES: encoded mp4 (H.264 + AAC)
 * </ul>
 */
public class RtmpSinkFunction extends RichSinkFunction<RowData> {

    private static final long serialVersionUID = 1L;
    private static final Logger LOG = LoggerFactory.getLogger(RtmpSinkFunction.class);

    private final String url;
    // Encoding-related params kept for ctor compat with RtmpTableSink — packet remux
    // doesn't re-encode, so these are unused now.
    @SuppressWarnings("unused")
    private final int videoQuality;

    @SuppressWarnings("unused")
    private final String videoPreset;

    @SuppressWarnings("unused")
    private final int audioQuality;

    private final int maxReconnectAttempts;
    private final long reconnectDelayMs;
    private final boolean ffmpegDebug;

    // Persistent across segments (mirrors old recorder lifecycle).
    private transient AVFormatContext outFmt;
    private transient int outVideoIdx = -1;
    private transient int outAudioIdx = -1;

    // Global PTS offset per output stream (in OUTPUT time_base) — keeps consecutive segments
    // stitched onto a single continuous timeline.
    private transient long globalVideoPts;
    private transient long globalAudioPts;

    // Codec param fingerprint to detect when input changes between segments.
    private transient long currentVideoFp;
    private transient long currentAudioFp;

    // Real-time pacing — rate-based (not schedule-based).
    //
    // Each packet write is paced so that (wallclock_now - lastWriteWallclock)
    // >= (pkt.pts - lastWritePts) in microseconds. This enforces strict 1x
    // throughput against PTS rate without any catch-up bursts.
    //
    // Schedule-based pacing (anchor + (pts - anchorPts)) was tried first and
    // observed to produce catch-up bursts: when upstream pipeline lags by 5s,
    // schedule-based code computes sleepUs = -5s for every subsequent packet
    // and writes them at full speed until PTS catches up to the schedule.
    // Downstream nginx-rtmp then sees a burst of packets followed by paced
    // tail → HLS .ts files arrive at nginx in bursts → player buffer drains
    // → forced seek to live tail = "画面跳几秒".
    //
    // Rate-based pacing keeps inter-packet wallclock gap = PTS-delta whether
    // sink is on-schedule or behind. Falling behind upstream just accumulates
    // latency (carried forward indefinitely); rate stays 1x. Flink network
    // buffer + backpressure handle accumulated upstream surplus.
    //
    // ffmpeg analog: still uses the same `av_gettime` / `av_usleep` libavutil
    // primitives; difference is the schedule reference (last write, not first
    // write).
    private transient long lastWriteWallclockUs = -1L;
    private transient long lastWritePtsUs = Long.MIN_VALUE;

    // ─── Writer-thread infrastructure ──────────────────────────────────────
    //
    // Pacing (av_usleep) inside invoke() blocks the Flink task thread that
    // runs the whole chain ending at this sink. While paced, no upstream
    // record can be processed → backpressure propagates → entire pipeline
    // is dragged to sink's 1x rate, even though its natural rate may be
    // 1.04x. In practice we observed throughput drop to 0.979x and source
    // HLS segments at risk of cleanup.
    //
    // Decouple: invoke() now only validates + enqueues; a dedicated writer
    // thread dequeues and runs the existing demux + pace + RTMP write
    // pipeline. Flink data thread returns instantly so upstream runs at
    // natural rate; the bounded queue absorbs short-term upstream burst
    // (4 segments × ~6MB ≈ 24MB, ~40s of buffered content). When queue is
    // full, put() blocks → upstream backpressure resumes — bounded memory.
    private static final int DEFAULT_QUEUE_CAPACITY = 4;
    private static final String QUEUE_CAPACITY_ENV = "NV_SINK_QUEUE_CAPACITY";

    private transient BlockingQueue<SegmentItem> writerQueue;
    private transient Thread writerThread;
    private transient volatile Throwable writerFailure;

    /** Sentinel queue item that signals the writer thread to exit. */
    private static final SegmentItem POISON_PILL =
            new SegmentItem(null, null, null, null, null, 0L);

    /** Immutable record passed from {@link #invoke} to the writer thread. */
    private static final class SegmentItem {
        final String segmentId;
        final byte[] mediaBlob;
        final String startTsStr;
        final String endTsStr;
        final String segTag;
        final long sinkInMs;

        SegmentItem(
                String segmentId,
                byte[] mediaBlob,
                String startTsStr,
                String endTsStr,
                String segTag,
                long sinkInMs) {
            this.segmentId = segmentId;
            this.mediaBlob = mediaBlob;
            this.startTsStr = startTsStr;
            this.endTsStr = endTsStr;
            this.segTag = segTag;
            this.sinkInMs = sinkInMs;
        }

        boolean isPoison() {
            // POISON_PILL is the only instance with mediaBlob == null after
            // invoke()'s null-check (invoke skips empty/null blobs entirely).
            return mediaBlob == null;
        }
    }

    public RtmpSinkFunction(String url) {
        this(url, 18, "medium", 2, 5, 1000, false);
    }

    public RtmpSinkFunction(
            String url,
            int videoQuality,
            String videoPreset,
            int audioQuality,
            int maxReconnectAttempts,
            long reconnectDelayMs,
            boolean ffmpegDebug) {
        this.url = Preconditions.checkNotNull(url, "RTMP URL cannot be null");
        this.videoQuality = videoQuality;
        this.videoPreset = videoPreset;
        this.audioQuality = audioQuality;
        this.maxReconnectAttempts = maxReconnectAttempts;
        this.reconnectDelayMs = reconnectDelayMs;
        this.ffmpegDebug = ffmpegDebug;
    }

    @Override
    public void open(org.apache.flink.configuration.Configuration parameters) throws Exception {
        if (ffmpegDebug) {
            FFmpegLogCallback.set();
            LOG.info("FFmpeg debug logging enabled");
        }
        avformat.avformat_network_init();
        LOG.info("[RtmpSink] Opening RTMP sink with URL: {} (packet-remux mode)", url);

        // Start writer thread + bounded queue so pacing doesn't block the
        // Flink task thread. Capacity from env, default 4 segments.
        int capacity = DEFAULT_QUEUE_CAPACITY;
        String capEnv = System.getenv(QUEUE_CAPACITY_ENV);
        if (capEnv != null) {
            try {
                int parsed = Integer.parseInt(capEnv.trim());
                if (parsed > 0) {
                    capacity = parsed;
                }
            } catch (NumberFormatException nfe) {
                LOG.warn(
                        "[RtmpSink] invalid {}={}; falling back to default {}",
                        QUEUE_CAPACITY_ENV,
                        capEnv,
                        DEFAULT_QUEUE_CAPACITY);
            }
        }
        writerQueue = new ArrayBlockingQueue<>(capacity);
        writerFailure = null;
        writerThread = new Thread(this::writerLoop, "rtmp-sink-writer");
        writerThread.setDaemon(true);
        writerThread.start();
        LOG.info("[RtmpSink] writer thread started, queue capacity={}", capacity);
    }

    private static final int FIELD_SEGMENT_ID = 0;
    private static final int FIELD_SEGMENT_START_TS = 1;
    private static final int FIELD_SEGMENT_END_TS = 2;
    private static final int FIELD_ENCODED_VIDEO_BYTES = 3;

    private static final DateTimeFormatter TIMESTAMP_FORMATTER =
            DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss.SSS").withZone(ZoneId.systemDefault());

    @Override
    public void invoke(RowData value, Context context) throws Exception {
        // Surface any failure from the writer thread (e.g. unrecoverable
        // RTMP write error after all retries). Flink will restart this task.
        Throwable failure = writerFailure;
        if (failure != null) {
            throw new IOException(
                    "[RtmpSink] writer thread previously failed; failing this segment", failure);
        }

        String segmentId =
                value.isNullAt(FIELD_SEGMENT_ID)
                        ? null
                        : value.getString(FIELD_SEGMENT_ID).toString();
        Long segmentStartTs =
                value.isNullAt(FIELD_SEGMENT_START_TS)
                        ? null
                        : value.getTimestamp(FIELD_SEGMENT_START_TS, 3).getMillisecond();
        Long segmentEndTs =
                value.isNullAt(FIELD_SEGMENT_END_TS)
                        ? null
                        : value.getTimestamp(FIELD_SEGMENT_END_TS, 3).getMillisecond();
        byte[] mediaBlob =
                value.isNullAt(FIELD_ENCODED_VIDEO_BYTES)
                        ? null
                        : value.getBinary(FIELD_ENCODED_VIDEO_BYTES);

        if (mediaBlob == null || mediaBlob.length == 0) {
            LOG.debug("[RtmpSink] Received empty media blob, skipping. segment_id={}", segmentId);
            return;
        }

        String startTsStr =
                segmentStartTs != null
                        ? TIMESTAMP_FORMATTER.format(Instant.ofEpochMilli(segmentStartTs))
                        : "null";
        String endTsStr =
                segmentEndTs != null
                        ? TIMESTAMP_FORMATTER.format(Instant.ofEpochMilli(segmentEndTs))
                        : "null";

        LOG.info(
                "[RtmpSink] Processing segment: id={}, start_ts={}, end_ts={}, size={} bytes",
                segmentId,
                startTsStr,
                endTsStr,
                mediaBlob.length);

        String segTag =
                segmentId != null && segmentId.length() >= 8
                        ? segmentId.substring(0, 8)
                        : String.valueOf(segmentId);
        long sinkInMs = System.currentTimeMillis();
        LOG.info(
                "[timing] sink_in seg={}... started_at={}.{}",
                segTag,
                sinkInMs / 1000,
                String.format("%03d", sinkInMs % 1000));

        // Hand off to writer thread. put() blocks if queue is full → upstream
        // backpressure (intentional, bounded memory). Returns immediately
        // when there's room — Flink task thread is free to process next
        // record from upstream.
        SegmentItem item =
                new SegmentItem(segmentId, mediaBlob, startTsStr, endTsStr, segTag, sinkInMs);
        writerQueue.put(item);
    }

    /**
     * Main loop of the dedicated writer thread.
     *
     * <p>Dequeues {@link SegmentItem}s, runs the same demux + pace + RTMP write logic that used to
     * live inline in {@link #invoke}. Pacing's {@code av_usleep} blocks this thread only — Flink's
     * task thread is unaffected.
     */
    private void writerLoop() {
        try {
            while (true) {
                SegmentItem item = writerQueue.take();
                if (item.isPoison()) {
                    break;
                }
                writeOneSegment(item);
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            LOG.warn("[RtmpSink] writer thread interrupted; exiting");
        } catch (Throwable t) {
            writerFailure = t;
            LOG.error("[RtmpSink] writer thread failed; subsequent invoke() will fail-fast", t);
        } finally {
            LOG.info("[RtmpSink] writer thread exit");
        }
    }

    /**
     * Process one segment: write mp4 bytes to a temp file, then run packet remux + pacing + RTMP
     * write via {@link #processClipWithRetry}. Logs {@code sink_out} timing at completion.
     */
    private void writeOneSegment(SegmentItem item) throws Exception {
        File tempFile = File.createTempFile("rtmp_media_", ".mp4");
        boolean processedOk = false;
        try {
            try (FileOutputStream fos = new FileOutputStream(tempFile)) {
                fos.write(item.mediaBlob);
            }
            processClipWithRetry(tempFile, item.segmentId, item.startTsStr, item.endTsStr);
            processedOk = true;
        } finally {
            if (processedOk) {
                Files.deleteIfExists(tempFile.toPath());
            } else {
                Path keep = Paths.get("/tmp/last_failed_sink_seg.mp4");
                try {
                    Files.move(tempFile.toPath(), keep, StandardCopyOption.REPLACE_EXISTING);
                    LOG.warn("[RtmpSink] preserved failed segment mp4 at {}", keep);
                } catch (Exception copyErr) {
                    LOG.warn("[RtmpSink] failed to preserve failed mp4: {}", copyErr.getMessage());
                    Files.deleteIfExists(tempFile.toPath());
                }
            }
        }

        long sinkOutMs = System.currentTimeMillis();
        LOG.info(
                "[timing] sink_out seg={}... elapsed={}s finished_at={}.{}",
                item.segTag,
                String.format("%.2f", (sinkOutMs - item.sinkInMs) / 1000.0),
                sinkOutMs / 1000,
                String.format("%03d", sinkOutMs % 1000));
    }

    private void processClipWithRetry(
            File mediaFile, String segmentId, String startTs, String endTs) throws Exception {
        int attempt = 0;
        Exception lastException = null;

        while (attempt < maxReconnectAttempts) {
            try {
                processClip(mediaFile, segmentId, startTs, endTs);
                return;
            } catch (Exception e) {
                lastException = e;
                attempt++;
                LOG.warn(
                        "[RtmpSink] Error processing segment {} (attempt {}/{}): {}",
                        segmentId,
                        attempt,
                        maxReconnectAttempts,
                        e.getMessage());

                if (attempt < maxReconnectAttempts) {
                    long delay = reconnectDelayMs * (1L << (attempt - 1));
                    LOG.info("[RtmpSink] Reconnecting in {} ms...", delay);
                    closeOutput();
                    TimeUnit.MILLISECONDS.sleep(delay);
                }
            }
        }

        throw new RuntimeException(
                "Failed to process segment "
                        + segmentId
                        + " after "
                        + maxReconnectAttempts
                        + " attempts",
                lastException);
    }

    private void processClip(File mediaFile, String segmentId, String startTs, String endTs)
            throws Exception {
        AVFormatContext inFmt = null;
        AVPacket pkt = null;
        try {
            inFmt = new AVFormatContext(null);
            int rc =
                    avformat.avformat_open_input(
                            inFmt, mediaFile.getAbsolutePath(), null, (AVDictionary) null);
            if (rc < 0) {
                throw new IOException(
                        "avformat_open_input failed for " + mediaFile + ": " + ffErr(rc));
            }
            rc = avformat.avformat_find_stream_info(inFmt, (PointerPointer<?>) null);
            if (rc < 0) {
                throw new IOException("avformat_find_stream_info failed: " + ffErr(rc));
            }

            int inVideoIdx = -1;
            int inAudioIdx = -1;
            int nb = inFmt.nb_streams();
            for (int i = 0; i < nb; i++) {
                int t = inFmt.streams(i).codecpar().codec_type();
                if (t == avutil.AVMEDIA_TYPE_VIDEO && inVideoIdx < 0) {
                    inVideoIdx = i;
                } else if (t == avutil.AVMEDIA_TYPE_AUDIO && inAudioIdx < 0) {
                    inAudioIdx = i;
                }
            }
            if (inVideoIdx < 0) {
                throw new IOException("No video stream in segment mp4");
            }

            AVCodecParameters inVpar = inFmt.streams(inVideoIdx).codecpar();
            AVCodecParameters inApar =
                    inAudioIdx >= 0 ? inFmt.streams(inAudioIdx).codecpar() : null;
            LOG.info(
                    "[RtmpSink] seg={} input video codec_id={} ({}) {}x{} | audio codec_id={} ({}) sr={} ch={}",
                    segmentId,
                    inVpar.codec_id(),
                    avcodec.avcodec_get_name(inVpar.codec_id()).getString(),
                    inVpar.width(),
                    inVpar.height(),
                    inApar != null ? inApar.codec_id() : -1,
                    inApar != null
                            ? avcodec.avcodec_get_name(inApar.codec_id()).getString()
                            : "none",
                    inApar != null ? inApar.sample_rate() : 0,
                    inApar != null ? inApar.channels() : 0);
            long vFp = paramsFingerprint(inVpar);
            long aFp = inApar != null ? paramsFingerprint(inApar) : 0L;

            if (outFmt == null
                    || outFmt.isNull()
                    || vFp != currentVideoFp
                    || aFp != currentAudioFp) {
                if (outFmt != null) {
                    LOG.info(
                            "[RtmpSink] Codec params changed, reopening RTMP output. segment={}",
                            segmentId);
                }
                closeOutput();
                openOutput(inVpar, inApar);
                currentVideoFp = vFp;
                currentAudioFp = aFp;
            }

            pkt = avcodec.av_packet_alloc();
            if (pkt == null || pkt.isNull()) {
                throw new IOException("av_packet_alloc failed");
            }

            long firstVideoPts = avutil.AV_NOPTS_VALUE;
            long firstVideoDts = avutil.AV_NOPTS_VALUE;
            long firstAudioPts = avutil.AV_NOPTS_VALUE;
            long firstAudioDts = avutil.AV_NOPTS_VALUE;
            long lastVideoDtsOut = globalVideoPts;
            long lastAudioDtsOut = globalAudioPts;
            // Duration (in output time_base) of the packet that owns lastVideo/AudioDtsOut.
            // Tracked so the next-segment global PTS can advance by the actual last-frame
            // duration instead of an arbitrary +1, keeping audio and video continuation in
            // step. See advanceGlobalPtsAfterSegment + RtmpSinkPtsContinuityTest.
            long lastVideoDurOut = 0L;
            long lastAudioDurOut = 0L;
            int videoPkts = 0;
            int audioPkts = 0;

            while (avformat.av_read_frame(inFmt, pkt) >= 0) {
                int sIdx = pkt.stream_index();
                boolean isVideo = sIdx == inVideoIdx;
                boolean isAudio = inAudioIdx >= 0 && sIdx == inAudioIdx;
                if (!isVideo && !isAudio) {
                    avcodec.av_packet_unref(pkt);
                    continue;
                }

                AVStream inStream = inFmt.streams(sIdx);
                AVStream outStream = outFmt.streams(isVideo ? outVideoIdx : outAudioIdx);
                long globalOffset = isVideo ? globalVideoPts : globalAudioPts;

                if (isVideo) {
                    if (firstVideoPts == avutil.AV_NOPTS_VALUE
                            && pkt.pts() != avutil.AV_NOPTS_VALUE) {
                        firstVideoPts = pkt.pts();
                    }
                    if (firstVideoDts == avutil.AV_NOPTS_VALUE
                            && pkt.dts() != avutil.AV_NOPTS_VALUE) {
                        firstVideoDts = pkt.dts();
                    }
                } else {
                    if (firstAudioPts == avutil.AV_NOPTS_VALUE
                            && pkt.pts() != avutil.AV_NOPTS_VALUE) {
                        firstAudioPts = pkt.pts();
                    }
                    if (firstAudioDts == avutil.AV_NOPTS_VALUE
                            && pkt.dts() != avutil.AV_NOPTS_VALUE) {
                        firstAudioDts = pkt.dts();
                    }
                }
                long fPts = isVideo ? firstVideoPts : firstAudioPts;
                long fDts = isVideo ? firstVideoDts : firstAudioDts;

                if (pkt.pts() != avutil.AV_NOPTS_VALUE && fPts != avutil.AV_NOPTS_VALUE) {
                    pkt.pts(pkt.pts() - fPts);
                }
                if (pkt.dts() != avutil.AV_NOPTS_VALUE && fDts != avutil.AV_NOPTS_VALUE) {
                    pkt.dts(pkt.dts() - fDts);
                }

                avcodec.av_packet_rescale_ts(pkt, inStream.time_base(), outStream.time_base());

                if (pkt.pts() != avutil.AV_NOPTS_VALUE) {
                    pkt.pts(pkt.pts() + globalOffset);
                }
                if (pkt.dts() != avutil.AV_NOPTS_VALUE) {
                    pkt.dts(pkt.dts() + globalOffset);
                }
                pkt.pos(-1);
                pkt.stream_index(isVideo ? outVideoIdx : outAudioIdx);

                if (pkt.dts() != avutil.AV_NOPTS_VALUE) {
                    if (isVideo) {
                        if (pkt.dts() >= lastVideoDtsOut) {
                            lastVideoDtsOut = pkt.dts();
                            lastVideoDurOut = pkt.duration();
                        }
                    } else {
                        if (pkt.dts() >= lastAudioDtsOut) {
                            lastAudioDtsOut = pkt.dts();
                            lastAudioDurOut = pkt.duration();
                        }
                    }
                }

                // Rate-based pacing: enforce inter-packet wallclock gap >= PTS
                // gap. Audio and video share the same wallclock timeline
                // (each pkt's PTS converted via its own outStream.time_base to
                // microseconds). On the first packet, just anchor lastWrite;
                // on subsequent packets, sleep so this write is at least PTS-
                // delta wallclock later than the previous write. Backwards or
                // zero PTS-delta (audio interleaved before video for same
                // wallclock instant) → no sleep, write immediately.
                if (pkt.pts() != avutil.AV_NOPTS_VALUE) {
                    AVRational outTb = outStream.time_base();
                    long pktPtsUs = pkt.pts() * 1_000_000L * outTb.num() / outTb.den();
                    if (lastWriteWallclockUs >= 0 && pktPtsUs > lastWritePtsUs) {
                        long ptsDeltaUs = pktPtsUs - lastWritePtsUs;
                        long targetWallclockUs = lastWriteWallclockUs + ptsDeltaUs;
                        long sleepUs = targetWallclockUs - avutil.av_gettime();
                        // Skip sub-3ms sleeps: OS scheduling jitter > 1ms makes
                        // tiny sleeps inaccurate and CPU-wasteful.
                        if (sleepUs >= 3000L) {
                            avutil.av_usleep((int) Math.min(sleepUs, Integer.MAX_VALUE));
                        }
                    }
                    // Update lastWrite after potential sleep — use post-sleep
                    // wallclock so subsequent packets pace from actual write
                    // time (correctly accumulates delay when sink is late).
                    // Use max() on PTS to keep monotonic; an A/V reorder where
                    // pktPts < lastWritePts must NOT cause subsequent video
                    // packets to compute negative delta vs the reordered low PTS.
                    lastWriteWallclockUs = avutil.av_gettime();
                    if (pktPtsUs > lastWritePtsUs) {
                        lastWritePtsUs = pktPtsUs;
                    }
                }

                int wrc = avformat.av_interleaved_write_frame(outFmt, pkt);
                if (wrc < 0) {
                    throw new IOException("av_interleaved_write_frame failed: " + ffErr(wrc));
                }
                avcodec.av_packet_unref(pkt);

                if (isVideo) {
                    videoPkts++;
                } else {
                    audioPkts++;
                }
            }

            long[] nextGlobalPts =
                    advanceGlobalPtsAfterSegment(
                            lastVideoDtsOut,
                            lastVideoDurOut,
                            lastAudioDtsOut,
                            lastAudioDurOut,
                            outAudioIdx >= 0);
            globalVideoPts = nextGlobalPts[0];
            globalAudioPts = nextGlobalPts[1];

            LOG.info(
                    "[RtmpSink] Streamed segment: id={}, time_range=[{} -> {}],"
                            + " video_pkts={}, audio_pkts={}, next_video_pts={}",
                    segmentId,
                    startTs,
                    endTs,
                    videoPkts,
                    audioPkts,
                    globalVideoPts);
        } finally {
            if (pkt != null) {
                avcodec.av_packet_free(pkt);
            }
            if (inFmt != null && !inFmt.isNull()) {
                avformat.avformat_close_input(inFmt);
            }
        }
    }

    private void openOutput(AVCodecParameters inVpar, AVCodecParameters inApar) throws IOException {
        outFmt = new AVFormatContext(null);
        int rc = avformat.avformat_alloc_output_context2(outFmt, null, "flv", url);
        if (rc < 0 || outFmt.isNull()) {
            outFmt = null;
            throw new IOException("avformat_alloc_output_context2 failed: " + ffErr(rc));
        }

        AVStream outV = avformat.avformat_new_stream(outFmt, null);
        if (outV == null || outV.isNull()) {
            throw new IOException("avformat_new_stream (video) failed");
        }
        rc = avcodec.avcodec_parameters_copy(outV.codecpar(), inVpar);
        if (rc < 0) {
            throw new IOException("avcodec_parameters_copy (video) failed: " + ffErr(rc));
        }
        outV.codecpar().codec_tag(0);
        outVideoIdx = outV.index();

        if (inApar != null) {
            AVStream outA = avformat.avformat_new_stream(outFmt, null);
            if (outA == null || outA.isNull()) {
                throw new IOException("avformat_new_stream (audio) failed");
            }
            rc = avcodec.avcodec_parameters_copy(outA.codecpar(), inApar);
            if (rc < 0) {
                throw new IOException("avcodec_parameters_copy (audio) failed: " + ffErr(rc));
            }
            outA.codecpar().codec_tag(0);
            outAudioIdx = outA.index();
        } else {
            outAudioIdx = -1;
        }
        globalVideoPts = 0;
        globalAudioPts = 0;

        if ((outFmt.oformat().flags() & avformat.AVFMT_NOFILE) == 0) {
            AVIOContext pb = new AVIOContext(null);
            rc = avformat.avio_open(pb, url, avformat.AVIO_FLAG_WRITE);
            if (rc < 0) {
                throw new IOException("avio_open(" + url + ") failed: " + ffErr(rc));
            }
            outFmt.pb(pb);
        }

        AVDictionary opts = new AVDictionary(null);
        avutil.av_dict_set(opts, "flvflags", "no_duration_filesize", 0);
        rc = avformat.avformat_write_header(outFmt, opts);
        avutil.av_dict_free(opts);
        if (rc < 0) {
            throw new IOException("avformat_write_header failed: " + ffErr(rc));
        }

        LOG.info(
                "[RtmpSink] Native RTMP output opened: {} (v_idx={}, a_idx={})",
                url,
                outVideoIdx,
                outAudioIdx);
    }

    private void closeOutput() {
        if (outFmt == null || outFmt.isNull()) {
            outFmt = null;
            outVideoIdx = -1;
            outAudioIdx = -1;
            return;
        }
        try {
            avformat.av_write_trailer(outFmt);
        } catch (Throwable t) {
            LOG.debug("[RtmpSink] av_write_trailer error (ignored): {}", t.getMessage());
        }
        try {
            if ((outFmt.oformat().flags() & avformat.AVFMT_NOFILE) == 0
                    && outFmt.pb() != null
                    && !outFmt.pb().isNull()) {
                avformat.avio_closep(outFmt.pb());
            }
        } catch (Throwable t) {
            LOG.debug("[RtmpSink] avio_closep error (ignored): {}", t.getMessage());
        }
        try {
            avformat.avformat_free_context(outFmt);
        } catch (Throwable t) {
            LOG.debug("[RtmpSink] avformat_free_context error (ignored): {}", t.getMessage());
        }
        outFmt = null;
        outVideoIdx = -1;
        outAudioIdx = -1;
    }

    private static long paramsFingerprint(AVCodecParameters par) {
        long h = par.codec_id();
        h = h * 31 + par.width();
        h = h * 31 + par.height();
        h = h * 31 + par.sample_rate();
        h = h * 31 + par.format();
        return h;
    }

    /**
     * Compute the global PTS that both streams should advance to at a segment boundary.
     *
     * <p>The remux sink stitches consecutive segments onto one continuous output timeline. Each
     * stream's natural advance per segment is the last packet's DTS plus its duration. Updating the
     * two streams independently lets them drift apart whenever those advances differ — which they
     * almost always do, because video frame durations and AAC frame durations don't share a common
     * base in the FLV time_base (1/1000): 25 fps video advances 40 ms/frame exactly, while AAC@24
     * kHz advances 1024/24 ≈ 42.667 ms/frame and rounds to 43. Independently continuing gives
     * ~24–27 ms of audio-vs-video drift per segment that accumulates for the lifetime of the job.
     *
     * <p>Fix: at every segment boundary, snap both streams to the same point — the later of the two
     * stream ends. Both audio and video resume from that anchor, so the within-segment offset
     * re-zeroes each time and the long-run drift is bounded by a single segment's worth of
     * stream-pair asymmetry, not multiplied by segment count.
     *
     * <p>The {@code Math.max(1L, lastDurOut)} guard preserves the original strict-monotonic DTS
     * property when a demuxer leaves {@code pkt.duration()} unset.
     */
    static long[] advanceGlobalPtsAfterSegment(
            long lastVideoDtsOut,
            long lastVideoDurOut,
            long lastAudioDtsOut,
            long lastAudioDurOut,
            boolean hasAudio) {
        long videoEnd = lastVideoDtsOut + Math.max(1L, lastVideoDurOut);
        long segEnd = videoEnd;
        if (hasAudio) {
            long audioEnd = lastAudioDtsOut + Math.max(1L, lastAudioDurOut);
            segEnd = Math.max(videoEnd, audioEnd);
        }
        return new long[] {segEnd, segEnd};
    }

    private static String ffErr(int rc) {
        byte[] buf = new byte[256];
        avutil.av_strerror(rc, buf, buf.length);
        int len = 0;
        while (len < buf.length && buf[len] != 0) {
            len++;
        }
        return rc + " (" + new String(buf, 0, len) + ")";
    }

    @Override
    public void close() throws Exception {
        LOG.info("[RtmpSink] Closing RTMP sink");

        // Stop writer thread: drop queued segments (they're stale on cancel),
        // send poison pill, wait briefly. Don't wait long — Flink cancel paths
        // want timely shutdown. If the writer is mid-segment (paced), it will
        // finish that segment then exit on the poison pill.
        if (writerThread != null) {
            try {
                writerQueue.clear();
                writerQueue.put(POISON_PILL);
                writerThread.join(15_000);
                if (writerThread.isAlive()) {
                    LOG.warn("[RtmpSink] writer thread did not exit in 15s; interrupting");
                    writerThread.interrupt();
                    writerThread.join(3_000);
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                LOG.warn("[RtmpSink] interrupted while waiting for writer thread");
            }
        }

        closeOutput();
        LOG.info("[RtmpSink] RTMP sink closed");
    }
}
