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

import org.bytedeco.ffmpeg.global.avcodec;
import org.bytedeco.ffmpeg.global.avutil;
import org.bytedeco.javacv.FFmpegFrameGrabber;
import org.bytedeco.javacv.FFmpegFrameRecorder;
import org.bytedeco.javacv.FFmpegLogCallback;
import org.bytedeco.javacv.Frame;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.io.FileOutputStream;
import java.nio.file.Files;
import java.time.Instant;
import java.time.ZoneId;
import java.time.format.DateTimeFormatter;
import java.util.concurrent.TimeUnit;

/**
 * Sink function for RTMP streaming.
 *
 * <p>Accepts media blobs from upstream and pushes them to an RTMP server. The input RowData should
 * contain:
 *
 * <ul>
 *   <li>Field 0 (STRING): segment_id - Unique UUID of the segment
 *   <li>Field 1 (TIMESTAMP_LTZ(3)): segment_start_ts - Start timestamp of the segment
 *   <li>Field 2 (TIMESTAMP_LTZ(3)): segment_end_ts - End timestamp of the segment
 *   <li>Field 3 (BYTES): encoded_video_bytes - Media blob (video file with audio, e.g., MP4 with
 *       H.264 + AAC)
 * </ul>
 */
public class RtmpSinkFunction extends RichSinkFunction<RowData> {

    private static final long serialVersionUID = 1L;
    private static final Logger LOG = LoggerFactory.getLogger(RtmpSinkFunction.class);

    private final String url;
    private final int videoQuality;
    private final String videoPreset;
    private final int audioQuality;
    private final int maxReconnectAttempts;
    private final long reconnectDelayMs;
    private final boolean ffmpegDebug;

    // Global timestamp tracking (in microseconds) - single unified timeline
    private transient long globalPts = 0;

    // Recorder state
    private transient volatile FFmpegFrameRecorder recorder;
    private transient int currentWidth = -1;
    private transient int currentHeight = -1;
    private transient double currentFrameRate = 0;
    private transient int currentSampleRate = -1;
    private transient int currentChannels = -1;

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
        LOG.info("[RtmpSink] Opening RTMP sink with URL: {}", url);
    }

    // Field indices for the input schema
    private static final int FIELD_SEGMENT_ID = 0;
    private static final int FIELD_SEGMENT_START_TS = 1;
    private static final int FIELD_SEGMENT_END_TS = 2;
    private static final int FIELD_ENCODED_VIDEO_BYTES = 3;

    private static final DateTimeFormatter TIMESTAMP_FORMATTER =
            DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss.SSS").withZone(ZoneId.systemDefault());

    @Override
    public void invoke(RowData value, Context context) throws Exception {
        // Extract metadata fields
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

        // Format timestamps for logging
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

        File tempFile = File.createTempFile("rtmp_media_", ".mp4");
        try {
            try (FileOutputStream fos = new FileOutputStream(tempFile)) {
                fos.write(mediaBlob);
            }
            processClipWithRetry(tempFile, segmentId, startTsStr, endTsStr);
        } finally {
            Files.deleteIfExists(tempFile.toPath());
        }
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
                    closeRecorder();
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
        FFmpegFrameGrabber grabber = null;
        try {
            grabber = new FFmpegFrameGrabber(mediaFile);
            grabber.start();

            int width = grabber.getImageWidth();
            int height = grabber.getImageHeight();
            double frameRate = grabber.getVideoFrameRate();
            int sampleRate = grabber.getSampleRate();
            int channels = grabber.getAudioChannels();

            LOG.debug(
                    "[RtmpSink] Segment {} media info: {}x{} @ {} fps, audio: {} Hz, {} ch",
                    segmentId,
                    width,
                    height,
                    frameRate,
                    sampleRate,
                    channels);

            // Initialize or reinitialize recorder if parameters changed
            if (needsReinitialization(width, height, frameRate, sampleRate, channels)) {
                closeRecorder();
                updateParameters(width, height, frameRate, sampleRate, channels);
                initializeRecorder();
            }

            // Track first PTS in this clip for timestamp adjustment
            long firstPts = -1;
            long lastPts = 0;
            int videoFrames = 0;
            int audioFrames = 0;

            Frame frame;
            while ((frame = grabber.grab()) != null) {
                if (frame.image != null || frame.samples != null) {
                    // Both video and audio frames - use unified timestamp
                    long pts = frame.timestamp;
                    if (firstPts < 0) {
                        firstPts = pts;
                    }
                    // Adjust timestamp relative to global timeline
                    frame.timestamp = globalPts + (pts - firstPts);
                    lastPts = Math.max(lastPts, frame.timestamp);

                    synchronized (this) {
                        if (recorder != null) {
                            recorder.record(frame);
                        }
                    }

                    if (frame.image != null) {
                        videoFrames++;
                    } else {
                        audioFrames++;
                    }
                }
            }

            // Update global timestamp for next clip
            if (videoFrames > 0 || audioFrames > 0) {
                globalPts = lastPts + 1;
            }

            LOG.info(
                    "[RtmpSink] Streamed segment: id={}, time_range=[{} -> {}], video_frames={}, audio_frames={}, next_pts={}",
                    segmentId,
                    startTs,
                    endTs,
                    videoFrames,
                    audioFrames,
                    globalPts);

        } finally {
            if (grabber != null) {
                try {
                    grabber.stop();
                } catch (Exception e) {
                    LOG.debug("[RtmpSink] Error closing grabber: {}", e.getMessage());
                }
            }
        }
    }

    private boolean needsReinitialization(
            int width, int height, double frameRate, int sampleRate, int channels) {
        return recorder == null
                || width != currentWidth
                || height != currentHeight
                || Math.abs(frameRate - currentFrameRate) > 0.1
                || sampleRate != currentSampleRate
                || channels != currentChannels;
    }

    private void updateParameters(
            int width, int height, double frameRate, int sampleRate, int channels) {
        currentWidth = width;
        currentHeight = height;
        currentFrameRate = frameRate;
        currentSampleRate = sampleRate;
        currentChannels = channels;
    }

    private void initializeRecorder() throws Exception {
        LOG.info(
                "[RtmpSink] Initializing recorder: {}x{} @ {} fps, audio: {} Hz, {} ch",
                currentWidth,
                currentHeight,
                currentFrameRate,
                currentSampleRate,
                currentChannels);

        recorder = new FFmpegFrameRecorder(url, currentWidth, currentHeight, currentChannels);
        recorder.setFormat("flv");
        recorder.setVideoCodec(avcodec.AV_CODEC_ID_H264);
        recorder.setPixelFormat(avutil.AV_PIX_FMT_YUV420P);
        recorder.setFrameRate(currentFrameRate);

        // CRF quality-based encoding
        recorder.setVideoQuality(videoQuality);
        recorder.setVideoBitrate(0);
        recorder.setVideoOption("preset", videoPreset);
        recorder.setVideoOption("tune", "zerolatency");

        // Audio settings
        recorder.setAudioCodec(avcodec.AV_CODEC_ID_AAC);
        recorder.setSampleRate(currentSampleRate);
        recorder.setAudioQuality(audioQuality);

        // RTMP options
        recorder.setOption("flvflags", "no_duration_filesize");
        recorder.setOption("flush_packets", "1");

        recorder.start();
        LOG.info("[RtmpSink] Recorder started: {}", url);
    }

    private void closeRecorder() {
        if (recorder != null) {
            synchronized (this) {
                if (recorder != null) {
                    try {
                        recorder.stop();
                        recorder.close();
                    } catch (Exception e) {
                        LOG.debug("[RtmpSink] Error closing recorder: {}", e.getMessage());
                    }
                    recorder = null;
                }
            }
        }
    }

    @Override
    public void close() throws Exception {
        LOG.info("[RtmpSink] Closing RTMP sink");
        closeRecorder();
        LOG.info("[RtmpSink] RTMP sink closed");
    }
}
