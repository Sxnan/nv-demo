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

package com.alibaba.ververica.connectors.mediastream.source;

import org.apache.flink.streaming.api.functions.source.RichSourceFunction;
import org.apache.flink.table.data.GenericRowData;
import org.apache.flink.table.data.RowData;
import org.apache.flink.table.data.StringData;
import org.apache.flink.table.data.TimestampData;

import org.bytedeco.ffmpeg.global.avcodec;
import org.bytedeco.ffmpeg.global.avutil;
import org.bytedeco.javacv.FFmpegFrameGrabber;
import org.bytedeco.javacv.FFmpegFrameRecorder;
import org.bytedeco.javacv.FFmpegLogCallback;
import org.bytedeco.javacv.Frame;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.time.Duration;
import java.time.Instant;
import java.util.UUID;
import java.util.concurrent.TimeUnit;

/** Source function for HLS stream that reads and splits video into clips. */
public class HlsSourceFunction extends RichSourceFunction<RowData> {

    private static final long serialVersionUID = 1L;
    private static final Logger LOG = LoggerFactory.getLogger(HlsSourceFunction.class);

    private final String url;
    private final Duration clipDuration;
    private final int videoQuality;
    private final String videoPreset;
    private final int audioQuality;
    private final Integer videoGopSize;
    private final boolean ffmpegDebug;

    private volatile boolean isRunning = true;
    // Timestamp alignment: record wall time and timecode when first clip arrives
    private long firstClipWallTimeMillis = -1;
    private long firstClipTimecode = -1;

    public HlsSourceFunction(
            String url,
            Duration clipDuration,
            int videoQuality,
            String videoPreset,
            int audioQuality,
            Integer videoGopSize,
            boolean ffmpegDebug) {
        this.url = url;
        this.clipDuration = clipDuration;
        this.videoQuality = videoQuality;
        this.videoPreset = videoPreset;
        this.audioQuality = audioQuality;
        this.videoGopSize = videoGopSize;
        this.ffmpegDebug = ffmpegDebug;
    }

    @Override
    public void run(SourceContext<RowData> ctx) throws Exception {
        if (ffmpegDebug) {
            FFmpegLogCallback.set();
            LOG.info("FFmpeg debug logging enabled");
        }

        FFmpegFrameGrabber grabber = null;
        ClipCollector clipCollector = null;

        try {
            grabber = createGrabber();
            grabber.start();

            LOG.info("Started HLS grabber for URL: {}", url);

            clipCollector =
                    new ClipCollector(
                            grabber,
                            clipDuration,
                            videoQuality,
                            videoPreset,
                            audioQuality,
                            videoGopSize);

            Frame frame;
            long frameCount = 0;
            int clipCount = 0;
            while (isRunning && (frame = grabber.grab()) != null) {
                frameCount++;
                ClipData clipData = clipCollector.collect(frame);
                if (clipData != null) {
                    clipCount++;
                    // Initialize timestamp alignment on first clip
                    if (firstClipWallTimeMillis < 0) {
                        firstClipWallTimeMillis = Instant.now().toEpochMilli();
                        firstClipTimecode = clipData.endTimestamp;
                        LOG.info(
                                "First clip received, wall time: {}, timecode: {}",
                                firstClipWallTimeMillis,
                                firstClipTimecode);
                    }
                    RowData rowData = createRowData(clipData);
                    synchronized (ctx.getCheckpointLock()) {
                        ctx.collect(rowData);
                    }
                    LOG.info(
                            "[HlsSource] Collected clip {}: start={}, end={}, frames_so_far={}",
                            clipCount,
                            clipData.startTimestamp,
                            clipData.endTimestamp,
                            frameCount);
                }
            }

            // Log why the loop exited
            LOG.info(
                    "[HlsSource] Grab loop exited: isRunning={}, total_frames={}, total_clips={}, grabber.getLengthInFrames={}, grabber.getTimestamp={}",
                    isRunning,
                    frameCount,
                    clipCount,
                    grabber.getLengthInFrames(),
                    grabber.getTimestamp());

            // Collect any remaining data in the buffer
            ClipData finalClip = clipCollector.flush();
            if (finalClip != null) {
                RowData rowData = createRowData(finalClip);
                synchronized (ctx.getCheckpointLock()) {
                    ctx.collect(rowData);
                }
            }

        } catch (FFmpegFrameGrabber.Exception e) {
            if (isRunning) {
                LOG.error("Error reading from HLS stream: {}", url, e);
                throw e;
            }
        } finally {
            if (clipCollector != null) {
                clipCollector.close();
            }
            if (grabber != null) {
                try {
                    grabber.stop();
                } catch (Exception e) {
                    LOG.warn("Error closing grabber", e);
                }
            }
        }
    }

    private FFmpegFrameGrabber createGrabber() {
        FFmpegFrameGrabber grabber = new FFmpegFrameGrabber(url);
        grabber.setOption("allowed_extensions", "ALL");
        grabber.setOption("reconnect", "1");
        grabber.setOption("reconnect_streamed", "1");
        grabber.setOption("reconnect_delay_max", "5");
        grabber.setOption("timeout", String.valueOf(TimeUnit.SECONDS.toMicros(30)));
        return grabber;
    }

    /**
     * Creates RowData with the following schema:
     *
     * <pre>
     * segment_id       STRING,
     * segment_start_ts TIMESTAMP_LTZ(3),
     * segment_end_ts   TIMESTAMP_LTZ(3),
     * video_bytes      BYTES,
     * audio_bytes      BYTES
     * </pre>
     */
    private RowData createRowData(ClipData clipData) {
        GenericRowData row = new GenericRowData(5);
        // Deterministic UUID based on source URL + segment timecode
        String segmentKey = url + ":" + clipData.startTimestamp;
        String segmentId =
                UUID.nameUUIDFromBytes(segmentKey.getBytes(StandardCharsets.UTF_8)).toString();
        row.setField(0, StringData.fromString(segmentId));
        // Timestamp = first clip wall time + (current timecode - first clip timecode)
        long startTs = firstClipWallTimeMillis + (clipData.startTimestamp - firstClipTimecode);
        long endTs = firstClipWallTimeMillis + (clipData.endTimestamp - firstClipTimecode);
        row.setField(1, TimestampData.fromEpochMillis(startTs));
        row.setField(2, TimestampData.fromEpochMillis(endTs));
        row.setField(3, clipData.videoBlob);
        row.setField(4, clipData.audioBlob);
        return row;
    }

    @Override
    public void cancel() {
        isRunning = false;
    }

    /** Holds the collected clip data. */
    private static class ClipData {
        final byte[] videoBlob;
        final byte[] audioBlob;
        final long startTimestamp;
        final long endTimestamp;

        ClipData(byte[] videoBlob, byte[] audioBlob, long startTimestamp, long endTimestamp) {
            this.videoBlob = videoBlob;
            this.audioBlob = audioBlob;
            this.startTimestamp = startTimestamp;
            this.endTimestamp = endTimestamp;
        }
    }

    /** Collects frames and produces clips of the specified duration. */
    private static class ClipCollector implements AutoCloseable {

        private final FFmpegFrameGrabber grabber;
        private final long clipDurationMillis;

        // Separate recorders for video and audio to avoid re-encoding
        private FFmpegFrameRecorder videoRecorder;
        private FFmpegFrameRecorder audioRecorder;
        private File videoTempFile;
        private File audioTempFile;

        private long clipStartTime = -1;
        private long clipCurrentTime = 0;
        private double videoFrameRate;
        private int videoWidth;
        private int videoHeight;
        private int audioChannels;
        private int audioSampleRate;

        private boolean hasData = false;
        private boolean hasVideoFrame = false;
        private boolean hasAudioFrame = false;

        private final int videoQuality;
        private final String videoPreset;
        private final int audioQuality;
        private final Integer videoGopSize;

        ClipCollector(
                FFmpegFrameGrabber grabber,
                Duration clipDuration,
                int videoQuality,
                String videoPreset,
                int audioQuality,
                Integer videoGopSize) {
            this.grabber = grabber;
            this.clipDurationMillis = clipDuration.toMillis();
            this.videoQuality = videoQuality;
            this.videoPreset = videoPreset;
            this.audioQuality = audioQuality;
            this.videoGopSize = videoGopSize;
        }

        /** Collect a frame and return a ClipData if a clip is completed. */
        ClipData collect(Frame frame) throws IOException {
            if (frame == null) {
                return null;
            }

            // Initialize video recorder on first video frame
            if (clipStartTime < 0 && frame.image != null) {
                if (tryInitializeVideoRecorder()) {
                    // Use actual frame timestamp, not 0
                    clipStartTime = frame.timestamp >= 0 ? frame.timestamp : 0;
                    clipCurrentTime = clipStartTime;
                }
            }

            // Record video and audio to separate files to avoid re-encoding later
            if (frame.image != null && videoRecorder != null) {
                videoRecorder.record(frame);
                hasData = true;
                hasVideoFrame = true;
            }
            if (frame.samples != null) {
                // Initialize audio recorder lazily on first audio frame
                if (audioRecorder == null && audioChannels > 0) {
                    initializeAudioRecorder();
                }
                if (audioRecorder != null) {
                    audioRecorder.record(frame);
                    hasData = true;
                    hasAudioFrame = true;
                }
            }

            // Update current time based on frame timestamp
            if (frame.timestamp >= 0) {
                clipCurrentTime = frame.timestamp;
            }

            // Check if we've reached the clip duration
            if (clipStartTime >= 0
                    && clipCurrentTime - clipStartTime >= clipDurationMillis * 1000) {
                return completeClip();
            }

            return null;
        }

        /** Try to initialize video recorder. Returns true if successful. */
        private boolean tryInitializeVideoRecorder() throws IOException {
            videoWidth = grabber.getImageWidth();
            videoHeight = grabber.getImageHeight();
            videoFrameRate = grabber.getVideoFrameRate();
            audioChannels = grabber.getAudioChannels();
            audioSampleRate = grabber.getSampleRate();

            // Validate video parameters before creating recorder
            if (videoWidth <= 0 || videoHeight <= 0) {
                return false;
            }

            createVideoRecorder();
            return true;
        }

        private void createVideoRecorder() throws IOException {
            if (videoWidth <= 0 || videoHeight <= 0) {
                throw new IOException(
                        "Invalid video dimensions: " + videoWidth + "x" + videoHeight);
            }
            videoTempFile = File.createTempFile("video_", ".mp4");
            videoTempFile.deleteOnExit();
            videoRecorder = new FFmpegFrameRecorder(videoTempFile, videoWidth, videoHeight, 0);
            videoRecorder.setFormat("mp4");
            // Move moov metadata to the start
            videoRecorder.setOption("movflags", "faststart");
            videoRecorder.setVideoCodecName("libx264");
            videoRecorder.setPixelFormat(avutil.AV_PIX_FMT_YUV420P);
            videoRecorder.setFrameRate(videoFrameRate > 0 ? videoFrameRate : 25);
            // Use CRF for quality-based encoding (0=lossless, 23=default, 51=worst)
            videoRecorder.setVideoQuality(videoQuality);
            videoRecorder.setVideoBitrate(0); // Let CRF control bitrate
            videoRecorder.setVideoOption("preset", videoPreset);
            // Set color space to BT.709 to match input (HD video standard)
            videoRecorder.setVideoOption("colorspace", "bt709");
            videoRecorder.setVideoOption("color_primaries", "bt709");
            videoRecorder.setVideoOption("color_trc", "bt709");

            // Set Group-of-pictures size
            if (videoGopSize != null && videoGopSize > 0) {
                videoRecorder.setGopSize(videoGopSize);
            }
            videoRecorder.start();
        }

        private void initializeAudioRecorder() throws IOException {
            audioTempFile = File.createTempFile("audio_", ".aac");
            audioTempFile.deleteOnExit();
            audioRecorder = new FFmpegFrameRecorder(audioTempFile, 0, 0, audioChannels);
            audioRecorder.setFormat("adts"); // AAC format
            audioRecorder.setAudioCodec(avcodec.AV_CODEC_ID_AAC);
            audioRecorder.setSampleRate(audioSampleRate > 0 ? audioSampleRate : 44100);
            audioRecorder.setAudioQuality(audioQuality);
            audioRecorder.start();
        }

        private ClipData completeClip() throws IOException {
            if (!hasData) {
                resetForNextClip();
                return null;
            }

            // Stop recorders to finalize the clips
            if (videoRecorder != null) {
                videoRecorder.stop();
            }
            if (audioRecorder != null) {
                audioRecorder.stop();
            }

            long endTimestamp = clipCurrentTime;

            // Read video and audio blobs directly from temp files (no re-encoding)
            byte[] videoBlob = hasVideoFrame ? readTempFile(videoTempFile) : new byte[0];
            byte[] audioBlob = hasAudioFrame ? readTempFile(audioTempFile) : new byte[0];

            ClipData clipData =
                    new ClipData(
                            videoBlob,
                            audioBlob,
                            TimeUnit.MICROSECONDS.toMillis(clipStartTime),
                            TimeUnit.MICROSECONDS.toMillis(endTimestamp));

            // Reset for next clip
            resetForNextClip();

            return clipData;
        }

        private byte[] readTempFile(File file) throws IOException {
            if (file == null || !file.exists()) {
                return new byte[0];
            }
            byte[] result = Files.readAllBytes(file.toPath());
            if (!file.delete()) {
                LOG.warn("Failed to delete temp file: {}", file.getAbsolutePath());
            }
            return result;
        }

        private void resetForNextClip() throws IOException {
            // Close old recorders
            if (videoRecorder != null) {
                videoRecorder.close();
            }
            if (audioRecorder != null) {
                audioRecorder.close();
            }

            // Delete old temp files
            if (videoTempFile != null && videoTempFile.exists()) {
                if (!videoTempFile.delete()) {
                    LOG.warn(
                            "Failed to delete video temp file: {}",
                            videoTempFile.getAbsolutePath());
                }
            }
            if (audioTempFile != null && audioTempFile.exists()) {
                if (!audioTempFile.delete()) {
                    LOG.warn(
                            "Failed to delete audio temp file: {}",
                            audioTempFile.getAbsolutePath());
                }
            }

            // Reset state
            clipStartTime = clipCurrentTime;
            hasData = false;
            hasVideoFrame = false;
            hasAudioFrame = false;

            // Reset audio recorder to null - will be lazily initialized on first audio frame
            audioRecorder = null;
            audioTempFile = null;

            // Refresh video parameters from grabber in case they changed
            videoWidth = grabber.getImageWidth();
            videoHeight = grabber.getImageHeight();
            videoFrameRate = grabber.getVideoFrameRate();

            // Only create video recorder if parameters are valid
            // Otherwise, defer until we get valid frames
            if (videoWidth > 0 && videoHeight > 0) {
                videoRecorder = null;
                videoTempFile = null;
                createVideoRecorder();
            } else {
                // Reset clipStartTime to indicate we need to reinitialize
                clipStartTime = -1;
                videoRecorder = null;
                videoTempFile = null;
                LOG.warn(
                        "Video parameters not yet available ({}x{}), will retry on next frame",
                        videoWidth,
                        videoHeight);
            }
        }

        /** Flush any remaining buffered data as a final clip. */
        ClipData flush() throws IOException {
            if (clipStartTime < 0 || !hasData) {
                return null;
            }
            return completeClip();
        }

        @Override
        public void close() {
            try {
                if (videoRecorder != null) {
                    videoRecorder.close();
                }
                if (audioRecorder != null) {
                    audioRecorder.close();
                }
            } catch (Exception e) {
                // ignore
            }
            // Clean up temp files
            if (videoTempFile != null && videoTempFile.exists()) {
                if (!videoTempFile.delete()) {
                    LOG.warn(
                            "Failed to delete video temp file: {}",
                            videoTempFile.getAbsolutePath());
                }
            }
            if (audioTempFile != null && audioTempFile.exists()) {
                if (!audioTempFile.delete()) {
                    LOG.warn(
                            "Failed to delete audio temp file: {}",
                            audioTempFile.getAbsolutePath());
                }
            }
        }
    }
}
