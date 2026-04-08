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

import org.apache.flink.api.common.restartstrategy.RestartStrategies;
import org.apache.flink.api.common.typeinfo.TypeInformation;
import org.apache.flink.runtime.minicluster.RpcServiceSharing;
import org.apache.flink.runtime.testutils.MiniClusterResourceConfiguration;
import org.apache.flink.streaming.api.datastream.DataStream;
import org.apache.flink.streaming.api.environment.StreamExecutionEnvironment;
import org.apache.flink.streaming.api.functions.source.RichSourceFunction;
import org.apache.flink.table.data.GenericRowData;
import org.apache.flink.table.data.RowData;
import org.apache.flink.table.data.StringData;
import org.apache.flink.table.data.TimestampData;
import org.apache.flink.test.junit5.MiniClusterExtension;

import org.bytedeco.javacv.FFmpegFrameGrabber;
import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.RegisterExtension;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.UUID;
import java.util.stream.Collectors;

/** Manual test for RTMP Sink connector. */
@Disabled("requires HLS server to run")
class RtmpSinkExampleITCase {

    @RegisterExtension
    static final MiniClusterExtension MINI_CLUSTER =
            new MiniClusterExtension(
                    new MiniClusterResourceConfiguration.Builder()
                            .setNumberTaskManagers(1)
                            .setNumberSlotsPerTaskManager(1)
                            .setRpcServiceSharing(RpcServiceSharing.DEDICATED)
                            .build());

    @Test
    void testRtmpSinkWithFileBlobSource() throws Exception {
        String videoDir = "src/test/resources/video-clips";
        String rtmpUrl = "rtmp://localhost:11039/live/stream";
        int repeatCount = -1; // -1 means infinite loop

        System.out.println("\n=== RTMP Sink Manual Test ===");
        System.out.println("Video directory: " + videoDir);
        System.out.println("RTMP URL: " + rtmpUrl);
        System.out.println("Repeat count: " + repeatCount + " (infinite)");
        System.out.println("================================\n");

        final StreamExecutionEnvironment env = StreamExecutionEnvironment.getExecutionEnvironment();
        env.setParallelism(1);
        env.setRestartStrategy(RestartStrategies.noRestart());

        DataStream<RowData> sourceStream =
                env.addSource(
                        new FileBlobSource(videoDir, repeatCount),
                        "File Blob Source",
                        TypeInformation.of(RowData.class));

        RtmpSinkFunction rtmpSink = new RtmpSinkFunction(rtmpUrl, 18, "medium", 2, 5, 1000L, false);

        sourceStream.addSink(rtmpSink);

        env.execute("RTMP Sink Manual Test");
    }

    static class FileBlobSource extends RichSourceFunction<RowData> {

        private static final long serialVersionUID = 1L;

        private final String videoDir;
        private final int repeatCount;
        private final boolean realtimePlayback;

        private volatile boolean isRunning = true;
        private transient List<File> videoFiles;
        private transient int fileIndex;
        private transient int currentRepeat;

        public FileBlobSource(String videoDir, int repeatCount) {
            this(videoDir, repeatCount, true);
        }

        public FileBlobSource(String videoDir, int repeatCount, boolean realtimePlayback) {
            this.videoDir = videoDir;
            this.repeatCount = repeatCount;
            this.realtimePlayback = realtimePlayback;
        }

        @Override
        public void open(org.apache.flink.configuration.Configuration parameters) throws Exception {
            File dir = new File(videoDir);
            if (!dir.exists() || !dir.isDirectory()) {
                throw new IOException(
                        "Video directory does not exist or is not a directory: " + videoDir);
            }

            File[] files =
                    dir.listFiles(
                            (d, name) ->
                                    name.toLowerCase().endsWith(".mp4")
                                            || name.toLowerCase().endsWith(".ts")
                                            || name.toLowerCase().endsWith(".mkv")
                                            || name.toLowerCase().endsWith(".flv"));

            if (files == null || files.length == 0) {
                throw new IOException("No video files found in directory: " + videoDir);
            }

            videoFiles =
                    Arrays.stream(files)
                            .sorted(Comparator.comparing(File::getName))
                            .collect(Collectors.toList());

            fileIndex = 0;
            currentRepeat = 0;

            System.out.println(
                    "[FileBlobSource] Found " + videoFiles.size() + " video files in " + videoDir);
            System.out.println("[FileBlobSource] Realtime playback: " + realtimePlayback);
            for (File f : videoFiles) {
                System.out.println(
                        "[FileBlobSource]   - " + f.getName() + " (" + f.length() + " bytes)");
            }
        }

        @Override
        public void run(SourceContext<RowData> ctx) throws Exception {
            while (isRunning) {
                if (repeatCount > 0 && currentRepeat >= repeatCount) {
                    break;
                }

                if (fileIndex >= videoFiles.size()) {
                    fileIndex = 0;
                    currentRepeat++;
                    if (repeatCount > 0 && currentRepeat >= repeatCount) {
                        break;
                    }
                    System.out.println(
                            "[FileBlobSource] Starting repeat iteration "
                                    + (currentRepeat + 1)
                                    + (repeatCount > 0 ? "/" + repeatCount : " (infinite)"));
                    continue;
                }

                File videoFile = videoFiles.get(fileIndex);
                System.out.println(
                        "[FileBlobSource] Processing file "
                                + videoFile.getName()
                                + " ("
                                + (fileIndex + 1)
                                + "/"
                                + videoFiles.size()
                                + ")");

                try {
                    long emissionTime = System.currentTimeMillis();

                    byte[] mediaBlob = Files.readAllBytes(videoFile.toPath());

                    long durationMs = getVideoDuration(videoFile);

                    // Generate segment metadata
                    String segmentId = UUID.randomUUID().toString();
                    long segmentStartTs = emissionTime;
                    long segmentEndTs = emissionTime + durationMs;

                    // Create row with 4 fields: segment_id, segment_start_ts, segment_end_ts,
                    // encoded_video_bytes
                    GenericRowData row = new GenericRowData(4);
                    row.setField(0, StringData.fromString(segmentId));
                    row.setField(1, TimestampData.fromEpochMillis(segmentStartTs));
                    row.setField(2, TimestampData.fromEpochMillis(segmentEndTs));
                    row.setField(3, mediaBlob);

                    synchronized (ctx.getCheckpointLock()) {
                        ctx.collect(row);
                    }

                    System.out.println(
                            "[FileBlobSource] Emitted segment: id="
                                    + segmentId
                                    + ", size="
                                    + mediaBlob.length
                                    + " bytes, duration: "
                                    + durationMs
                                    + " ms");

                    if (realtimePlayback && durationMs > 0) {
                        long nextEmissionTime = emissionTime + durationMs;
                        long waitMs = nextEmissionTime - System.currentTimeMillis();
                        if (waitMs > 0) {
                            Thread.sleep(waitMs);
                        }
                    }

                } catch (Exception e) {
                    System.out.println(
                            "[FileBlobSource] Error processing file: "
                                    + videoFile.getName()
                                    + " - "
                                    + e.getMessage());
                    e.printStackTrace();
                }

                fileIndex++;
            }

            System.out.println(
                    "[FileBlobSource] Completed. Total clips processed: "
                            + (repeatCount > 0 ? repeatCount * videoFiles.size() : "infinite"));
        }

        private long getVideoDuration(File videoFile) {
            FFmpegFrameGrabber grabber = null;
            try {
                grabber = new FFmpegFrameGrabber(videoFile);
                grabber.start();
                long durationMs = grabber.getLengthInTime() / 1000; // Convert microseconds to ms
                grabber.stop();
                return durationMs;
            } catch (Exception e) {
                System.out.println(
                        "[FileBlobSource] Could not get duration for "
                                + videoFile.getName()
                                + ": "
                                + e.getMessage());
                return 0;
            } finally {
                if (grabber != null) {
                    try {
                        grabber.close();
                    } catch (Exception ignored) {
                    }
                }
            }
        }

        @Override
        public void cancel() {
            System.out.println("[FileBlobSource] Cancelled");
            isRunning = false;
        }
    }
}
