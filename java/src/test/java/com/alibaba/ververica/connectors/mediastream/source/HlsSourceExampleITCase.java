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

import org.apache.flink.api.common.restartstrategy.RestartStrategies;
import org.apache.flink.runtime.minicluster.RpcServiceSharing;
import org.apache.flink.runtime.testutils.MiniClusterResourceConfiguration;
import org.apache.flink.streaming.api.datastream.DataStream;
import org.apache.flink.streaming.api.environment.StreamExecutionEnvironment;
import org.apache.flink.streaming.api.functions.sink.RichSinkFunction;
import org.apache.flink.table.api.Table;
import org.apache.flink.table.api.bridge.java.StreamTableEnvironment;
import org.apache.flink.test.junit5.MiniClusterExtension;
import org.apache.flink.types.Row;

import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.RegisterExtension;
import org.junit.jupiter.api.io.TempDir;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.file.Path;

/** Manual test for HLS Source connector. */
@Disabled("requires HLS server to run")
class HlsSourceExampleITCase {

    private static final Logger LOG = LoggerFactory.getLogger(HlsSourceExampleITCase.class);

    @RegisterExtension
    static final MiniClusterExtension MINI_CLUSTER =
            new MiniClusterExtension(
                    new MiniClusterResourceConfiguration.Builder()
                            .setNumberTaskManagers(1)
                            .setNumberSlotsPerTaskManager(1)
                            .setRpcServiceSharing(RpcServiceSharing.DEDICATED)
                            .build());

    @TempDir Path tempDir;

    @Test
    void testHlsSourceWithFileOutput() throws Exception {
        String hlsUrl = "http://localhost/hls/stream.m3u8";
        String clipDuration = System.getProperty("clip.duration", "10s");
        String outputDir = tempDir.toFile().getAbsolutePath();

        System.out.println("\n=== HLS Source Manual Test ===");
        System.out.println("HLS URL: " + hlsUrl);
        System.out.println("Clip duration: " + clipDuration);
        System.out.println("Output directory: " + outputDir);
        System.out.println("================================\n");

        final StreamExecutionEnvironment env = StreamExecutionEnvironment.getExecutionEnvironment();
        env.setParallelism(1);
        env.setRestartStrategy(RestartStrategies.noRestart());
        env.enableCheckpointing(5000L);

        final StreamTableEnvironment tableEnv = StreamTableEnvironment.create(env);

        tableEnv.executeSql(
                String.format(
                        "CREATE TABLE hls_source (\n"
                                + "  segment_id       STRING,\n"
                                + "  segment_start_ts TIMESTAMP_LTZ(3),\n"
                                + "  segment_end_ts   TIMESTAMP_LTZ(3),\n"
                                + "  video_bytes      BYTES,\n"
                                + "  audio_bytes      BYTES\n"
                                + ") WITH (\n"
                                + "  'connector' = 'mediastream',\n"
                                + "  'source.url' = '%s',\n"
                                + "  'clip.duration' = '%s',\n"
                                + "  'video.quality' = '0',\n"
                                + "  'audio.quality' = '0'\n"
                                + ")",
                        hlsUrl, clipDuration));

        Table sourceTable = tableEnv.from("hls_source");
        DataStream<Row> dataStream = tableEnv.toDataStream(sourceTable);
        dataStream.addSink(new FileBlobSink(outputDir));

        env.execute("HLS Source Manual Test");
    }

    static class FileBlobSink extends RichSinkFunction<Row> {
        private static final long serialVersionUID = 1L;
        private final String outputDir;
        private transient int clipCounter;

        FileBlobSink(String outputDir) {
            this.outputDir = outputDir;
        }

        @Override
        public void open(org.apache.flink.configuration.Configuration parameters) {
            clipCounter = 0;
            LOG.info("Output directory: {}", outputDir);

            openInFileManager(outputDir);
        }

        private void openInFileManager(String path) {
            String os = System.getProperty("os.name", "").toLowerCase();
            try {
                if (os.contains("mac")) {
                    new ProcessBuilder("open", path).start();
                    LOG.info("Opened output directory in Finder: {}", path);
                } else if (os.contains("win")) {
                    Runtime.getRuntime().exec("explorer " + path);
                    LOG.info("Opened output directory in Explorer: {}", path);
                } else if (os.contains("nix") || os.contains("nux")) {
                    Runtime.getRuntime().exec("xdg-open " + path);
                    LOG.info("Opened output directory in file manager: {}", path);
                }
            } catch (IOException e) {
                LOG.warn("Failed to open output directory in file manager", e);
            }
        }

        @Override
        public void invoke(Row value, Context context) throws Exception {
            clipCounter++;

            String segmentId = value.getFieldAs(0);
            java.time.Instant startTs = value.getFieldAs(1);
            java.time.Instant endTs = value.getFieldAs(2);
            byte[] videoBlob = value.getFieldAs(3);
            byte[] audioBlob = value.getFieldAs(4);

            // Create segment directory: 00001, 00002, ...
            String dirName = String.format("%05d", clipCounter);
            File segmentDir = new File(outputDir, dirName);
            segmentDir.mkdirs();

            // Write video_bytes
            if (videoBlob != null && videoBlob.length > 0) {
                writeBytes(new File(segmentDir, "video_bytes"), videoBlob);
                LOG.info("Written video_bytes: {} bytes", videoBlob.length);
            }

            // Write audio_bytes
            if (audioBlob != null && audioBlob.length > 0) {
                writeBytes(new File(segmentDir, "audio_bytes"), audioBlob);
                LOG.info("Written audio_bytes: {} bytes", audioBlob.length);
            }

            // Write segment_id
            writeText(new File(segmentDir, "segment_id"), segmentId != null ? segmentId : "");

            // Write segment_start_ts (ISO-8601 format)
            String startTsStr = startTs != null ? startTs.toString() : "";
            writeText(new File(segmentDir, "segment_start_ts"), startTsStr);

            // Write segment_end_ts (ISO-8601 format)
            String endTsStr = endTs != null ? endTs.toString() : "";
            writeText(new File(segmentDir, "segment_end_ts"), endTsStr);

            LOG.info("Saved segment {}: id={}, time={} - {}", dirName, segmentId, startTs, endTs);
        }

        private void writeBytes(File file, byte[] data) throws IOException {
            try (FileOutputStream fos = new FileOutputStream(file)) {
                fos.write(data);
            }
        }

        private void writeText(File file, String text) throws IOException {
            try (FileOutputStream fos = new FileOutputStream(file)) {
                fos.write(text.getBytes(java.nio.charset.StandardCharsets.UTF_8));
            }
        }
    }
}
