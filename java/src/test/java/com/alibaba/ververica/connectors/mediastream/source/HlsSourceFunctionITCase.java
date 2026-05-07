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
import org.apache.flink.streaming.api.environment.StreamExecutionEnvironment;
import org.apache.flink.table.api.EnvironmentSettings;
import org.apache.flink.table.api.bridge.java.StreamTableEnvironment;
import org.apache.flink.test.junit5.MiniClusterExtension;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.RegisterExtension;

import static com.alibaba.ververica.connectors.mediastream.MediaStreamTableFactory.AUDIO_QUALITY;
import static com.alibaba.ververica.connectors.mediastream.MediaStreamTableFactory.VIDEO_PRESET;
import static com.alibaba.ververica.connectors.mediastream.MediaStreamTableFactory.VIDEO_QUALITY;
import static org.assertj.core.api.Assertions.assertThat;

/** Integration tests for {@link HlsSourceFunction} using MiniCluster. */
class HlsSourceFunctionITCase {

    @RegisterExtension
    static final MiniClusterExtension MINI_CLUSTER =
            new MiniClusterExtension(
                    new MiniClusterResourceConfiguration.Builder()
                            .setNumberTaskManagers(1)
                            .setNumberSlotsPerTaskManager(2)
                            .setRpcServiceSharing(RpcServiceSharing.DEDICATED)
                            .build());

    private StreamExecutionEnvironment env;
    private StreamTableEnvironment tEnv;

    @BeforeEach
    void setUp() {
        env = StreamExecutionEnvironment.getExecutionEnvironment();
        env.setParallelism(1);
        env.enableCheckpointing(1000L);
        env.setRestartStrategy(RestartStrategies.noRestart());
        tEnv =
                StreamTableEnvironment.create(
                        env, EnvironmentSettings.newInstance().inStreamingMode().build());
    }

    @Test
    void testSourceFunctionCreation() {
        String url = "http://localhost/hls/stream.m3u8";
        HlsSourceFunction sourceFunction =
                new HlsSourceFunction(
                        url,
                        java.time.Duration.ofSeconds(5),
                        java.time.Duration.ofSeconds(20),
                        false,
                        VIDEO_QUALITY.defaultValue(),
                        VIDEO_PRESET.defaultValue().getValue(),
                        AUDIO_QUALITY.defaultValue(),
                        null,
                        false);

        assertThat(sourceFunction).isNotNull();
    }

    @Test
    void testTableSourceCreation() {
        String url = "http://localhost/hls/stream.m3u8";
        HlsTableSource tableSource =
                new HlsTableSource(
                        url,
                        java.time.Duration.ofSeconds(5),
                        java.time.Duration.ofSeconds(20),
                        false,
                        18,
                        "medium",
                        2,
                        null,
                        false);

        assertThat(tableSource).isNotNull();
        assertThat(tableSource.copy()).isNotSameAs(tableSource);
    }

    @Test
    void testCreateTableWithMediaStreamConnector() {
        tEnv.executeSql(
                "CREATE TABLE hls_source (\n"
                        + "  segment_id       STRING,\n"
                        + "  segment_start_ts TIMESTAMP_LTZ(3),\n"
                        + "  segment_end_ts   TIMESTAMP_LTZ(3),\n"
                        + "  video_bytes      BYTES,\n"
                        + "  audio_bytes      BYTES\n"
                        + ") WITH (\n"
                        + "  'connector' = 'mediastream',\n"
                        + "  'source.url' = 'http://localhost/hls/test.m3u8',\n"
                        + "  'clip.duration' = '5s'\n"
                        + ")");

        assertThat(tEnv.listTables()).contains("hls_source");
    }

    @Test
    void testCreateTableWithDefaultClipDuration() {
        tEnv.executeSql(
                "CREATE TABLE hls_source_default (\n"
                        + "  segment_id       STRING,\n"
                        + "  segment_start_ts TIMESTAMP_LTZ(3),\n"
                        + "  segment_end_ts   TIMESTAMP_LTZ(3),\n"
                        + "  video_bytes      BYTES,\n"
                        + "  audio_bytes      BYTES\n"
                        + ") WITH (\n"
                        + "  'connector' = 'mediastream',\n"
                        + "  'source.url' = 'http://localhost/hls/test.m3u8'\n"
                        + ")");

        assertThat(tEnv.listTables()).contains("hls_source_default");
    }
}
