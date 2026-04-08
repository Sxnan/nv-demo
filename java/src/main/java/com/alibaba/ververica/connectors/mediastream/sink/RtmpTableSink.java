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

import org.apache.flink.table.connector.ChangelogMode;
import org.apache.flink.table.connector.sink.DynamicTableSink;
import org.apache.flink.table.connector.sink.SinkFunctionProvider;

/** RTMP dynamic table sink. */
public class RtmpTableSink implements DynamicTableSink {

    private final String url;
    private final int videoQuality;
    private final String videoPreset;
    private final int audioQuality;
    private final int maxReconnectAttempts;
    private final long reconnectDelayMs;
    private final boolean ffmpegDebug;

    public RtmpTableSink(
            String url,
            int videoQuality,
            String videoPreset,
            int audioQuality,
            int maxReconnectAttempts,
            long reconnectDelayMs,
            boolean ffmpegDebug) {
        this.url = url;
        this.videoQuality = videoQuality;
        this.videoPreset = videoPreset;
        this.audioQuality = audioQuality;
        this.maxReconnectAttempts = maxReconnectAttempts;
        this.reconnectDelayMs = reconnectDelayMs;
        this.ffmpegDebug = ffmpegDebug;
    }

    @Override
    public ChangelogMode getChangelogMode(ChangelogMode requestedMode) {
        // RTMP sink only supports INSERT operations
        return ChangelogMode.insertOnly();
    }

    @Override
    public SinkRuntimeProvider getSinkRuntimeProvider(Context context) {
        return SinkFunctionProvider.of(
                new RtmpSinkFunction(
                        url,
                        videoQuality,
                        videoPreset,
                        audioQuality,
                        maxReconnectAttempts,
                        reconnectDelayMs,
                        ffmpegDebug));
    }

    @Override
    public DynamicTableSink copy() {
        return new RtmpTableSink(
                url,
                videoQuality,
                videoPreset,
                audioQuality,
                maxReconnectAttempts,
                reconnectDelayMs,
                ffmpegDebug);
    }

    @Override
    public String asSummaryString() {
        return "RTMP Sink";
    }
}
