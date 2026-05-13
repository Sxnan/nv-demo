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

import org.apache.flink.table.connector.ChangelogMode;
import org.apache.flink.table.connector.source.DynamicTableSource;
import org.apache.flink.table.connector.source.ScanTableSource;
import org.apache.flink.table.connector.source.SourceFunctionProvider;

import java.time.Duration;

/** HLS dynamic table source. */
public class HlsTableSource implements ScanTableSource {

    private final String url;
    private final Duration clipDuration;
    private final Duration grabNullTolerance;
    private final boolean autoRecover;
    private final int m3u8HoldCounters;
    private final Duration readTimeout;
    private final int videoQuality;
    private final String videoPreset;
    private final int audioQuality;
    private final Integer videoGopSize;
    private final boolean ffmpegDebug;

    public HlsTableSource(
            String url,
            Duration clipDuration,
            Duration grabNullTolerance,
            boolean autoRecover,
            int m3u8HoldCounters,
            Duration readTimeout,
            int videoQuality,
            String videoPreset,
            int audioQuality,
            Integer videoGopSize,
            boolean ffmpegDebug) {
        this.url = url;
        this.clipDuration = clipDuration;
        this.grabNullTolerance = grabNullTolerance;
        this.autoRecover = autoRecover;
        this.m3u8HoldCounters = m3u8HoldCounters;
        this.readTimeout = readTimeout;
        this.videoQuality = videoQuality;
        this.videoPreset = videoPreset;
        this.audioQuality = audioQuality;
        this.videoGopSize = videoGopSize;
        this.ffmpegDebug = ffmpegDebug;
    }

    @Override
    public ChangelogMode getChangelogMode() {
        return ChangelogMode.insertOnly();
    }

    @Override
    public ScanRuntimeProvider getScanRuntimeProvider(ScanContext scanContext) {
        return SourceFunctionProvider.of(
                new HlsSourceFunction(
                        url,
                        clipDuration,
                        grabNullTolerance,
                        autoRecover,
                        m3u8HoldCounters,
                        readTimeout,
                        videoQuality,
                        videoPreset,
                        audioQuality,
                        videoGopSize,
                        ffmpegDebug),
                false);
    }

    @Override
    public DynamicTableSource copy() {
        return new HlsTableSource(
                url,
                clipDuration,
                grabNullTolerance,
                autoRecover,
                m3u8HoldCounters,
                readTimeout,
                videoQuality,
                videoPreset,
                audioQuality,
                videoGopSize,
                ffmpegDebug);
    }

    @Override
    public String asSummaryString() {
        return "HLS Source";
    }
}
