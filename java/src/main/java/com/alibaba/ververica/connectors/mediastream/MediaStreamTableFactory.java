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

package com.alibaba.ververica.connectors.mediastream;

import org.apache.flink.configuration.ConfigOption;
import org.apache.flink.configuration.Configuration;
import org.apache.flink.table.factories.DynamicTableSinkFactory;
import org.apache.flink.table.factories.DynamicTableSourceFactory;

import com.alibaba.ververica.connectors.mediastream.sink.RtmpTableSink;
import com.alibaba.ververica.connectors.mediastream.source.HlsTableSource;

import java.time.Duration;
import java.util.HashSet;
import java.util.Set;

import static org.apache.flink.configuration.ConfigOptions.key;

/** Unified factory for HLS source and RTMP sink. */
public class MediaStreamTableFactory implements DynamicTableSourceFactory, DynamicTableSinkFactory {

    public static final String IDENTIFIER = "mediastream";

    // Source options
    public static final ConfigOption<String> SOURCE_URL =
            key("source.url")
                    .stringType()
                    .noDefaultValue()
                    .withDescription("HLS stream URL (m3u8 playlist URL).");

    public static final ConfigOption<Duration> CLIP_DURATION =
            key("clip.duration")
                    .durationType()
                    .defaultValue(Duration.ofSeconds(10))
                    .withDescription("Duration of each video clip.");

    // Advanced source tuning
    public static final ConfigOption<Duration> SOURCE_GRAB_NULL_TOLERANCE =
            key("source.grab-null-tolerance")
                    .durationType()
                    .defaultValue(Duration.ofSeconds(20))
                    .withDescription(
                            "Advanced. How long to keep retrying grab() with 1s sleeps when "
                                    + "FFmpeg returns a transient null frame (e.g. while waiting for "
                                    + "the next HLS segment to appear) before giving up and rebuilding "
                                    + "the grabber. Each rebuild resets the session anchor and creates "
                                    + "a discontinuity downstream, so this should be larger than the "
                                    + "longest expected EXT-X-TARGETDURATION of the source playlist.");

    public static final ConfigOption<Boolean> SOURCE_AUTO_RECOVER =
            key("source.auto-recover")
                    .booleanType()
                    .defaultValue(false)
                    .withDescription(
                            "Whether to auto-reconnect on transient grabber failures (FFmpeg "
                                    + "exception, null-grab tolerance exhausted) instead of failing "
                                    + "the source. When false, failures propagate so Flink failover "
                                    + "restarts the job.");

    public static final ConfigOption<Integer> SOURCE_M3U8_HOLD_COUNTERS =
            key("source.m3u8-hold-counters")
                    .intType()
                    .defaultValue(100000)
                    .withDescription(
                            "Advanced. Forwarded to FFmpeg HLS demuxer as `m3u8_hold_counters`: "
                                    + "max consecutive playlist reloads with no new segments before "
                                    + "the demuxer returns EOF. Higher = more patient (good for choppy "
                                    + "upstream); lower = fail-fast so autoRecover can rebuild the "
                                    + "grabber sooner. Default preserves the historical 100000 (essentially "
                                    + "never give up); typical sane range is 10-1000.");

    public static final ConfigOption<Duration> SOURCE_READ_TIMEOUT =
            key("source.read-timeout")
                    .durationType()
                    .defaultValue(Duration.ofSeconds(180))
                    .withDescription(
                            "Advanced. Forwarded to FFmpeg as the I/O `timeout` / `rw_timeout` for "
                                    + "the HLS reader: max time a single HTTP socket read may block "
                                    + "before failing. Default preserves the historical 180s. Lower "
                                    + "values (e.g. 30-60s) shorten recovery on truly stuck reads but "
                                    + "may spuriously fail slow-but-OK responses.");

    // Encoding options (shared by source and sink)
    public static final ConfigOption<Integer> VIDEO_QUALITY =
            key("video.quality")
                    .intType()
                    .defaultValue(18)
                    .withDescription(
                            "Video encoding quality (CRF value, lower = better quality, range 0-51, default 18).");

    public static final ConfigOption<VideoPreset> VIDEO_PRESET =
            key("video.preset")
                    .enumType(VideoPreset.class)
                    .defaultValue(VideoPreset.MEDIUM)
                    .withDescription(
                            "Video encoding preset (ultrafast, superfast, veryfast, faster, fast, medium, slow, slower, veryslow, default medium).");

    public static final ConfigOption<Integer> AUDIO_QUALITY =
            key("audio.quality")
                    .intType()
                    .defaultValue(2)
                    .withDescription(
                            "Audio encoding quality (lower = better quality, range 0-9, default 2).");

    public static final ConfigOption<Integer> VIDEO_GOP_SIZE =
            key("video.gop-size")
                    .intType()
                    .noDefaultValue()
                    .withDescription(
                            "Video GOP size (keyint). If set, enforces fixed I-frame interval with 'keyint=N:scenecut=0'. "
                                    + "If not set, the encoder automatically determines I-frame frequency based on scene changes.");

    // Sink options
    public static final ConfigOption<String> SINK_URL =
            key("sink.url")
                    .stringType()
                    .noDefaultValue()
                    .withDescription("RTMP server URL for streaming output.");

    public static final ConfigOption<Integer> MAX_RECONNECT_ATTEMPTS =
            key("sink.max-reconnect-attempts")
                    .intType()
                    .defaultValue(5)
                    .withDescription("Maximum number of reconnection attempts on failure.");

    public static final ConfigOption<Duration> RECONNECT_DELAY =
            key("sink.reconnect-delay")
                    .durationType()
                    .defaultValue(Duration.ofMillis(1000))
                    .withDescription("Initial delay between reconnection attempts.");

    // Debug options
    public static final ConfigOption<Boolean> FFMPEG_DEBUG =
            key("ffmpeg.debug")
                    .booleanType()
                    .defaultValue(false)
                    .withDescription("Enable FFmpeg debug logging for troubleshooting.");

    @Override
    public String factoryIdentifier() {
        return IDENTIFIER;
    }

    @Override
    public Set<ConfigOption<?>> requiredOptions() {
        return new HashSet<>();
    }

    @Override
    public Set<ConfigOption<?>> optionalOptions() {
        Set<ConfigOption<?>> options = new HashSet<>();
        options.add(SOURCE_URL);
        options.add(CLIP_DURATION);
        options.add(SOURCE_GRAB_NULL_TOLERANCE);
        options.add(SOURCE_AUTO_RECOVER);
        options.add(SOURCE_M3U8_HOLD_COUNTERS);
        options.add(SOURCE_READ_TIMEOUT);
        options.add(VIDEO_QUALITY);
        options.add(VIDEO_PRESET);
        options.add(AUDIO_QUALITY);
        options.add(VIDEO_GOP_SIZE);
        options.add(SINK_URL);
        options.add(MAX_RECONNECT_ATTEMPTS);
        options.add(RECONNECT_DELAY);
        options.add(FFMPEG_DEBUG);
        return options;
    }

    @Override
    public HlsTableSource createDynamicTableSource(Context context) {
        Configuration configuration = Configuration.fromMap(context.getCatalogTable().getOptions());
        String url = configuration.get(SOURCE_URL);
        if (url == null || url.isEmpty()) {
            throw new IllegalArgumentException("source.url is required for HLS source");
        }
        Duration clipDuration = configuration.get(CLIP_DURATION);
        Duration grabNullTolerance = configuration.get(SOURCE_GRAB_NULL_TOLERANCE);
        boolean autoRecover = configuration.get(SOURCE_AUTO_RECOVER);
        int m3u8HoldCounters = configuration.get(SOURCE_M3U8_HOLD_COUNTERS);
        Duration readTimeout = configuration.get(SOURCE_READ_TIMEOUT);
        int videoQuality = configuration.get(VIDEO_QUALITY);
        String videoPreset = configuration.get(VIDEO_PRESET).getValue();
        int audioQuality = configuration.get(AUDIO_QUALITY);
        Integer videoGopSize = configuration.get(VIDEO_GOP_SIZE);
        boolean ffmpegDebug = configuration.get(FFMPEG_DEBUG);

        validateEncodingParameters(videoQuality, audioQuality);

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
    public RtmpTableSink createDynamicTableSink(Context context) {
        Configuration configuration = Configuration.fromMap(context.getCatalogTable().getOptions());
        String url = configuration.get(SINK_URL);
        if (url == null || url.isEmpty()) {
            throw new IllegalArgumentException("sink.url is required for RTMP sink");
        }
        int videoQuality = configuration.get(VIDEO_QUALITY);
        String videoPreset = configuration.get(VIDEO_PRESET).getValue();
        int audioQuality = configuration.get(AUDIO_QUALITY);
        int maxReconnectAttempts = configuration.get(MAX_RECONNECT_ATTEMPTS);
        long reconnectDelayMs = configuration.get(RECONNECT_DELAY).toMillis();
        boolean ffmpegDebug = configuration.get(FFMPEG_DEBUG);

        validateEncodingParameters(videoQuality, audioQuality);

        return new RtmpTableSink(
                url,
                videoQuality,
                videoPreset,
                audioQuality,
                maxReconnectAttempts,
                reconnectDelayMs,
                ffmpegDebug);
    }

    private void validateEncodingParameters(int videoQuality, int audioQuality) {
        if (videoQuality < 0 || videoQuality > 51) {
            throw new IllegalArgumentException(
                    "video.quality must be between 0 and 51, got: " + videoQuality);
        }
        if (audioQuality < 0 || audioQuality > 9) {
            throw new IllegalArgumentException(
                    "audio.quality must be between 0 and 9, got: " + audioQuality);
        }
    }
}
