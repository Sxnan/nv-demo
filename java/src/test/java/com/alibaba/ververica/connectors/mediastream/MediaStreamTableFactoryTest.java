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

import org.junit.jupiter.api.Test;

import java.time.Duration;

import static org.assertj.core.api.Assertions.assertThat;

/** Test {@link MediaStreamTableFactory}. */
class MediaStreamTableFactoryTest {

    @Test
    void factoryIdentifier() {
        MediaStreamTableFactory factory = new MediaStreamTableFactory();
        assertThat(factory.factoryIdentifier()).isEqualTo("mediastream");
    }

    @Test
    void requiredOptions() {
        MediaStreamTableFactory factory = new MediaStreamTableFactory();
        assertThat(factory.requiredOptions()).isEmpty();
    }

    @Test
    void optionalOptions() {
        MediaStreamTableFactory factory = new MediaStreamTableFactory();
        assertThat(factory.optionalOptions())
                .hasSize(10)
                .containsExactlyInAnyOrder(
                        MediaStreamTableFactory.SOURCE_URL,
                        MediaStreamTableFactory.SINK_URL,
                        MediaStreamTableFactory.CLIP_DURATION,
                        MediaStreamTableFactory.VIDEO_QUALITY,
                        MediaStreamTableFactory.VIDEO_PRESET,
                        MediaStreamTableFactory.AUDIO_QUALITY,
                        MediaStreamTableFactory.MAX_RECONNECT_ATTEMPTS,
                        MediaStreamTableFactory.VIDEO_GOP_SIZE,
                        MediaStreamTableFactory.RECONNECT_DELAY,
                        MediaStreamTableFactory.FFMPEG_DEBUG);
    }

    @Test
    void sourceUrlOption() {
        assertThat(MediaStreamTableFactory.SOURCE_URL.key()).isEqualTo("source.url");
        assertThat(MediaStreamTableFactory.SOURCE_URL.hasDefaultValue()).isFalse();
    }

    @Test
    void sinkUrlOption() {
        assertThat(MediaStreamTableFactory.SINK_URL.key()).isEqualTo("sink.url");
        assertThat(MediaStreamTableFactory.SINK_URL.hasDefaultValue()).isFalse();
    }

    @Test
    void clipDurationOption() {
        assertThat(MediaStreamTableFactory.CLIP_DURATION.key()).isEqualTo("clip.duration");
        assertThat(MediaStreamTableFactory.CLIP_DURATION.hasDefaultValue()).isTrue();
        assertThat(MediaStreamTableFactory.CLIP_DURATION.defaultValue())
                .isEqualTo(Duration.ofSeconds(10));
    }
}
