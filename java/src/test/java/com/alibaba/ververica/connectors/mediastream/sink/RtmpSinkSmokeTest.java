/*
 * Smoke test for RtmpSinkFunction's packet-remux core path.
 *
 * <p>Mimics the production sink loop (avformat_open_input → av_read_frame → rebase PTS/DTS →
 * av_interleaved_write_frame) but writes to a local FLV file instead of an RTMP URL, so we can
 * ffprobe the output to verify continuity / packet count / duration.
 *
 * <p>Runs N iterations against the same input mp4, simulating N consecutive segments, to exercise
 * the cross-segment PTS stitching logic.
 *
 * <p>Usage: {@code java -cp ... RtmpSinkSmokeTest <input.mp4> <output.flv> <N>}
 */
package com.alibaba.ververica.connectors.mediastream.sink;

import org.bytedeco.ffmpeg.avcodec.AVCodecParameters;
import org.bytedeco.ffmpeg.avcodec.AVPacket;
import org.bytedeco.ffmpeg.avformat.AVFormatContext;
import org.bytedeco.ffmpeg.avformat.AVIOContext;
import org.bytedeco.ffmpeg.avformat.AVStream;
import org.bytedeco.ffmpeg.avutil.AVDictionary;
import org.bytedeco.ffmpeg.global.avcodec;
import org.bytedeco.ffmpeg.global.avformat;
import org.bytedeco.ffmpeg.global.avutil;

public class RtmpSinkSmokeTest {

    private static AVFormatContext outFmt;
    private static int outVideoIdx = -1;
    private static int outAudioIdx = -1;
    private static long globalVideoPts;
    private static long globalAudioPts;

    public static void main(String[] args) throws Exception {
        String in = args.length > 0 ? args[0] : "/tmp/test_seg.mp4";
        String out = args.length > 1 ? args[1] : "/tmp/test_out.flv";
        int n = args.length > 2 ? Integer.parseInt(args[2]) : 3;
        System.out.printf("[smoke] in=%s out=%s iterations=%d%n", in, out, n);

        avformat.avformat_network_init();
        for (int i = 0; i < n; i++) {
            long t0 = System.nanoTime();
            processClip(in, out, i);
            long ms = (System.nanoTime() - t0) / 1_000_000;
            System.out.printf(
                    "[smoke] iter=%d done in %dms; next_video_pts=%d next_audio_pts=%d%n",
                    i, ms, globalVideoPts, globalAudioPts);
        }
        closeOutput();
        System.out.println("[smoke] DONE — ffprobe " + out + " to verify");
    }

    private static void processClip(String mediaPath, String outUrl, int iter) throws Exception {
        AVFormatContext inFmt = new AVFormatContext(null);
        int rc = avformat.avformat_open_input(inFmt, mediaPath, null, (AVDictionary) null);
        if (rc < 0) {
            throw new RuntimeException("avformat_open_input failed: " + ffErr(rc));
        }
        try {
            rc =
                    avformat.avformat_find_stream_info(
                            inFmt, (org.bytedeco.javacpp.PointerPointer) null);
            if (rc < 0) {
                throw new RuntimeException("avformat_find_stream_info failed: " + ffErr(rc));
            }

            int inVideoIdx = -1;
            int inAudioIdx = -1;
            for (int i = 0; i < inFmt.nb_streams(); i++) {
                int t = inFmt.streams(i).codecpar().codec_type();
                if (t == avutil.AVMEDIA_TYPE_VIDEO && inVideoIdx < 0) {
                    inVideoIdx = i;
                } else if (t == avutil.AVMEDIA_TYPE_AUDIO && inAudioIdx < 0) {
                    inAudioIdx = i;
                }
            }
            if (inVideoIdx < 0) {
                throw new RuntimeException("no video stream");
            }

            AVCodecParameters inVpar = inFmt.streams(inVideoIdx).codecpar();
            AVCodecParameters inApar =
                    inAudioIdx >= 0 ? inFmt.streams(inAudioIdx).codecpar() : null;

            if (outFmt == null || outFmt.isNull()) {
                openOutput(outUrl, inVpar, inApar);
            }

            AVPacket pkt = avcodec.av_packet_alloc();
            long firstVp = avutil.AV_NOPTS_VALUE;
            long firstVd = avutil.AV_NOPTS_VALUE;
            long firstAp = avutil.AV_NOPTS_VALUE;
            long firstAd = avutil.AV_NOPTS_VALUE;
            long lastVdOut = globalVideoPts;
            long lastAdOut = globalAudioPts;
            long lastVdurOut = 0L;
            long lastAdurOut = 0L;
            int vPkts = 0;
            int aPkts = 0;

            while (avformat.av_read_frame(inFmt, pkt) >= 0) {
                int sIdx = pkt.stream_index();
                boolean isVideo = sIdx == inVideoIdx;
                boolean isAudio = inAudioIdx >= 0 && sIdx == inAudioIdx;
                if (!isVideo && !isAudio) {
                    avcodec.av_packet_unref(pkt);
                    continue;
                }
                AVStream inS = inFmt.streams(sIdx);
                AVStream outS = outFmt.streams(isVideo ? outVideoIdx : outAudioIdx);
                long offset = isVideo ? globalVideoPts : globalAudioPts;

                if (isVideo) {
                    if (firstVp == avutil.AV_NOPTS_VALUE && pkt.pts() != avutil.AV_NOPTS_VALUE) {
                        firstVp = pkt.pts();
                    }
                    if (firstVd == avutil.AV_NOPTS_VALUE && pkt.dts() != avutil.AV_NOPTS_VALUE) {
                        firstVd = pkt.dts();
                    }
                } else {
                    if (firstAp == avutil.AV_NOPTS_VALUE && pkt.pts() != avutil.AV_NOPTS_VALUE) {
                        firstAp = pkt.pts();
                    }
                    if (firstAd == avutil.AV_NOPTS_VALUE && pkt.dts() != avutil.AV_NOPTS_VALUE) {
                        firstAd = pkt.dts();
                    }
                }
                long fp = isVideo ? firstVp : firstAp;
                long fd = isVideo ? firstVd : firstAd;
                if (pkt.pts() != avutil.AV_NOPTS_VALUE && fp != avutil.AV_NOPTS_VALUE) {
                    pkt.pts(pkt.pts() - fp);
                }
                if (pkt.dts() != avutil.AV_NOPTS_VALUE && fd != avutil.AV_NOPTS_VALUE) {
                    pkt.dts(pkt.dts() - fd);
                }
                avcodec.av_packet_rescale_ts(pkt, inS.time_base(), outS.time_base());
                if (pkt.pts() != avutil.AV_NOPTS_VALUE) pkt.pts(pkt.pts() + offset);
                if (pkt.dts() != avutil.AV_NOPTS_VALUE) pkt.dts(pkt.dts() + offset);
                pkt.pos(-1);
                pkt.stream_index(isVideo ? outVideoIdx : outAudioIdx);

                if (pkt.dts() != avutil.AV_NOPTS_VALUE) {
                    if (isVideo) {
                        if (pkt.dts() >= lastVdOut) {
                            lastVdOut = pkt.dts();
                            lastVdurOut = pkt.duration();
                        }
                    } else {
                        if (pkt.dts() >= lastAdOut) {
                            lastAdOut = pkt.dts();
                            lastAdurOut = pkt.duration();
                        }
                    }
                }
                int wrc = avformat.av_interleaved_write_frame(outFmt, pkt);
                if (wrc < 0) {
                    throw new RuntimeException(
                            "av_interleaved_write_frame failed (iter " + iter + "): " + ffErr(wrc));
                }
                avcodec.av_packet_unref(pkt);
                if (isVideo) vPkts++;
                else aPkts++;
            }

            long[] next =
                    RtmpSinkFunction.advanceGlobalPtsAfterSegment(
                            lastVdOut, lastVdurOut, lastAdOut, lastAdurOut, outAudioIdx >= 0);
            globalVideoPts = next[0];
            globalAudioPts = next[1];
            System.out.printf("[smoke]   iter=%d v_pkts=%d a_pkts=%d%n", iter, vPkts, aPkts);
            avcodec.av_packet_free(pkt);
        } finally {
            avformat.avformat_close_input(inFmt);
        }
    }

    private static void openOutput(String url, AVCodecParameters inVpar, AVCodecParameters inApar)
            throws Exception {
        outFmt = new AVFormatContext(null);
        int rc = avformat.avformat_alloc_output_context2(outFmt, null, "flv", url);
        if (rc < 0 || outFmt.isNull()) {
            throw new RuntimeException("alloc_output_context2: " + ffErr(rc));
        }
        AVStream outV = avformat.avformat_new_stream(outFmt, null);
        rc = avcodec.avcodec_parameters_copy(outV.codecpar(), inVpar);
        if (rc < 0) throw new RuntimeException("copy v: " + ffErr(rc));
        outV.codecpar().codec_tag(0);
        outVideoIdx = outV.index();

        if (inApar != null) {
            AVStream outA = avformat.avformat_new_stream(outFmt, null);
            rc = avcodec.avcodec_parameters_copy(outA.codecpar(), inApar);
            if (rc < 0) throw new RuntimeException("copy a: " + ffErr(rc));
            outA.codecpar().codec_tag(0);
            outAudioIdx = outA.index();
        }
        globalVideoPts = 0;
        globalAudioPts = 0;

        if ((outFmt.oformat().flags() & avformat.AVFMT_NOFILE) == 0) {
            AVIOContext pb = new AVIOContext(null);
            rc = avformat.avio_open(pb, url, avformat.AVIO_FLAG_WRITE);
            if (rc < 0) throw new RuntimeException("avio_open " + url + ": " + ffErr(rc));
            outFmt.pb(pb);
        }
        AVDictionary opts = new AVDictionary(null);
        avutil.av_dict_set(opts, "flvflags", "no_duration_filesize", 0);
        rc = avformat.avformat_write_header(outFmt, opts);
        avutil.av_dict_free(opts);
        if (rc < 0) throw new RuntimeException("avformat_write_header: " + ffErr(rc));
        System.out.printf(
                "[smoke] output opened: %s (v_idx=%d, a_idx=%d)%n", url, outVideoIdx, outAudioIdx);
    }

    private static void closeOutput() {
        if (outFmt == null || outFmt.isNull()) return;
        avformat.av_write_trailer(outFmt);
        if ((outFmt.oformat().flags() & avformat.AVFMT_NOFILE) == 0 && outFmt.pb() != null) {
            avformat.avio_closep(outFmt.pb());
        }
        avformat.avformat_free_context(outFmt);
        outFmt = null;
    }

    private static String ffErr(int rc) {
        byte[] buf = new byte[256];
        avutil.av_strerror(rc, buf, buf.length);
        int len = 0;
        while (len < buf.length && buf[len] != 0) len++;
        return rc + " (" + new String(buf, 0, len) + ")";
    }
}
