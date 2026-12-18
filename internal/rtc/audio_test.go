package rtc

import (
	"bytes"
	"context"
	"os/exec"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/pion/rtp"
	"github.com/pion/webrtc/v4"
	"github.com/pion/webrtc/v4/pkg/media"
)

// validOpus20msPayload returns a syntactically valid 20ms stereo Opus SILK/CELT
// frame payload (TOC byte 0xFC = config 31, stereo, 1 frame; 20ms at 48kHz = 960 samples).
func validOpus20msPayload(size int) []byte {
	if size < 4 {
		size = 4
	}
	b := make([]byte, size)
	b[0] = 0xfc // CELT fullband 20ms stereo, code 0 (1 frame per packet)
	for i := 1; i < len(b); i++ {
		b[i] = byte(i * 7)
	}
	return b
}

func makeOpusRTP(seq uint16, ts uint32, payloadSize int) *rtp.Packet {
	return &rtp.Packet{
		Header: rtp.Header{
			Version:        2,
			PayloadType:    111,
			SequenceNumber: seq,
			Timestamp:      ts,
			SSRC:           0x12345678,
		},
		Payload: validOpus20msPayload(payloadSize),
	}
}

func TestAudioSegmenterSilenceAndSpeechWithLevelExt(t *testing.T) {
	// Regression test reproducing real Skydive Mac Studio trace:
	// Skydive sets voice_bit=true on 100% of packets, ambient room tone sits
	// around 51-60 dBov, and real speech peaks at 25-40 dBov.
	seg := newAudioSegmenter(AudioVADConfig{
		MinSpeechPackets:    3,
		MinUtterancePackets: 8,
		PreRollPackets:      5,
		SilenceHangover:     400 * time.Millisecond,
	})

	now := time.Date(2026, 12, 16, 6, 0, 0, 0, time.UTC)
	var seq uint16 = 1
	var ts uint32 = 960

	// 1. Ambient room noise (51-60 dBov with voice=true!) + muted 127 must NEVER trigger speech.
	for i := 0; i < 40; i++ {
		level := uint8(51 + (i % 10)) // 51..60 dBov
		if i%5 == 0 {
			level = 127
		}
		started, res, err := seg.Push(makeOpusRTP(seq, ts, 32), now, level, true, true)
		if err != nil || started || res != nil {
			t.Fatalf("ambient room pkt %d (level=%d, voice=true) triggered unexpectedly: started=%v res=%v err=%v", i, level, started, res, err)
		}
		seq++
		ts += 960
		now = now.Add(20 * time.Millisecond)
	}

	// 2. Brief 2-packet click (below MinSpeechPackets=3) must not start speech.
	for i := 0; i < 2; i++ {
		started, res, err := seg.Push(makeOpusRTP(seq, ts, 32), now, 22, true, true)
		if err != nil || started || res != nil {
			t.Fatalf("short click pkt %d triggered: started=%v res=%v err=%v", i, started, res, err)
		}
		seq++
		ts += 960
		now = now.Add(20 * time.Millisecond)
	}
	// Drop back to ambient noise to reset consecActive.
	seg.Push(makeOpusRTP(seq, ts, 32), now, 56, true, true)
	seq++
	ts += 960
	now = now.Add(20 * time.Millisecond)

	// 3. Sustained speech (15 packets = 300ms at 26..38 dBov) followed by ambient room tone (51..60 dBov, voice=true!).
	sawStart := false
	for i := 0; i < 15; i++ {
		started, res, err := seg.Push(makeOpusRTP(seq, ts, 48), now, uint8(26+(i%12)), true, true)
		if err != nil {
			t.Fatalf("speech pkt %d err: %v", i, err)
		}
		if started {
			sawStart = true
		}
		if res != nil {
			t.Fatalf("utterance closed prematurely at pkt %d", i)
		}
		seq++
		ts += 960
		now = now.Add(20 * time.Millisecond)
	}
	if !sawStart {
		t.Fatal("expected speech start transition")
	}

	var got *AudioSegmentResult
	for i := 0; i < 30; i++ {
		// Ambient room noise 51..60 dBov with voice=true must close the utterance cleanly!
		_, res, err := seg.Push(makeOpusRTP(seq, ts, 32), now, uint8(51+(i%10)), true, true)
		if err != nil {
			t.Fatalf("trailing silence err: %v", err)
		}
		if res != nil {
			got = res
			break
		}
		seq++
		ts += 960
		now = now.Add(20 * time.Millisecond)
	}
	if got == nil {
		t.Fatal("expected completed utterance after silence hangover")
	}
	if !bytes.HasPrefix(got.OggOpus, []byte("OggS")) {
		t.Fatalf("output missing OggS header: %x", got.OggOpus[:min(16, len(got.OggOpus))])
	}
	if !bytes.Contains(got.OggOpus, []byte("OpusHead")) || !bytes.Contains(got.OggOpus, []byte("OpusTags")) {
		t.Fatal("output missing OpusHead/OpusTags headers")
	}
	if got.Stats.ActivePackets < 15 {
		t.Fatalf("ActivePackets=%d, want >= 15", got.Stats.ActivePackets)
	}
	// Pre-roll (5) + remaining speech (12) + hangover packets (>= 20)
	if got.Stats.Packets <= 15 {
		t.Fatalf("expected pre-roll + speech + tail packets > 15, got %d", got.Stats.Packets)
	}
	if got.Stats.Reason != "silence" {
		t.Fatalf("Reason=%q, want silence", got.Stats.Reason)
	}

	// Verify ffmpeg can decode the produced Ogg Opus buffer cleanly if present.
	if ffmpeg := resolveFFmpegPath(""); ffmpeg != "" {
		cmd := exec.Command(ffmpeg, "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1")
		cmd.Stdin = bytes.NewReader(got.OggOpus)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("ffmpeg failed to decode Ogg Opus output: %v (%s)", err, string(out))
		}
		if len(out) == 0 {
			t.Fatal("ffmpeg decoded 0 PCM bytes from Ogg Opus output")
		}
	}
}

func TestAudioSegmenterWatchdogClosesWhenRTPStops(t *testing.T) {
	seg := newAudioSegmenter(AudioVADConfig{
		MinSpeechPackets:    3,
		MinUtterancePackets: 6,
		SilenceHangover:     300 * time.Millisecond,
	})

	now := time.Date(2026, 12, 16, 6, 0, 0, 0, time.UTC)
	for i := 0; i < 10; i++ {
		_, _, err := seg.Push(makeOpusRTP(uint16(i+1), uint32((i+1)*960), 40), now, 25, true, true)
		if err != nil {
			t.Fatalf("Push: %v", err)
		}
		now = now.Add(20 * time.Millisecond)
	}
	// No more packets arrive; advance clock past SilenceHangover.
	res, err := seg.CheckSilence(now.Add(100 * time.Millisecond))
	if err != nil || res != nil {
		t.Fatalf("CheckSilence fired too early: res=%v err=%v", res, err)
	}
	res, err = seg.CheckSilence(now.Add(400 * time.Millisecond))
	if err != nil {
		t.Fatalf("CheckSilence err: %v", err)
	}
	if res == nil || len(res.OggOpus) == 0 {
		t.Fatal("expected watchdog CheckSilence to finalize utterance")
	}
}

func TestAudioSegmenterResetOnAudioClear(t *testing.T) {
	seg := newAudioSegmenter(AudioVADConfig{
		MinSpeechPackets:    2,
		MinUtterancePackets: 4,
		SilenceHangover:     200 * time.Millisecond,
	})
	now := time.Now()
	for i := 0; i < 8; i++ {
		seg.Push(makeOpusRTP(uint16(i+1), uint32((i+1)*960), 40), now, 20, true, true)
		now = now.Add(20 * time.Millisecond)
	}
	seg.Reset()
	res, err := seg.Flush(now.Add(time.Second))
	if err != nil || res != nil {
		t.Fatalf("expected Reset to discard utterance, got res=%v err=%v", res, err)
	}
}

func TestPeerNegotiatesAudioSendRecvAndReceivesUtterance(t *testing.T) {
	// Build a client PeerConnection matching Skydive's offer: Opus + H264 + DC + ssrc-audio-level.
	me := &webrtc.MediaEngine{}
	if err := me.RegisterDefaultCodecs(); err != nil {
		t.Fatalf("RegisterDefaultCodecs: %v", err)
	}
	if err := me.RegisterHeaderExtension(webrtc.RTPHeaderExtensionCapability{URI: AudioLevelURI}, webrtc.RTPCodecTypeAudio); err != nil {
		t.Fatalf("RegisterHeaderExtension audio-level: %v", err)
	}
	var se webrtc.SettingEngine
	se.SetIncludeLoopbackCandidate(true)
	api := webrtc.NewAPI(webrtc.WithMediaEngine(me), webrtc.WithSettingEngine(se))

	clientPC, err := api.NewPeerConnection(webrtc.Configuration{
		BundlePolicy:  webrtc.BundlePolicyMaxBundle,
		RTCPMuxPolicy: webrtc.RTCPMuxPolicyRequire,
	})
	if err != nil {
		t.Fatalf("client PC: %v", err)
	}
	defer clientPC.Close()

	audioTrack, err := webrtc.NewTrackLocalStaticSample(
		webrtc.RTPCodecCapability{MimeType: webrtc.MimeTypeOpus, ClockRate: 48000, Channels: 2},
		"audio", "skydive-mic",
	)
	if err != nil {
		t.Fatalf("audioTrack: %v", err)
	}
	if _, err := clientPC.AddTrack(audioTrack); err != nil {
		t.Fatalf("AddTrack audio: %v", err)
	}
	videoTrack, err := webrtc.NewTrackLocalStaticSample(
		webrtc.RTPCodecCapability{MimeType: webrtc.MimeTypeH264, ClockRate: 90000},
		"video", "skydive-vid",
	)
	if err != nil {
		t.Fatalf("videoTrack: %v", err)
	}
	if _, err := clientPC.AddTrack(videoTrack); err != nil {
		t.Fatalf("AddTrack video: %v", err)
	}

	negotiated := true
	id := uint16(0)
	if _, err := clientPC.CreateDataChannel("", &webrtc.DataChannelInit{Negotiated: &negotiated, ID: &id}); err != nil {
		t.Fatalf("DC: %v", err)
	}

	offer, err := clientPC.CreateOffer(nil)
	if err != nil {
		t.Fatalf("CreateOffer: %v", err)
	}
	gather := webrtc.GatheringCompletePromise(clientPC)
	if err := clientPC.SetLocalDescription(offer); err != nil {
		t.Fatalf("SetLocalDescription: %v", err)
	}
	<-gather

	uttCh := make(chan []byte, 1)
	var once sync.Once
	peer, answerSDP, err := NewAnswerPeer(context.Background(), clientPC.LocalDescription().SDP, Config{
		IncludeLoopbackICE: true,
		AudioVAD: AudioVADConfig{
			MinSpeechPackets:    3,
			MinUtterancePackets: 6,
			PreRollPackets:      4,
			SilenceHangover:     250 * time.Millisecond,
		},
	}, Callbacks{
		OnAudioUtterance: func(ogg []byte, _ time.Duration, _ AudioUtteranceStats) {
			once.Do(func() { uttCh <- ogg })
		},
	})
	if err != nil {
		t.Fatalf("NewAnswerPeer: %v", err)
	}
	defer peer.Close()

	// Verify SDP answer has exactly 1 m=audio (sendrecv + ssrc-audio-level) and 1 m=video (recvonly).
	if strings.Count(answerSDP, "m=audio ") != 1 {
		t.Fatalf("expected 1 m=audio section in answer SDP, got %d", strings.Count(answerSDP, "m=audio "))
	}
	if !strings.Contains(answerSDP, AudioLevelURI) {
		t.Fatalf("answer SDP missing %s", AudioLevelURI)
	}
	// Check audio section has a=sendrecv while video section stays a=recvonly.
	audioIdx := strings.Index(answerSDP, "m=audio ")
	videoIdx := strings.Index(answerSDP, "m=video ")
	if audioIdx < 0 || videoIdx < 0 || videoIdx <= audioIdx {
		t.Fatalf("unexpected m-line ordering in answer SDP")
	}
	audioSection := answerSDP[audioIdx:videoIdx]
	videoSection := answerSDP[videoIdx:]
	if !strings.Contains(audioSection, "a=sendrecv") {
		t.Fatalf("m=audio section not sendrecv:\n%s", audioSection)
	}
	if !strings.Contains(videoSection, "a=recvonly") {
		t.Fatalf("m=video section not recvonly:\n%s", videoSection)
	}

	if err := clientPC.SetRemoteDescription(webrtc.SessionDescription{Type: webrtc.SDPTypeAnswer, SDP: answerSDP}); err != nil {
		t.Fatalf("client SetRemoteDescription: %v", err)
	}

	connected := make(chan struct{})
	clientPC.OnConnectionStateChange(func(s webrtc.PeerConnectionState) {
		if s == webrtc.PeerConnectionStateConnected {
			select {
			case <-connected:
			default:
				close(connected)
			}
		}
	})
	select {
	case <-connected:
	case <-time.After(5 * time.Second):
		t.Fatal("WebRTC peer did not connect")
	}

	// Stream 12 Opus speech packets (fallback payload-size VAD since WriteSample
	// does not populate ssrc-audio-level), then stop so the silence watchdog fires.
	for i := 0; i < 12; i++ {
		if err := audioTrack.WriteSample(media.Sample{
			Data:     validOpus20msPayload(48),
			Duration: 20 * time.Millisecond,
		}); err != nil {
			t.Fatalf("WriteSample: %v", err)
		}
		time.Sleep(15 * time.Millisecond)
	}

	select {
	case ogg := <-uttCh:
		if !bytes.HasPrefix(ogg, []byte("OggS")) {
			t.Fatalf("utterance is not OggS: %x", ogg[:min(16, len(ogg))])
		}
	case <-time.After(4 * time.Second):
		t.Fatal("timed out waiting for OnAudioUtterance")
	}
}

// TestAudioSegmenterEndsUtteranceOverLoudMusicBed reproduces the real wire
// trace (L1160-L1355) where speakers/room ambient sits at 26..37 dBov while
// close-mic voice peaks at 7..15 dBov. Previously noiseFloor stayed frozen at
// 60 dBov and the utterance hung forever until the user closed Skydive.
func TestAudioSegmenterEndsUtteranceOverLoudMusicBed(t *testing.T) {
	seg := newAudioSegmenter(AudioVADConfig{})
	t0 := time.Date(2026, 12, 16, 22, 12, 28, 0, time.UTC)
	seq := uint16(1)
	ts := uint32(960)
	var emitted *AudioSegmentResult

	push := func(level uint8, step int) {
		pkt := makeOpusRTP(seq, ts, 60)
		seq++
		ts += 960
		_, res, err := seg.Push(pkt, t0.Add(time.Duration(step)*20*time.Millisecond), level, true, true)
		if err != nil {
			t.Fatalf("Push step %d: %v", step, err)
		}
		if res != nil {
			emitted = res
		}
	}

	// 1.5s of voice (7..15 dBov peaks mixed with 22..26 dBov syllable dips).
	for i := 0; i < 75; i++ {
		lvl := uint8(10 + (i % 6))
		if i%5 == 0 {
			lvl = 24
		}
		push(lvl, i)
	}
	// Trailing loud music/fan bed (26..36 dBov) — must close cleanly within ~1s!
	closedAtStep := -1
	for i := 75; i < 160; i++ {
		lvl := uint8(26 + (i % 10))
		push(lvl, i)
		if emitted != nil && closedAtStep == -1 {
			closedAtStep = i
			break
		}
	}
	if emitted == nil {
		t.Fatalf("utterance never closed over 26..36 dBov music bed (VAD stuck open!)")
	}
	if emitted.Stats.Reason != "ambient_dropoff" {
		t.Fatalf("got reason=%q, want ambient_dropoff", emitted.Stats.Reason)
	}
	if closedAtStep > 120 {
		t.Fatalf("utterance took too long to close: closedAtStep=%d (want <=120)", closedAtStep)
	}

	// Immediately after closing, continued 26..36 dBov music bed must NOT re-trigger speech!
	for i := closedAtStep + 1; i < closedAtStep+80; i++ {
		pkt := makeOpusRTP(seq, ts, 60)
		seq++
		ts += 960
		started, res, err := seg.Push(pkt, t0.Add(time.Duration(i)*20*time.Millisecond), uint8(26+(i%10)), true, true)
		if err != nil {
			t.Fatalf("post-close Push: %v", err)
		}
		if started || res != nil {
			t.Fatalf("music bed falsely re-triggered speech at step %d (started=%v res=%v)", i, started, res != nil)
		}
	}
}
