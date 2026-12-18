package rtc

import (
	"bytes"
	"context"
	"encoding/json"
	"image/jpeg"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/pion/webrtc/v4"
	"github.com/pion/webrtc/v4/pkg/media"
)

// testFFmpeg returns the ffmpeg binary to use, or skips the test.
func testFFmpeg(t *testing.T) string {
	t.Helper()
	p := resolveFFmpegPath("")
	if p == "" {
		t.Skip("ffmpeg not available")
	}
	if _, err := os.Stat(p); err != nil {
		t.Skipf("ffmpeg not available: %v", err)
	}
	return p
}

// encodeTestH264 renders a single-frame Annex-B H.264 bitstream (SPS/PPS + IDR).
func encodeTestH264(t *testing.T, ffmpegPath, outPath string) []byte {
	t.Helper()

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	cmd := exec.CommandContext(ctx, ffmpegPath,
		"-hide_banner", "-loglevel", "error",
		"-f", "lavfi",
		"-i", "testsrc2=size=320x240:rate=1",
		"-frames:v", "1",
		"-c:v", "libx264",
		"-preset", "ultrafast",
		"-tune", "zerolatency",
		"-qp", "30",
		"-f", "h264",
		"-y", outPath,
	)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("ffmpeg h264 encode failed: %v: %s", err, stderr.String())
	}

	data, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read h264 fixture: %v", err)
	}
	if len(data) == 0 {
		t.Fatal("ffmpeg produced an empty h264 bitstream")
	}

	// Sanity: SPS (type 7) and IDR (type 5) must be present in-band.
	seen := map[int]bool{}
	for _, nal := range splitAnnexB(data) {
		if len(nal) > 0 {
			seen[int(nal[0]&0x1F)] = true
		}
	}
	if !seen[naluTypeSPS] || !seen[naluTypeIDR] {
		t.Fatalf("h264 fixture missing SPS/IDR (seen types: %v)", seen)
	}
	return data
}

// skydiveClient replicates Skydive.app's PeerConnection setup and returns the
// client pc, its negotiated datachannel, media tracks, and complete offer SDP.
func skydiveClient(t *testing.T) (*webrtc.PeerConnection, *webrtc.DataChannel, *webrtc.TrackLocalStaticSample, *webrtc.TrackLocalStaticSample, string) {
	t.Helper()

	var se webrtc.SettingEngine
	se.SetIncludeLoopbackCandidate(true)

	me := &webrtc.MediaEngine{}
	if err := me.RegisterDefaultCodecs(); err != nil {
		t.Fatalf("register default codecs: %v", err)
	}
	// Skydive.app offers abs-capture-time for both kinds; the answer can only
	// echo it when the offer carries it.
	for _, kind := range []webrtc.RTPCodecType{webrtc.RTPCodecTypeVideo, webrtc.RTPCodecTypeAudio} {
		if err := me.RegisterHeaderExtension(webrtc.RTPHeaderExtensionCapability{URI: AbsCaptureTimeURI}, kind); err != nil {
			t.Fatalf("register abs-capture-time: %v", err)
		}
	}

	api := webrtc.NewAPI(webrtc.WithMediaEngine(me), webrtc.WithSettingEngine(se))

	pc, err := api.NewPeerConnection(webrtc.Configuration{
		ICEServers:    []webrtc.ICEServer{},
		BundlePolicy:  webrtc.BundlePolicyMaxBundle,
		RTCPMuxPolicy: webrtc.RTCPMuxPolicyRequire,
	})
	if err != nil {
		t.Fatalf("client new peer connection: %v", err)
	}
	t.Cleanup(func() { _ = pc.Close() })

	negotiated := true
	dcID := uint16(0)
	dc, err := pc.CreateDataChannel("", &webrtc.DataChannelInit{
		Negotiated: &negotiated,
		ID:         &dcID,
	})
	if err != nil {
		t.Fatalf("client create datachannel: %v", err)
	}

	audio, err := webrtc.NewTrackLocalStaticSample(webrtc.RTPCodecCapability{
		MimeType:  webrtc.MimeTypeOpus,
		ClockRate: 48000,
		Channels:  2,
	}, "audio", "skydive")
	if err != nil {
		t.Fatalf("client audio track: %v", err)
	}
	if _, err := pc.AddTrack(audio); err != nil {
		t.Fatalf("client add audio track: %v", err)
	}

	video, err := webrtc.NewTrackLocalStaticSample(webrtc.RTPCodecCapability{
		MimeType:  webrtc.MimeTypeH264,
		ClockRate: 90000,
	}, "video", "skydive")
	if err != nil {
		t.Fatalf("client video track: %v", err)
	}
	if _, err := pc.AddTrack(video); err != nil {
		t.Fatalf("client add video track: %v", err)
	}

	offer, err := pc.CreateOffer(nil)
	if err != nil {
		t.Fatalf("client create offer: %v", err)
	}

	gatherComplete := webrtc.GatheringCompletePromise(pc)
	if err := pc.SetLocalDescription(offer); err != nil {
		t.Fatalf("client set local description: %v", err)
	}

	select {
	case <-gatherComplete:
	case <-time.After(10 * time.Second):
		t.Fatal("client ICE gathering timed out")
	}

	local := pc.LocalDescription()
	if local == nil || !strings.Contains(local.SDP, "a=candidate:") {
		t.Fatalf("client offer SDP missing ICE candidates")
	}
	return pc, dc, audio, video, local.SDP
}

func waitFor(t *testing.T, d time.Duration, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(d)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

func TestPeerLoopbackDataChannelAndH264(t *testing.T) {
	ffmpegPath := testFFmpeg(t)

	dir := t.TempDir()
	annexB := encodeTestH264(t, ffmpegPath, filepath.Join(dir, "frame.h264"))

	pc, dc, _, videoTrack, offerSDP := skydiveClient(t)

	var (
		serverOpen   = make(chan struct{}, 1)
		clientOpen   = make(chan struct{}, 1)
		clientMsgs   = make(chan []byte, 16)
		serverMsgs   = make(chan []byte, 16)
		serverClosed = make(chan string, 1)
		peerRef      atomic.Pointer[Peer]
		keyframeCnt  atomic.Int64
	)

	dc.OnOpen(func() {
		select {
		case clientOpen <- struct{}{}:
		default:
		}
	})
	dc.OnMessage(func(msg webrtc.DataChannelMessage) {
		select {
		case clientMsgs <- append([]byte(nil), msg.Data...):
		default:
		}
	})

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	peer, answerSDP, err := NewAnswerPeer(ctx, offerSDP, Config{
		FFmpegPath:         ffmpegPath,
		ICEGatherTimeout:   10 * time.Second,
		IncludeLoopbackICE: true,
	}, Callbacks{
		OnOpen: func() {
			select {
			case serverOpen <- struct{}{}:
			default:
			}
		},
		OnMessage: func(data []byte, isBinary bool) {
			if isBinary {
				t.Errorf("expected text message, got binary")
			}
			// Echo back so the test covers server -> client sends too.
			if p := peerRef.Load(); p != nil {
				if sendErr := p.SendText(data); sendErr != nil {
					t.Errorf("server echo SendText: %v", sendErr)
				}
			}
			select {
			case serverMsgs <- append([]byte(nil), data...):
			default:
			}
		},
		OnVideoFrame: func(annexB []byte, keyframe bool) {
			if keyframe {
				keyframeCnt.Add(1)
			}
		},
		OnClose: func(reason string) {
			select {
			case serverClosed <- reason:
			default:
			}
		},
	})
	if err != nil {
		t.Fatalf("NewAnswerPeer: %v", err)
	}
	peerRef.Store(peer)
	t.Cleanup(func() { _ = peer.Close() })

	if !strings.Contains(answerSDP, "a=candidate:") {
		t.Fatalf("answer SDP has no ICE candidates:\n%s", answerSDP)
	}
	if !strings.Contains(answerSDP, "m=application") {
		t.Fatalf("answer SDP has no application m-line:\n%s", answerSDP)
	}
	// The abs-capture-time extension must be negotiated back to Skydive: it is
	// what carries each frame's NTP capture timestamp in RTP.
	if !strings.Contains(answerSDP, "a=extmap:") || !strings.Contains(answerSDP, AbsCaptureTimeURI) {
		t.Fatalf("answer SDP does not negotiate %s:\n%s", AbsCaptureTimeURI, answerSDP)
	}

	// Nobody has sent video yet, so the freshness wait must still be pending.
	if peer.WaitForVideoFrame(context.Background(), 10*time.Millisecond) {
		t.Fatal("WaitForVideoFrame returned true before any frame arrived")
	}
	if ntp, _ := peer.LatestVideoCaptureNTPMs(); ntp != 0 {
		t.Fatalf("LatestVideoCaptureNTPMs = %d before any frame, want 0", ntp)
	}
	// Wake as soon as the first frame lands rather than after the timeout.
	frameWait := make(chan bool, 1)
	go func() { frameWait <- peer.WaitForVideoFrame(ctx, 30*time.Second) }()

	if err := pc.SetRemoteDescription(webrtc.SessionDescription{
		Type: webrtc.SDPTypeAnswer,
		SDP:  answerSDP,
	}); err != nil {
		t.Fatalf("client set remote description: %v", err)
	}

	// Both sides must see the negotiated (id=0, label "") datachannel open.
	select {
	case <-clientOpen:
	case <-time.After(15 * time.Second):
		t.Fatal("client datachannel did not open")
	}
	select {
	case <-serverOpen:
	case <-time.After(15 * time.Second):
		t.Fatal("server datachannel did not open")
	}
	if dc.ID() == nil || *dc.ID() != 0 {
		t.Fatalf("client datachannel id = %v, want 0", dc.ID())
	}

	// Client -> server, and the echo back server -> client.
	outbound := []byte(`{"type":"input.text.append","text":"hello skydive ✓"}`)
	if err := dc.SendText(string(outbound)); err != nil {
		t.Fatalf("client SendText: %v", err)
	}

	select {
	case got := <-serverMsgs:
		if !bytes.Equal(got, outbound) {
			t.Fatalf("server got %q, want %q", got, outbound)
		}
		var payload map[string]any
		if err := json.Unmarshal(got, &payload); err != nil {
			t.Fatalf("server payload is not JSON: %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("server did not receive client text message")
	}

	select {
	case got := <-clientMsgs:
		if !bytes.Equal(got, outbound) {
			t.Fatalf("client echo = %q, want %q", got, outbound)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("client did not receive echoed text message")
	}

	// Push real H.264 over the video track (repeating the same keyframe sample).
	deadline := time.Now().Add(10 * time.Second)
	for i := 0; peer.VideoFrameCount() == 0 && time.Now().Before(deadline); i++ {
		sample := append([]byte(nil), annexB...)
		if err := videoTrack.WriteSample(media.Sample{Data: sample, Duration: 33 * time.Millisecond}); err != nil {
			t.Fatalf("write video sample: %v", err)
		}
		time.Sleep(100 * time.Millisecond)
	}

	waitFor(t, 10*time.Second, "server to receive video frames", func() bool {
		return peer.VideoFrameCount() > 0
	})
	if keyframeCnt.Load() == 0 {
		t.Fatal("OnVideoFrame never reported a keyframe")
	}

	select {
	case ok := <-frameWait:
		if !ok {
			t.Fatal("WaitForVideoFrame returned false after frames arrived")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("WaitForVideoFrame did not wake on the first video frame")
	}

	// Frames written through TrackLocalStaticSample carry no abs-capture-time,
	// so the peer must fall back to the local NTP clock rather than reporting 0
	// (Skydive skips every command when input_video_capture_ntp_ms < 1).
	ntpMs, fromAbs := peer.LatestVideoCaptureNTPMs()
	if ntpMs <= 4_000_000_000_000 {
		t.Fatalf("LatestVideoCaptureNTPMs = %d, want NTP-epoch ms", ntpMs)
	}
	t.Logf("frame capture ntp=%d fromAbsCaptureTime=%v", ntpMs, fromAbs)

	jpeg, err := peer.LatestFrameJPEG(ctx)
	if err != nil {
		t.Fatalf("LatestFrameJPEG: %v", err)
	}
	if len(jpeg) < 4 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
		t.Fatalf("LatestFrameJPEG did not return JPEG bytes (len=%d, magic=%x)", len(jpeg), jpeg[:min(4, len(jpeg))])
	}
	if jpeg[len(jpeg)-2] != 0xFF || jpeg[len(jpeg)-1] != 0xD9 {
		t.Fatalf("LatestFrameJPEG missing EOI marker")
	}
	t.Logf("received %d video frames, keyframes=%d, jpeg=%d bytes", peer.VideoFrameCount(), keyframeCnt.Load(), len(jpeg))

	// Closing the server must notify OnClose exactly once and shut the dc down.
	if err := peer.Close(); err != nil {
		t.Fatalf("peer.Close: %v", err)
	}
	select {
	case reason := <-serverClosed:
		if reason == "" {
			t.Fatal("OnClose received empty reason")
		}
	case <-time.After(10 * time.Second):
		t.Fatal("OnClose was not invoked after peer.Close")
	}

	if err := peer.SendText([]byte(`{}`)); err == nil {
		t.Fatal("SendText after Close returned nil error")
	}
}

func TestDecodeH264ToJPEG(t *testing.T) {
	ffmpegPath := testFFmpeg(t)

	dir := t.TempDir()
	annexB := encodeTestH264(t, ffmpegPath, filepath.Join(dir, "frame.h264"))

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	// Explicit path.
	jpeg, err := DecodeH264ToJPEG(ctx, ffmpegPath, annexB)
	if err != nil {
		t.Fatalf("DecodeH264ToJPEG: %v", err)
	}
	if len(jpeg) == 0 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
		t.Fatalf("not a JPEG: len=%d", len(jpeg))
	}
	if jpeg[len(jpeg)-2] != 0xFF || jpeg[len(jpeg)-1] != 0xD9 {
		t.Fatal("JPEG missing EOI")
	}

	// Auto-discovery path (empty string).
	autodiscovered, err := DecodeH264ToJPEG(ctx, "", annexB)
	if err != nil {
		t.Fatalf("DecodeH264ToJPEG auto-detect: %v", err)
	}
	if !bytes.Equal(autodiscovered, jpeg) {
		t.Fatal("auto-discovered ffmpeg produced different output")
	}

	// Empty input must error rather than panic.
	if _, err := DecodeH264ToJPEG(ctx, ffmpegPath, nil); err == nil {
		t.Fatal("DecodeH264ToJPEG(nil) returned nil error")
	}

	t.Logf("decoded %d-byte annex-B bitstream into %d-byte JPEG", len(annexB), len(jpeg))
}

func TestSplitAnnexBAndSPSPPSHelpers(t *testing.T) {
	buf := []byte{0x00, 0x00, 0x01, 0x67, 0xAA,
		0x00, 0x00, 0x00, 0x01, 0x68, 0xBB, 0xCC,
		0x00, 0x00, 0x01, 0x65, 0xDD}
	nals := splitAnnexB(buf)
	if len(nals) != 3 {
		t.Fatalf("splitAnnexB returned %d NALs, want 3", len(nals))
	}
	if firstNALType(buf) != naluTypeSPS {
		t.Fatalf("firstNALType = %d, want %d", firstNALType(buf), naluTypeSPS)
	}
	if firstNALType(nals[1]) != naluTypePPS || !bytes.Equal(nals[1], []byte{0x68, 0xBB, 0xCC}) {
		t.Fatalf("second NAL = %x, want PPS 68bbcc", nals[1])
	}
	if firstNALType(nals[2]) != naluTypeIDR {
		t.Fatalf("third NAL type = %d, want IDR", firstNALType(nals[2]))
	}
}

// TestParseAbsCaptureTimeNTPMs locks the UQ32.32 conversion used to stamp
// input_video_capture_ntp_ms. A wrong epoch or fraction scaling makes every
// command land outside Skydive's ±50ms freshness window.
func TestParseAbsCaptureTimeNTPMs(t *testing.T) {
	cases := []struct {
		name   string
		ext    []byte
		wantMs int64
		wantOK bool
	}{
		{
			// secs = 3_900_000_000, frac = 0x80000000 (exactly .5s).
			name:   "8-byte half second",
			ext:    []byte{0xE8, 0x75, 0x47, 0x00, 0x80, 0x00, 0x00, 0x00},
			wantMs: 3_900_000_000_500,
			wantOK: true,
		},
		{
			// 16-byte form: only the first 8 bytes are the capture timestamp.
			name:   "16-byte ignores the clock offset",
			ext:    []byte{0xE8, 0x75, 0x47, 0x00, 0x80, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08},
			wantMs: 3_900_000_000_500,
			wantOK: true,
		},
		{
			// frac = 0 rounds down to zero milliseconds.
			name:   "zero fraction",
			ext:    []byte{0xE8, 0x75, 0x47, 0x00, 0x00, 0x00, 0x00, 0x00},
			wantMs: 3_900_000_000_000,
			wantOK: true,
		},
		{name: "too short", ext: []byte{0x01, 0x02, 0x03}, wantOK: false},
		{name: "all zero", ext: make([]byte, 8), wantOK: false},
		{name: "nil", ext: nil, wantOK: false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			gotMs, ok := ParseAbsCaptureTimeNTPMs(tc.ext)
			if ok != tc.wantOK {
				t.Fatalf("ok = %v, want %v", ok, tc.wantOK)
			}
			if !ok {
				return
			}
			if gotMs != tc.wantMs {
				t.Fatalf("ntp ms = %d, want %d", gotMs, tc.wantMs)
			}
		})
	}
}

// TestExtmapIDsFromSDP proves the SDP fallback recovers the negotiated id when a
// receiver's parameters do not list the extension.
func TestExtmapIDsFromSDP(t *testing.T) {
	sdp := strings.Join([]string{
		"v=0",
		"m=video 9 UDP/TLS/RTP/SAVPF 96",
		"a=extmap:4 " + AbsCaptureTimeURI,
		"a=extmap:5/sendrecv urn:ietf:params:rtp-hdrext:sdes:mid",
		"a=ice-ufrag:xxxx",
	}, "\r\n")
	ids := extmapIDsFromSDP(sdp)
	if ids[AbsCaptureTimeURI] != 4 {
		t.Fatalf("abs-capture-time id = %d, want 4 (%v)", ids[AbsCaptureTimeURI], ids)
	}
	if ids["urn:ietf:params:rtp-hdrext:sdes:mid"] != 5 {
		t.Fatalf("mid id = %d, want 5 (%v)", ids["urn:ietf:params:rtp-hdrext:sdes:mid"], ids)
	}
}

// escapeRBSP applies H.264 emulation-prevention (00 00 00..03 -> 00 00 03 xx),
// mirroring Skydive's own SEI writer at 0x100bc037c.
func escapeRBSP(in []byte) []byte {
	out := make([]byte, 0, len(in)+4)
	zeros := 0
	for _, b := range in {
		if zeros == 2 && b <= 0x03 {
			out = append(out, 0x03)
			zeros = 0
		}
		out = append(out, b)
		if b == 0x00 {
			zeros++
		} else {
			zeros = 0
		}
	}
	return out
}

func buildSkydiveSTIME3NAL(ntpUQ3232, w1, w2 uint64) []byte {
	var rbsp []byte
	rbsp = append(rbsp, 0x05, 0x28)
	rbsp = append(rbsp, skydiveSTIME3UUID...)
	var buf [8]byte
	for _, w := range []uint64{ntpUQ3232, w1, w2} {
		for k := 0; k < 8; k++ {
			buf[k] = byte(w >> (56 - 8*k))
		}
		rbsp = append(rbsp, buf[:]...)
	}
	rbsp = append(rbsp, 0x80)
	return append([]byte{0x06}, escapeRBSP(rbsp)...)
}

func TestParseSkydiveSEINTPMs(t *testing.T) {
	// Test floor truncation vs rounding: frac = 0x00418936 ->
	// (0x00418936 * 1000) / 2^32 = 0.9999998... -> floor = 0, round = 1.
	// Skydive's 0x100465f8c uses floor (umull + lsr #32), so ParseSkydiveSEINTPMs
	// must return 0 rather than 1.
	const secs uint64 = 4_006_365_838
	const fracJustBelow1Ms uint64 = 0x00418936
	nalFloor := buildSkydiveSTIME3NAL((secs<<32)|fracJustBelow1Ms, 0x0000010200000304, 0)
	got, ok := ParseSkydiveSEINTPMs(nalFloor)
	if !ok {
		t.Fatal("ParseSkydiveSEINTPMs(nalFloor) returned ok=false")
	}
	if want := int64(secs * 1000); got != want {
		t.Fatalf("floor boundary: got %d, want %d (must floor like 0x100465f8c)", got, want)
	}

	// Verify RBSP emulation-prevention (00 00 03 -> 00 00) inside the NTP word
	// itself: secs = 0xEE000001 (contains 00 00 01!), frac = 0x80000000 (.5s).
	const escSecs uint64 = 0xEE000001
	nalEsc := buildSkydiveSTIME3NAL((escSecs<<32)|0x80000000, 0, 0)
	got, ok = ParseSkydiveSEINTPMs(nalEsc)
	if !ok {
		t.Fatal("ParseSkydiveSEINTPMs(nalEsc) returned ok=false")
	}
	if want := int64(escSecs)*1000 + 500; got != want {
		t.Fatalf("emulation-prevention: got %d, want %d", got, want)
	}

	// Non-SEI or wrong UUID must return false.
	if _, ok := ParseSkydiveSEINTPMs([]byte{0x65, 0x05, 0x28}); ok {
		t.Fatal("non-SEI NAL accepted")
	}
	badUUID := []byte{0x06, 0x05, 0x18}
	badUUID = append(badUUID, make([]byte, 24)...)
	badUUID = append(badUUID, 0x80)
	if _, ok := ParseSkydiveSEINTPMs(badUUID); ok {
		t.Fatal("unknown SEI UUID accepted")
	}
}

func TestCompleteFramePreservesWireTimestampOverWallClockFallback(t *testing.T) {
	p := &Peer{firstFrameCh: make(chan struct{}), done: make(chan struct{})}
	p.completeFrame([]byte{0x00, 0x00, 0x00, 0x01, 0x65, 0x88}, true, 4_006_365_838_220, true)
	p.completeFrame([]byte{0x00, 0x00, 0x00, 0x01, 0x41, 0x9A}, false, 0, false)

	got, fromWire := p.LatestVideoCaptureNTPMs()
	if !fromWire || got != 4_006_365_838_220 {
		t.Fatalf("LatestVideoCaptureNTPMs = (%d, %v), want (4006365838220, true)", got, fromWire)
	}
}

func TestDecodeLastH264FrameToJPEGReturnsLatestDeltaFrame(t *testing.T) {
	ffmpeg := testFFmpeg(t)

	// Encode a 2-frame Annex-B GOP where frame 0 (IDR) is solid red and frame 1
	// (P-frame delta, -g 60) is solid blue. LatestFrameJPEG must return BLUE
	// rather than staying frozen on the stale red keyframe.
	cmd := exec.Command(ffmpeg,
		"-hide_banner", "-loglevel", "error",
		"-f", "lavfi", "-i", "color=c=red:s=64x64:d=0.1:r=10",
		"-f", "lavfi", "-i", "color=c=blue:s=64x64:d=0.1:r=10",
		"-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0",
		"-frames:v", "2",
		"-c:v", "libx264", "-g", "60", "-bf", "0", "-pix_fmt", "yuv420p",
		"-f", "h264", "pipe:1",
	)
	gop, err := cmd.Output()
	if err != nil || len(gop) == 0 {
		t.Fatalf("ffmpeg generate 2-frame GOP: err=%v bytes=%d", err, len(gop))
	}

	jpg, err := DecodeLastH264FrameToJPEG(context.Background(), ffmpeg, gop)
	if err != nil {
		t.Fatalf("DecodeLastH264FrameToJPEG: %v", err)
	}
	img, err := jpeg.Decode(bytes.NewReader(jpg))
	if err != nil {
		t.Fatalf("jpeg.Decode: %v", err)
	}
	r, _, b, _ := img.At(32, 32).RGBA()
	if b <= r {
		t.Fatalf("expected latest frame to be BLUE (b>r), got r=%d b=%d (returned stale red keyframe!)", r>>8, b>>8)
	}

	// Also verify Peer.LatestFrameJPEG uses gopBuf when latestKey is stale.
	p := &Peer{
		path:         ffmpeg,
		keyframeCh:   make(chan struct{}),
		firstFrameCh: make(chan struct{}),
		done:         make(chan struct{}),
	}
	// Simulate an old red keyframe + appended delta bytes in gopBuf.
	p.mu.Lock()
	p.latestKey = gop[:len(gop)/2] // placeholder shorter than gopBuf
	p.latestKeyAt = time.Now().Add(-10 * time.Second)
	p.gopBuf = gop
	p.mu.Unlock()

	jpg2, err := p.LatestFrameJPEG(context.Background())
	if err != nil {
		t.Fatalf("Peer.LatestFrameJPEG: %v", err)
	}
	img2, err := jpeg.Decode(bytes.NewReader(jpg2))
	if err != nil {
		t.Fatalf("jpeg.Decode(jpg2): %v", err)
	}
	r2, _, b2, _ := img2.At(32, 32).RGBA()
	if b2 <= r2 {
		t.Fatalf("Peer.LatestFrameJPEG returned stale frame: r=%d b=%d", r2>>8, b2>>8)
	}
}
