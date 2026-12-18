package rtc

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/pion/interceptor"
	"github.com/pion/rtcp"
	"github.com/pion/rtp/codecs"
	"github.com/pion/webrtc/v4"

	"github.com/vcruz305/skydive-redirect/internal/protocol"
)

const (
	defaultICEGatherTimeout = 10 * time.Second

	// AbsCaptureTimeURI is the RTP header extension Skydive.app negotiates so
	// each video packet carries the NTP capture timestamp of its frame. Its
	// isActionFresh check compares input_video_capture_ntp_ms against the
	// [earliest, latest] window derived from these timestamps (±50ms).
	AbsCaptureTimeURI = "http://www.webrtc.org/experiments/rtp-hdrext/abs-capture-time"

	// pliRetryLimit / pliRetryInterval bound how long we ask the sender for a
	// keyframe before giving up (a fresh PLI per second, ~5s total).
	pliRetryLimit    = 5
	pliRetryInterval = time.Second

	// keyframeMaxAge controls when LatestFrameJPEG triggers an on-demand RTCP
	// PLI so multi-step VLM turns always inspect the current screen rather than
	// the stale session-start keyframe.
	keyframeMaxAge    = 250 * time.Millisecond
	pliRefreshTimeout = 500 * time.Millisecond
	maxGOPBufferBytes = 4 << 20 // 4 MiB cap on cached IDR + delta frames

	// h264 NAL unit types we care about (RFC 6184).
	naluTypeIDR = 5
	naluTypeSEI = 6
	naluTypeSPS = 7
	naluTypePPS = 8
)

// skydiveSTIME3UUID is the 16-byte user_data_unregistered SEI UUID that
// Skydive.app prepends to every encoded video frame (0x101003dc0 / 0x100bc063c,
// ASCII suffix "STIME\x03"), followed by three big-endian uint64 values whose
// first word is the frame's UQ32.32 NTP capture timestamp.
var skydiveSTIME3UUID = []byte{
	0x76, 0x8b, 0xb5, 0x8b, 0x6d, 0x65, 0x47, 0x3f,
	0xa6, 0x8d, 0x53, 0x54, 0x49, 0x4d, 0x45, 0x03,
}

// Config controls the WebRTC answer peer.
type Config struct {
	FFmpegPath         string         // default auto-detect PATH "ffmpeg" or Homebrew locations
	ICEGatherTimeout   time.Duration  // default 10s
	IncludeLoopbackICE bool           // default true
	AudioVAD           AudioVADConfig // incoming microphone VAD / utterance segmentation
}

// Callbacks are invoked by the peer as session events happen. All callbacks are
// invoked from internal goroutines and must not block.
type Callbacks struct {
	OnOpen       func()
	OnMessage    func(data []byte, isBinary bool)
	OnVideoFrame func(annexB []byte, keyframe bool)
	OnClose      func(reason string)

	// OnTrack fires once per negotiated remote track. extIDs maps negotiated
	// RTP header-extension URIs to their negotiated ids on that receiver.
	OnTrack func(kind, mime, fmtp string, ssrc uint32, extIDs map[string]uint8)

	// OnVideoFrameMeta fires for every completed video access unit with the
	// frame's capture timestamp. fromAbsCaptureTime is false when the frame
	// carried no usable abs-capture-time and the receive time was substituted.
	OnVideoFrameMeta func(count uint64, size int, keyframe bool, captureNTPMs int64, fromAbsCaptureTime bool)

	// OnSpeechStart fires when incoming mic audio crosses the VAD threshold.
	OnSpeechStart func()

	// OnAudioUtterance fires when a complete spoken utterance has been
	// segmented and encoded into an Ogg Opus container.
	OnAudioUtterance func(oggOpus []byte, duration time.Duration, stats AudioUtteranceStats)

	// OnAudioMeta fires for periodic audio level stats and VAD transitions.
	OnAudioMeta func(kind string, fields map[string]any)
}

// Peer is an opaque answer-side WebRTC peer (SkydiveEvents/1 transport).
type Peer struct {
	pc       *webrtc.PeerConnection
	dc       *webrtc.DataChannel
	audioOut *webrtc.TrackLocalStaticSample
	audioSeg *audioSegmenter
	cfg      Config
	cb       Callbacks
	path     string // resolved ffmpeg path
	// offerSDP is retained so header-extension ids can be recovered from the
	// SDP when a receiver's parameters do not list them.
	offerSDP string

	videoFrames atomic.Uint64
	videoSSRC   atomic.Uint32

	mu           sync.RWMutex
	latestAnnex  []byte // most recent complete access unit
	latestKey    []byte // most recent keyframe (SPS/PPS + IDR)
	latestKeyAt  time.Time
	latestKeySeq uint64
	keyframeCh   chan struct{} // closed + replaced on every new IDR keyframe
	gopBuf       []byte        // latest IDR + subsequent delta frames (capped at maxGOPBufferBytes)
	sps          []byte
	pps          []byte

	// latestCapture* track the exact capture NTP-ms timestamp of the newest
	// video frame (never wall-clock aged: Skydive's freshness gate checks
	// earliestFrameNTPMs-50 <= input_video_capture_ntp_ms <= latestFrameNTPMs+50).
	latestCaptureNTPMs   int64
	latestCaptureFromAbs bool

	// firstFrameCh closes once the first video frame with a wire capture
	// timestamp (STIME\x03 SEI or abs-capture-time) lands, or after a brief
	// grace window if the sender never attaches timing metadata.
	firstFrameCh           chan struct{}
	firstFrameOnce         sync.Once
	firstFrameFallbackOnce sync.Once

	closeOnce sync.Once
	closed    atomic.Bool
	done      chan struct{}
}

// isZeroConfig reports whether the caller passed a bare Config{}.
func isZeroConfig(c Config) bool { return c == Config{} }

// withDefaults fills in zero values without changing explicit settings.
func withDefaults(c Config) Config {
	if c.ICEGatherTimeout <= 0 {
		c.ICEGatherTimeout = defaultICEGatherTimeout
	}
	return c
}

// NewAnswerPeer accepts a raw SDP offer, creates a pion/webrtc/v4 PeerConnection
// with H264+Opus codecs and negotiated DataChannel (label="", id=0), gathers host
// candidates (including loopback), and returns the Peer + complete answer SDP.
func NewAnswerPeer(ctx context.Context, offerSDP string, cfg Config, cb Callbacks) (*Peer, string, error) {
	if strings.TrimSpace(offerSDP) == "" {
		return nil, "", errors.New("rtc: empty offer SDP")
	}

	// IncludeLoopbackICE defaults to true, but Go's bool zero value is false.
	// There is no sane reason to disable loopback ICE in a local emulator, so a
	// bare Config{} (the common call site) enables it as well.
	includeLoopback := cfg.IncludeLoopbackICE || isZeroConfig(cfg)
	cfg = withDefaults(cfg)

	me := &webrtc.MediaEngine{}
	if err := me.RegisterDefaultCodecs(); err != nil {
		return nil, "", fmt.Errorf("rtc: register default codecs: %w", err)
	}

	// Advertise abs-capture-time for BOTH kinds before the API is created, so
	// pion can negotiate it out of Skydive's offer. Without it our RTP packets
	// carry no capture timestamp and input_video_capture_ntp_ms can only be an
	// estimate.
	for _, kind := range []webrtc.RTPCodecType{webrtc.RTPCodecTypeVideo, webrtc.RTPCodecTypeAudio} {
		if err := me.RegisterHeaderExtension(webrtc.RTPHeaderExtensionCapability{URI: AbsCaptureTimeURI}, kind); err != nil {
			return nil, "", fmt.Errorf("rtc: register abs-capture-time extension: %w", err)
		}
	}
	// Advertise RFC 6464 ssrc-audio-level on audio so Skydive stamps every
	// incoming microphone RTP packet with its voice-activity bit and -dBov
	// level for zero-CPU utterance segmentation.
	if err := me.RegisterHeaderExtension(webrtc.RTPHeaderExtensionCapability{URI: AudioLevelURI}, webrtc.RTPCodecTypeAudio); err != nil {
		return nil, "", fmt.Errorf("rtc: register ssrc-audio-level extension: %w", err)
	}

	// The default interceptor chain is what makes libwebrtc's congestion
	// control see RTCP Receiver Reports / NACK / TWCC feedback. Without it pion
	// stays silent, the sender never ramps up and Skydive ends up reporting
	// videoFrameCount: 0.
	ir := &interceptor.Registry{}
	if err := webrtc.RegisterDefaultInterceptors(me, ir); err != nil {
		return nil, "", fmt.Errorf("rtc: register default interceptors: %w", err)
	}

	var se webrtc.SettingEngine
	if includeLoopback {
		se.SetIncludeLoopbackCandidate(true)
	}

	api := webrtc.NewAPI(
		webrtc.WithMediaEngine(me),
		webrtc.WithSettingEngine(se),
		webrtc.WithInterceptorRegistry(ir),
	)

	pc, err := api.NewPeerConnection(webrtc.Configuration{
		ICEServers:    []webrtc.ICEServer{}, // host candidates only; Skydive uses zero STUN/TURN
		BundlePolicy:  webrtc.BundlePolicyMaxBundle,
		RTCPMuxPolicy: webrtc.RTCPMuxPolicyRequire,
	})
	if err != nil {
		return nil, "", fmt.Errorf("rtc: new peer connection: %w", err)
	}

	p := &Peer{
		pc:           pc,
		audioSeg:     newAudioSegmenter(cfg.AudioVAD),
		cfg:          cfg,
		cb:           cb,
		path:         resolveFFmpegPath(cfg.FFmpegPath),
		offerSDP:     offerSDP,
		keyframeCh:   make(chan struct{}),
		firstFrameCh: make(chan struct{}),
		done:         make(chan struct{}),
	}

	// The one and only DataChannel, negotiated out-of-band before the remote
	// description is applied (label "", id 0, ordered/reliable).
	negotiated := true
	dcID := uint16(0)
	dc, err := pc.CreateDataChannel("", &webrtc.DataChannelInit{
		Negotiated: &negotiated,
		ID:         &dcID,
	})
	if err != nil {
		_ = pc.Close()
		return nil, "", fmt.Errorf("rtc: create data channel: %w", err)
	}
	p.dc = dc

	dc.OnOpen(func() {
		if cb.OnOpen != nil {
			cb.OnOpen()
		}
	})
	dc.OnMessage(func(msg webrtc.DataChannelMessage) {
		if cb.OnMessage != nil {
			cb.OnMessage(msg.Data, !msg.IsString)
		}
	})
	dc.OnClose(func() {
		p.notifyClose("datachannel closed")
	})

	pc.OnConnectionStateChange(func(state webrtc.PeerConnectionState) {
		switch state {
		case webrtc.PeerConnectionStateFailed:
			p.notifyClose("connection failed")
		case webrtc.PeerConnectionStateDisconnected:
			p.notifyClose("connection disconnected")
		case webrtc.PeerConnectionStateClosed:
			p.notifyClose("connection closed")
		}
	})

	pc.OnTrack(func(track *webrtc.TrackRemote, receiver *webrtc.RTPReceiver) {
		p.handleTrack(track, receiver)
	})

	offer := webrtc.SessionDescription{Type: webrtc.SDPTypeOffer, SDP: offerSDP}
	if err := pc.SetRemoteDescription(offer); err != nil {
		_ = pc.Close()
		return nil, "", fmt.Errorf("rtc: set remote description: %w", err)
	}

	// If the client offered an audio m-line (Skydive always offers opus/48000/2
	// sendrecv), attach an outbound Opus track to that existing transceiver so
	// the answer negotiates a=sendrecv on m=audio (matching real Transceiver
	// and ready for voice output).
	for _, tr := range pc.GetTransceivers() {
		if tr.Kind() == webrtc.RTPCodecTypeAudio {
			outTrack, terr := webrtc.NewTrackLocalStaticSample(
				webrtc.RTPCodecCapability{
					MimeType:    webrtc.MimeTypeOpus,
					ClockRate:   opusSampleRate,
					Channels:    opusChannels,
					SDPFmtpLine: "minptime=10;useinbandfec=1",
				},
				"audio",
				"skydive-out",
			)
			if terr == nil {
				if _, aerr := pc.AddTrack(outTrack); aerr == nil {
					p.audioOut = outTrack
				}
			}
			break
		}
	}

	answer, err := pc.CreateAnswer(nil)
	if err != nil {
		_ = pc.Close()
		return nil, "", fmt.Errorf("rtc: create answer: %w", err)
	}

	gatherComplete := webrtc.GatheringCompletePromise(pc)
	if err := pc.SetLocalDescription(answer); err != nil {
		_ = pc.Close()
		return nil, "", fmt.Errorf("rtc: set local description: %w", err)
	}

	select {
	case <-gatherComplete:
	case <-time.After(cfg.ICEGatherTimeout):
		// Return whatever candidates we have; rejected below if none.
	case <-ctx.Done():
		_ = pc.Close()
		return nil, "", ctx.Err()
	}

	local := pc.LocalDescription()
	if local == nil || strings.TrimSpace(local.SDP) == "" {
		_ = pc.Close()
		return nil, "", errors.New("rtc: local description is empty after gathering")
	}
	if !strings.Contains(local.SDP, "a=candidate:") {
		_ = pc.Close()
		return nil, "", errors.New("rtc: answer SDP has no ICE candidates (check loopback/host interfaces)")
	}

	return p, local.SDP, nil
}

// SendText sends a UTF-8 text message over the negotiated DataChannel.
func (p *Peer) SendText(msg []byte) error {
	if p.closed.Load() {
		return errors.New("rtc: peer is closed")
	}
	if p.dc == nil {
		return errors.New("rtc: data channel is not available")
	}
	if p.dc.ReadyState() != webrtc.DataChannelStateOpen {
		return fmt.Errorf("rtc: data channel not open (state=%s)", p.dc.ReadyState())
	}
	return p.dc.SendText(string(msg))
}

// VideoFrameCount returns the number of complete H.264 access units received.
func (p *Peer) VideoFrameCount() uint64 { return p.videoFrames.Load() }

// LatestFrameJPEG decodes an up-to-date video frame to JPEG via ffmpeg.
// When the cached IDR keyframe is older than keyframeMaxAge, it sends an
// on-demand RTCP PLI and waits briefly for a fresh keyframe from Skydive's
// hardware encoder; if none arrives in time, it falls back to decoding the
// latest delta frame from the cached GOP buffer.
func (p *Peer) LatestFrameJPEG(ctx context.Context) ([]byte, error) {
	p.mu.RLock()
	beforeSeq := p.latestKeySeq
	keyAge := time.Since(p.latestKeyAt)
	hasKey := len(p.latestKey) > 0
	kfCh := p.keyframeCh
	p.mu.RUnlock()

	if (!hasKey || keyAge > keyframeMaxAge) && p.pc != nil && !p.closed.Load() {
		if ssrc := p.videoSSRC.Load(); ssrc != 0 {
			_ = p.pc.WriteRTCP([]rtcp.Packet{&rtcp.PictureLossIndication{MediaSSRC: ssrc}})
			if kfCh != nil {
				timer := time.NewTimer(pliRefreshTimeout)
				retry := time.NewTimer(200 * time.Millisecond)
			waitPLI:
				for {
					select {
					case <-kfCh:
						break waitPLI
					case <-retry.C:
						_ = p.pc.WriteRTCP([]rtcp.Packet{&rtcp.PictureLossIndication{MediaSSRC: ssrc}})
					case <-timer.C:
						break waitPLI
					case <-ctx.Done():
						timer.Stop()
						retry.Stop()
						return nil, ctx.Err()
					case <-p.done:
						break waitPLI
					}
				}
				timer.Stop()
				retry.Stop()
			}
		}
	}

	p.mu.RLock()
	keySeq := p.latestKeySeq
	keySnap := append([]byte(nil), p.latestKey...)
	gopSnap := append([]byte(nil), p.gopBuf...)
	annexSnap := append([]byte(nil), p.latestAnnex...)
	freshKey := len(keySnap) > 0 && (keySeq > beforeSeq || time.Since(p.latestKeyAt) <= keyframeMaxAge)
	p.mu.RUnlock()

	if freshKey {
		if jpg, err := DecodeH264ToJPEG(ctx, p.path, keySnap); err == nil {
			return jpg, nil
		}
	}
	if len(gopSnap) > len(keySnap) && len(keySnap) > 0 {
		if jpg, err := DecodeLastH264FrameToJPEG(ctx, p.path, gopSnap); err == nil {
			return jpg, nil
		}
	}
	frame := keySnap
	if len(frame) == 0 {
		frame = annexSnap
	}
	if len(frame) == 0 {
		return nil, errors.New("rtc: no video frame received yet")
	}
	return DecodeH264ToJPEG(ctx, p.path, frame)
}

// Close tears down the peer connection and notifies OnClose exactly once.
func (p *Peer) Close() error {
	p.notifyClose("closed")
	return p.pc.Close()
}

func (p *Peer) notifyClose(reason string) {
	p.closeOnce.Do(func() {
		p.closed.Store(true)
		if p.done != nil {
			close(p.done)
		}
		if p.cb.OnClose != nil {
			p.cb.OnClose(reason)
		}
	})
}

// handleTrack routes an incoming remote track. H.264 video is depacketized into
// Annex-B access units; anything else (Opus) is drained until EOF.
func (p *Peer) handleTrack(track *webrtc.TrackRemote, receiver *webrtc.RTPReceiver) {
	extIDs := map[string]uint8{}
	if receiver != nil {
		for _, ext := range receiver.GetParameters().HeaderExtensions {
			if ext.ID == 0 {
				continue
			}
			extIDs[ext.URI] = uint8(ext.ID)
		}
	}
	if p.cb.OnTrack != nil {
		codec := track.Codec()
		kind := "audio"
		if track.Kind() == webrtc.RTPCodecTypeVideo {
			kind = "video"
		}
		p.cb.OnTrack(kind, codec.MimeType, codec.SDPFmtpLine, uint32(track.SSRC()), extIDs)
	}

	if strings.Contains(strings.ToLower(track.Codec().MimeType), "h264") {
		absExtID := extIDs[AbsCaptureTimeURI]
		if absExtID == 0 && p.offerSDP != "" {
			absExtID = extmapIDsFromSDP(p.offerSDP)[AbsCaptureTimeURI]
		}
		p.readVideo(track, absExtID)
		return
	}
	if track.Kind() == webrtc.RTPCodecTypeAudio && strings.Contains(strings.ToLower(track.Codec().MimeType), "opus") {
		levelExtID := extIDs[AudioLevelURI]
		if levelExtID == 0 && p.offerSDP != "" {
			levelExtID = extmapIDsFromSDP(p.offerSDP)[AudioLevelURI]
		}
		p.readAudio(track, levelExtID)
		return
	}
	for {
		if _, _, err := track.ReadRTP(); err != nil {
			return
		}
	}
}

// ResetAudioInput discards any buffered or in-progress microphone utterance
// (called when Skydive sends {"type":"audio_clear"}).
func (p *Peer) ResetAudioInput() {
	if p.audioSeg != nil {
		p.audioSeg.Reset()
	}
	if p.cb.OnAudioMeta != nil {
		p.cb.OnAudioMeta("audio_reset", nil)
	}
}

// readAudio consumes incoming Opus RTP packets, runs VAD segmentation, and
// invokes Callbacks.OnAudioUtterance with a complete Ogg Opus container per
// spoken utterance. A background watchdog ensures utterances still close on
// silence even if Skydive stops transmitting RTP while muted/DTX-paused.
func (p *Peer) readAudio(track *webrtc.TrackRemote, levelExtID uint8) {
	trackDone := make(chan struct{})
	defer close(trackDone)

	emitResult := func(res *AudioSegmentResult) {
		if res == nil || len(res.OggOpus) == 0 {
			return
		}
		if p.cb.OnAudioMeta != nil {
			p.cb.OnAudioMeta("utterance", map[string]any{
				"bytes":          len(res.OggOpus),
				"packets":        res.Stats.Packets,
				"active_packets": res.Stats.ActivePackets,
				"min_dbov":       res.Stats.MinDBov,
				"noise_floor":    res.Stats.NoiseFloor,
				"has_level_ext":  res.Stats.HasLevelExt,
				"duration_ms":    res.Stats.Duration.Milliseconds(),
				"reason":         res.Stats.Reason,
			})
		}
		if p.cb.OnAudioUtterance != nil {
			// Run asynchronously so STT network latency never blocks RTP reads.
			go p.cb.OnAudioUtterance(res.OggOpus, res.Stats.Duration, res.Stats)
		}
	}

	// Watchdog closes utterances when the sender pauses RTP mid-silence.
	go func() {
		ticker := time.NewTicker(150 * time.Millisecond)
		defer ticker.Stop()
		for {
			select {
			case <-trackDone:
				return
			case <-p.done:
				return
			case now := <-ticker.C:
				if res, err := p.audioSeg.CheckSilence(now); err == nil && res != nil {
					emitResult(res)
				}
			}
		}
	}()

	const statsIntervalPackets = 100 // ~2s at 20ms Opus framing
	for {
		pkt, _, err := track.ReadRTP()
		if err != nil {
			if res, ferr := p.audioSeg.Flush(time.Now()); ferr == nil && res != nil {
				emitResult(res)
			}
			return
		}
		level, voice, hasExt := parseAudioLevelExt(pkt, levelExtID)
		started, res, serr := p.audioSeg.Push(pkt, time.Now(), level, voice, hasExt)
		if started {
			if p.cb.OnAudioMeta != nil {
				p.cb.OnAudioMeta("speech_start", map[string]any{
					"level_dbov":    level,
					"voice_bit":     voice,
					"has_level_ext": hasExt,
				})
			}
			if p.cb.OnSpeechStart != nil {
				go p.cb.OnSpeechStart()
			}
		}
		if serr == nil && res != nil {
			emitResult(res)
		}
		if p.cb.OnAudioMeta != nil {
			if stats, ok := p.audioSeg.TakeWindowStats(statsIntervalPackets); ok {
				p.cb.OnAudioMeta("audio_stats", stats)
			}
		}
	}
}

// extmapIDsFromSDP maps every a=extmap:<id> <uri> line in an SDP body to the
// id negotiated for that URI.
func extmapIDsFromSDP(sdp string) map[string]uint8 {
	out := map[string]uint8{}
	for _, line := range strings.Split(sdp, "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "a=extmap:") {
			continue
		}
		fields := strings.Fields(strings.TrimPrefix(line, "a=extmap:"))
		if len(fields) < 2 {
			continue
		}
		// "a=extmap:3/sendrecv URI" — the id may carry a direction suffix.
		idPart := fields[0]
		if slash := strings.IndexByte(idPart, '/'); slash >= 0 {
			idPart = idPart[:slash]
		}
		id, err := strconv.Atoi(idPart)
		if err != nil || id <= 0 || id > 255 {
			continue
		}
		out[strings.TrimSpace(fields[1])] = uint8(id)
	}
	return out
}

// readVideo reads RTP packets until the track ends, assembling complete Annex-B
// access units delimited by the H.264 marker bit, and records each frame's
// abs-capture-time (when the extension was negotiated).
func (p *Peer) readVideo(track *webrtc.TrackRemote, absExtID uint8) {
	p.videoSSRC.Store(uint32(track.SSRC()))
	depack := &codecs.H264Packet{}

	// Ask for a keyframe immediately; the sender only starts sending after the
	// first PLI and a decoder cannot begin mid-GOP.
	go p.requestKeyframes(track)

	var frame []byte
	var frameHasIDR bool
	var frameNTPMs int64
	var frameFromAbs bool

	flush := func() {
		if len(frame) == 0 {
			frameNTPMs = 0
			frameFromAbs = false
			return
		}
		p.completeFrame(frame, frameHasIDR, frameNTPMs, frameFromAbs)
		frame = frame[:0]
		frameHasIDR = false
		frameNTPMs = 0
		frameFromAbs = false
	}

	for {
		pkt, _, err := track.ReadRTP()
		if err != nil {
			return
		}

		if absExtID > 0 {
			if ext := pkt.GetExtension(absExtID); len(ext) > 0 {
				if ntpMs, ok := ParseAbsCaptureTimeNTPMs(ext); ok {
					frameNTPMs = ntpMs
					frameFromAbs = true
				}
			}
		}

		nal, err := depack.Unmarshal(pkt.Payload)
		if err != nil {
			// Reset the depacketizer (drops possibly stale FU-A state) and the
			// partially assembled access unit.
			depack = &codecs.H264Packet{}
			frame = frame[:0]
			frameHasIDR = false
			frameNTPMs = 0
			frameFromAbs = false
			continue
		}
		if len(nal) == 0 {
			continue
		}

		for _, seg := range splitAnnexB(nal) {
			if len(seg) == 0 {
				continue
			}
			switch seg[0] & 0x1F {
			case naluTypeSEI:
				if ntpMs, ok := ParseSkydiveSEINTPMs(seg); ok {
					frameNTPMs = ntpMs
					frameFromAbs = true
				}
			case naluTypeSPS:
				// A new SPS begins a new access unit; flush what we have first.
				if len(frame) > 0 && firstNALType(frame) == naluTypeSPS {
					flush()
				}
				p.sps = append([]byte(nil), seg...)
			case naluTypePPS:
				p.pps = append([]byte(nil), seg...)
			case naluTypeIDR:
				frameHasIDR = true
			}

			frame = append(frame, 0x00, 0x00, 0x00, 0x01)
			frame = append(frame, seg...)
		}

		if pkt.Marker {
			flush()
		}
	}
}

// requestKeyframes sends an immediate RTCP PLI for the track and repeats it
// once a second until a video frame arrives (or the peer closes), so Skydive's
// encoder produces a keyframe the moment the video track opens instead of
// waiting for its own GOP timer.
func (p *Peer) requestKeyframes(track *webrtc.TrackRemote) {
	ssrc := uint32(track.SSRC())
	for attempt := 0; attempt < pliRetryLimit; attempt++ {
		if p.videoFrames.Load() > 0 || p.closed.Load() {
			return
		}
		pli := &rtcp.PictureLossIndication{MediaSSRC: ssrc}
		if err := p.pc.WriteRTCP([]rtcp.Packet{pli}); err != nil {
			return
		}
		select {
		case <-time.After(pliRetryInterval):
		case <-p.done:
			return
		}
	}
}

// completeFrame stores a finished access unit, prepending cached SPS/PPS before
// a keyframe, then bumps the counter and invokes OnVideoFrame.
//
// captureNTPMs is the frame's own abs-capture-time when the sender supplied one;
// otherwise the local clock (also NTP-epoch ms) is substituted so every
// downstream input_video_capture_ntp_ms value is plausible to Skydive.
func (p *Peer) completeFrame(frame []byte, keyframe bool, captureNTPMs int64, fromAbsCaptureTime bool) {
	out := frame

	if keyframe && firstNALType(frame) != naluTypeSPS && len(p.sps) > 0 && len(p.pps) > 0 {
		buf := make([]byte, 0, len(frame)+len(p.sps)+len(p.pps)+8)
		buf = append(buf, 0x00, 0x00, 0x00, 0x01)
		buf = append(buf, p.sps...)
		buf = append(buf, 0x00, 0x00, 0x00, 0x01)
		buf = append(buf, p.pps...)
		buf = append(buf, frame...)
		out = buf
	}

	stored := append([]byte(nil), out...)

	if captureNTPMs == 0 {
		captureNTPMs = protocol.NowNTPMs()
		fromAbsCaptureTime = false
	}

	count := p.videoFrames.Add(1)

	p.mu.Lock()
	p.latestAnnex = stored
	if keyframe {
		// Skydive emits tiny ~1.2 KB warmup/blank frames without STIME/abs
		// capture timestamps at startup. Never let such a tiny untimed frame
		// overwrite a real wire-timed keyframe or wake PLI waiters prematurely.
		tinyUntimed := !fromAbsCaptureTime && len(stored) < 2048 && len(p.latestKey) >= 4096
		if !tinyUntimed {
			p.latestKey = stored
			p.latestKeyAt = time.Now()
			p.latestKeySeq++
			p.gopBuf = append(p.gopBuf[:0], stored...)
			if p.keyframeCh != nil {
				close(p.keyframeCh)
				p.keyframeCh = make(chan struct{})
			}
		}
	} else if len(p.gopBuf) > 0 && len(p.gopBuf)+len(stored) <= maxGOPBufferBytes {
		p.gopBuf = append(p.gopBuf, stored...)
	}
	// Never overwrite a wire-verified capture timestamp (STIME\x03 SEI or
	// abs-capture-time) with a local wall-clock fallback; Skydive checks
	// input_video_capture_ntp_ms against recentPictures by exact int64 equality
	// (0x10029b608).
	if fromAbsCaptureTime || !p.latestCaptureFromAbs {
		p.latestCaptureNTPMs = captureNTPMs
		p.latestCaptureFromAbs = fromAbsCaptureTime
	}
	p.mu.Unlock()

	// Wake WaitForVideoFrame immediately when a frame carries wire-verified
	// timing (STIME\x03 SEI or abs-capture-time). If the very first frame lacks
	// timing metadata (e.g. a pre-encoded warmup frame), give the next frame
	// 250ms to arrive with timing before waking on the fallback clock.
	wakeFirstFrame := func() {
		p.firstFrameOnce.Do(func() {
			if p.firstFrameCh != nil {
				close(p.firstFrameCh)
			}
		})
	}
	if fromAbsCaptureTime {
		wakeFirstFrame()
	} else {
		p.firstFrameFallbackOnce.Do(func() {
			time.AfterFunc(250*time.Millisecond, wakeFirstFrame)
		})
	}

	if p.cb.OnVideoFrame != nil {
		p.cb.OnVideoFrame(stored, keyframe)
	}
	if p.cb.OnVideoFrameMeta != nil {
		p.cb.OnVideoFrameMeta(count, len(stored), keyframe, captureNTPMs, fromAbsCaptureTime)
	}
}

// LatestVideoCaptureNTPMs reports the exact NTP-epoch millisecond capture
// timestamp of the most recent video frame (un-aged, so it always remains
// within Skydive's [earliestVideoFrameNTPMs-50, latestVideoFrameNTPMs+50]
// freshness window even when the screen is static between frames).
// fromAbsCaptureTime is false when the timestamp was synthesised locally.
func (p *Peer) LatestVideoCaptureNTPMs() (ntpMs int64, fromAbsCaptureTime bool) {
	p.mu.RLock()
	ntpMs = p.latestCaptureNTPMs
	fromAbsCaptureTime = p.latestCaptureFromAbs
	p.mu.RUnlock()

	if ntpMs <= 0 {
		return 0, false
	}
	return ntpMs, fromAbsCaptureTime
}

// WaitForVideoFrame blocks until a video frame with wire timing has arrived
// (or the post-first-frame fallback window elapses), timeout elapses, ctx is
// done, or the peer closes.
func (p *Peer) WaitForVideoFrame(ctx context.Context, timeout time.Duration) bool {
	if p.firstFrameCh != nil {
		select {
		case <-p.firstFrameCh:
			return true
		default:
		}
	} else if p.videoFrames.Load() > 0 {
		return true
	}
	if timeout <= 0 {
		timeout = 2 * time.Second
	}
	timer := time.NewTimer(timeout)
	defer timer.Stop()

	select {
	case <-p.firstFrameCh:
		return true
	case <-timer.C:
		return p.videoFrames.Load() > 0
	case <-ctx.Done():
		return false
	case <-p.done:
		return p.videoFrames.Load() > 0
	}
}

// ParseAbsCaptureTimeNTPMs decodes a WebRTC abs-capture-time header extension
// (8-byte or 16-byte form: a 64-bit NTP timestamp plus optional 64-bit estimated
// capture clock offset) into NTP-epoch milliseconds.
func ParseAbsCaptureTimeNTPMs(ext []byte) (int64, bool) {
	if len(ext) < 8 {
		return 0, false
	}
	raw := binary.BigEndian.Uint64(ext[:8])
	if raw == 0 {
		return 0, false
	}
	secs := raw >> 32
	frac := raw & 0xffffffff
	// Rounded conversion of the 32.32 fixed-point fraction to milliseconds.
	ntpMs := int64(secs)*1000 + int64((frac*1000+0x80000000)>>32)
	return ntpMs, true
}

// ParseSkydiveSEINTPMs extracts the exact NTP-epoch millisecond capture
// timestamp embedded by Skydive.app inside an H.264 SEI NAL unit (NAL type 6,
// payloadType 5 user_data_unregistered, UUID 768bb58b-6d65-473f-a68d-5354494d4503
// "STIME\x03").
//
// The fraction-to-millisecond conversion uses floor truncation
// (secs*1000 + (frac*1000)>>32) to match Skydive's own converter at 0x100465f8c
// bit-for-bit, because SkydiveAppSession.recentPictures (0x10029b608) validates
// input_video_capture_ntp_ms using exact 64-bit integer equality.
func ParseSkydiveSEINTPMs(nal []byte) (int64, bool) {
	if len(nal) < 2 || (nal[0]&0x1F) != naluTypeSEI {
		return 0, false
	}
	rbsp := unescapeRBSP(nal[1:])
	i := 0
	for i < len(rbsp) {
		if rbsp[i] == 0x80 && isZeroBytes(rbsp[i+1:]) {
			break
		}
		payloadType := 0
		for i < len(rbsp) && rbsp[i] == 0xff {
			payloadType += 0xff
			i++
		}
		if i >= len(rbsp) {
			break
		}
		payloadType += int(rbsp[i])
		i++

		payloadSize := 0
		for i < len(rbsp) && rbsp[i] == 0xff {
			payloadSize += 0xff
			i++
		}
		if i >= len(rbsp) {
			break
		}
		payloadSize += int(rbsp[i])
		i++

		if payloadSize < 0 || i+payloadSize > len(rbsp) {
			break
		}
		payload := rbsp[i : i+payloadSize]
		i += payloadSize

		if payloadType == 5 && len(payload) >= 24 && bytes.Equal(payload[:16], skydiveSTIME3UUID) {
			raw := binary.BigEndian.Uint64(payload[16:24])
			if raw == 0 {
				continue
			}
			secs := raw >> 32
			frac := raw & 0xffffffff
			return int64(secs)*1000 + int64((frac*1000)>>32), true
		}
	}
	return 0, false
}

// unescapeRBSP removes H.264 emulation-prevention bytes (00 00 03 -> 00 00).
func unescapeRBSP(in []byte) []byte {
	out := make([]byte, 0, len(in))
	zeros := 0
	for _, b := range in {
		if zeros >= 2 && b == 0x03 {
			zeros = 0
			continue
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

func isZeroBytes(b []byte) bool {
	for _, v := range b {
		if v != 0 {
			return false
		}
	}
	return true
}

// splitAnnexB splits a start-code delimited Annex-B buffer into NAL units
// (excluding the start codes themselves).
func splitAnnexB(buf []byte) [][]byte {
	var out [][]byte
	i := 0
	for {
		start, scLen := nextStartCode(buf, i)
		if start < 0 {
			break
		}
		body := start + scLen
		next, _ := nextStartCode(buf, body)
		if next < 0 {
			if body < len(buf) {
				out = append(out, buf[body:])
			}
			break
		}
		if next > body {
			out = append(out, buf[body:next])
		}
		i = next
	}
	return out
}

// nextStartCode finds the next 0x000001 or 0x00000001 start code at/after from.
// It returns the offset of the start code and its length, or (-1, 0).
func nextStartCode(buf []byte, from int) (int, int) {
	for i := from; i+2 < len(buf); i++ {
		if buf[i] == 0x00 && buf[i+1] == 0x00 && buf[i+2] == 0x01 {
			if i > 0 && buf[i-1] == 0x00 {
				return i - 1, 4
			}
			return i, 3
		}
	}
	return -1, 0
}

// firstNALType returns the NAL unit type of the first NAL in an Annex-B buffer,
// or -1 when no NAL is present.
func firstNALType(annexB []byte) int {
	start, scLen := nextStartCode(annexB, 0)
	if start < 0 {
		if len(annexB) > 0 {
			return int(annexB[0] & 0x1F)
		}
		return -1
	}
	body := start + scLen
	if body >= len(annexB) {
		return -1
	}
	return int(annexB[body] & 0x1F)
}
