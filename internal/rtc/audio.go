package rtc

import (
	"bytes"
	"errors"
	"math"
	"sync"
	"time"

	"github.com/pion/rtp"
	"github.com/pion/webrtc/v4/pkg/media/oggwriter"
)

const (
	// AudioLevelURI is the RFC 6464 client-to-mixer audio level RTP header
	// extension negotiated by Skydive.app on its m=audio track. Each packet
	// carries a 1-byte voice-activity bit + level in -dBov (0 = loudest,
	// 127 = digital silence).
	AudioLevelURI = "urn:ietf:params:rtp-hdrext:ssrc-audio-level"

	defaultSpeechThresholdDBov  = 42 // -42 dBov enter threshold (speech peaks ~7..38, quiet room ~53..62)
	defaultHoldMarginDB         = 4  // hysteresis: stay active down to enterThresh + 4 dBov
	defaultNoiseMarginDB        = 10 // speech onset must be >= 10 dB louder than ambient noise floor
	defaultMinSpeechPackets     = 3  // ~60ms consecutive active packets to start
	defaultMinUtterancePackets  = 8  // ~160ms total active speech to emit
	defaultPreRollPackets       = 20 // ~400ms pre-roll (covers 80ms Opus PreSkip + soft speech onset)
	defaultSilenceHangover      = 550 * time.Millisecond
	defaultMaxUtteranceDuration = 25 * time.Second

	opusSampleRate = 48000
	opusChannels   = 2

	// Opus DTX / comfort-noise frames are 1..3 bytes; real voice packets are
	// substantially larger. Used only when RFC 6464 ssrc-audio-level is absent.
	fallbackOpusActiveMinBytes = 8

	initialNoiseFloorDBov = 60.0
	minNoiseFloorDBov     = 18.0
	maxNoiseFloorDBov     = 90.0
	noiseFloorAlphaIdle   = 0.08
	noiseFloorAlphaQuiet  = 0.03

	// Adaptive ambient-dropoff endpointing: handles louder background floors
	// (e.g. Spotify music / speaker audio / fans sitting at 24..37 dBov while
	// close-mic voice peaks at 7..15 dBov) so VAD never gets stuck open.
	recentLevelWindowPkts  = 30 // 600ms at 20ms/pkt
	dropoffMinSpeakDur     = 900 * time.Millisecond
	dropoffPeakMarginDB    = 10
	dropoffMaxBandSpreadDB = 15
	flatNoiseReleaseDur    = 2400 * time.Millisecond
	flatNoiseWindowPkts    = 60 // 1200ms
	flatNoiseMaxSpreadDB   = 12
	flatNoiseMinLevelDBov  = 22
)

// AudioVADConfig tunes voice-activity segmentation of incoming Opus RTP tracks.
// Zero values fall back to conservative defaults suited to desktop mics.
type AudioVADConfig struct {
	SpeechThresholdDBov  uint8
	NoiseMarginDB        uint8
	MinSpeechPackets     int
	MinUtterancePackets  int
	PreRollPackets       int
	SilenceHangover      time.Duration
	MaxUtteranceDuration time.Duration
}

func withAudioVADDefaults(c AudioVADConfig) AudioVADConfig {
	if c.SpeechThresholdDBov == 0 {
		c.SpeechThresholdDBov = defaultSpeechThresholdDBov
	}
	if c.NoiseMarginDB == 0 {
		c.NoiseMarginDB = defaultNoiseMarginDB
	}
	if c.MinSpeechPackets <= 0 {
		c.MinSpeechPackets = defaultMinSpeechPackets
	}
	if c.MinUtterancePackets <= 0 {
		c.MinUtterancePackets = defaultMinUtterancePackets
	}
	if c.PreRollPackets <= 0 {
		c.PreRollPackets = defaultPreRollPackets
	}
	if c.SilenceHangover <= 0 {
		c.SilenceHangover = defaultSilenceHangover
	}
	if c.MaxUtteranceDuration <= 0 {
		c.MaxUtteranceDuration = defaultMaxUtteranceDuration
	}
	return c
}

// AudioUtteranceStats summarizes one segmented speech utterance.
type AudioUtteranceStats struct {
	Packets       int
	ActivePackets int
	MinDBov       uint8
	NoiseFloor    float64
	HasLevelExt   bool
	Duration      time.Duration
	Reason        string // "silence" | "max_duration" | "eof"
}

// AudioSegmentResult is returned by audioSegmenter when an utterance closes.
type AudioSegmentResult struct {
	OggOpus []byte
	Stats   AudioUtteranceStats
}

// audioSegmenter segments an incoming Opus RTP stream into discrete speech
// utterances encoded as Ogg Opus buffers. All methods are safe for concurrent
// use (packet reader goroutine + silence watchdog timer + Reset on audio_clear).
type audioSegmenter struct {
	mu  sync.Mutex
	cfg AudioVADConfig

	// Adaptive ambient noise floor in -dBov (higher number = quieter room).
	noiseFloor float64

	// Circular pre-roll of recent packets while idle so speech onset and the
	// 80ms Opus PreSkip never clip the first syllable.
	preRoll []*rtp.Packet

	speaking       bool
	consecActive   int
	activePackets  int
	speechStartAt  time.Time
	lastActiveAt   time.Time
	utterancePkts  []*rtp.Packet
	uttMinDBov     uint8
	uttHasLevelExt bool
	recentLevels   []uint8

	// Periodic telemetry counters.
	totalPackets uint64
	winPackets   uint64
	winMinDBov   uint8
	winMaxDBov   uint8
	winVoiceHits uint64
	winHasExt    bool
}

func newAudioSegmenter(cfg AudioVADConfig) *audioSegmenter {
	return &audioSegmenter{
		cfg:        withAudioVADDefaults(cfg),
		noiseFloor: initialNoiseFloorDBov,
		uttMinDBov: 127,
		winMinDBov: 127,
	}
}

// Push feeds one RTP packet received at now with optional RFC 6464 audio-level
// metadata. It returns (started, result, err):
//   - started is true on the exact transition from idle -> speaking
//   - result is non-nil when an utterance just completed and encoded to Ogg Opus
func (s *audioSegmenter) Push(pkt *rtp.Packet, now time.Time, level uint8, voice, hasExt bool) (bool, *AudioSegmentResult, error) {
	if pkt == nil || len(pkt.Payload) == 0 {
		return false, nil, nil
	}

	cloned := cloneRTPPacket(pkt)

	s.mu.Lock()
	defer s.mu.Unlock()

	s.totalPackets++
	s.winPackets++
	if hasExt {
		s.winHasExt = true
		if level < s.winMinDBov {
			s.winMinDBov = level
		}
		if level > s.winMaxDBov {
			s.winMaxDBov = level
		}
		if voice {
			s.winVoiceHits++
		}
	}

	active := s.classifyLocked(cloned, level, hasExt, s.speaking)

	if !s.speaking {
		s.appendPreRollLocked(cloned)
		if active {
			s.consecActive++
			if s.consecActive >= s.cfg.MinSpeechPackets {
				s.speaking = true
				s.speechStartAt = now
				s.lastActiveAt = now
				s.activePackets = s.consecActive
				s.uttMinDBov = 127
				s.uttHasLevelExt = hasExt
				s.recentLevels = s.recentLevels[:0]
				if hasExt && level < s.uttMinDBov {
					s.uttMinDBov = level
					s.recentLevels = append(s.recentLevels, level)
				}
				s.utterancePkts = append(make([]*rtp.Packet, 0, len(s.preRoll)+64), s.preRoll...)
				s.preRoll = s.preRoll[:0]
				return true, nil, nil
			}
		} else {
			s.consecActive = 0
			s.updateNoiseFloorLocked(level, hasExt, noiseFloorAlphaIdle)
		}
		return false, nil, nil
	}

	// Currently inside a speech utterance.
	s.utterancePkts = append(s.utterancePkts, cloned)
	if hasExt {
		s.uttHasLevelExt = true
		if level < s.uttMinDBov {
			s.uttMinDBov = level
		}
		if level < 127 {
			s.recentLevels = append(s.recentLevels, level)
			if len(s.recentLevels) > flatNoiseWindowPkts {
				s.recentLevels = s.recentLevels[len(s.recentLevels)-flatNoiseWindowPkts:]
			}
		}
	}
	if active {
		s.activePackets++
		s.lastActiveAt = now
	} else {
		// Slowly adapt the ambient noise floor during quiet pauses inside an
		// utterance so a startup transient can never trap the segmenter open.
		s.updateNoiseFloorLocked(level, hasExt, noiseFloorAlphaQuiet)
	}

	// Adaptive endpointing over loud background floors (e.g. speakers playing
	// Spotify music at 25-37 dBov after a 7-15 dBov spoken command): once the
	// trailing 600ms stays >=10 dB quieter than the speaker's peak in a steady
	// band, finalize the utterance cleanly and adapt noiseFloor to that bed.
	if hasExt && now.Sub(s.speechStartAt) >= dropoffMinSpeakDur && len(s.recentLevels) >= recentLevelWindowPkts {
		tail := s.recentLevels[len(s.recentLevels)-recentLevelWindowPkts:]
		winLoudest, winQuietest := tail[0], tail[0]
		sum := 0
		for _, lv := range tail {
			if lv < winLoudest {
				winLoudest = lv
			}
			if lv > winQuietest {
				winQuietest = lv
			}
			sum += int(lv)
		}
		if int(winLoudest) >= int(s.uttMinDBov)+dropoffPeakMarginDB &&
			int(winQuietest-winLoudest) <= dropoffMaxBandSpreadDB {
			s.setNoiseFloorLocked(float64(sum) / float64(len(tail)))
			res, err := s.finishLocked(now, "ambient_dropoff")
			return false, res, err
		}
	}

	// Safety valve for pure steady ambient hum/music that tripped speech_start
	// before noiseFloor calibrated (no vocal peak, flat band for >=2.4s):
	// calibrate noiseFloor to the bed and drop the non-speech noise cleanly.
	if hasExt && now.Sub(s.speechStartAt) >= flatNoiseReleaseDur && len(s.recentLevels) >= flatNoiseWindowPkts {
		winLoudest, winQuietest := s.recentLevels[0], s.recentLevels[0]
		sum := 0
		for _, lv := range s.recentLevels {
			if lv < winLoudest {
				winLoudest = lv
			}
			if lv > winQuietest {
				winQuietest = lv
			}
			sum += int(lv)
		}
		if int(winLoudest) >= flatNoiseMinLevelDBov &&
			int(winQuietest-winLoudest) <= flatNoiseMaxSpreadDB &&
			int(winLoudest)-int(s.uttMinDBov) < dropoffPeakMarginDB {
			s.setNoiseFloorLocked(float64(sum) / float64(len(s.recentLevels)))
			s.speaking = false
			s.consecActive = 0
			s.activePackets = 0
			s.utterancePkts = nil
			s.recentLevels = nil
			s.uttMinDBov = 127
			s.uttHasLevelExt = false
			return false, nil, nil
		}
	}

	if now.Sub(s.lastActiveAt) >= s.cfg.SilenceHangover {
		res, err := s.finishLocked(now, "silence")
		return false, res, err
	}
	if now.Sub(s.speechStartAt) >= s.cfg.MaxUtteranceDuration {
		res, err := s.finishLocked(now, "max_duration")
		return false, res, err
	}
	return false, nil, nil
}

// CheckSilence finalizes an in-flight utterance if SilenceHangover has elapsed
// since the last active packet even when the sender stopped transmitting RTP
// packets completely (e.g., muted or DTX-paused mic).
func (s *audioSegmenter) CheckSilence(now time.Time) (*AudioSegmentResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.speaking {
		return nil, nil
	}
	if now.Sub(s.lastActiveAt) >= s.cfg.SilenceHangover {
		return s.finishLocked(now, "silence")
	}
	if now.Sub(s.speechStartAt) >= s.cfg.MaxUtteranceDuration {
		return s.finishLocked(now, "max_duration")
	}
	return nil, nil
}

// Flush finalizes any in-flight utterance on stream EOF.
func (s *audioSegmenter) Flush(now time.Time) (*AudioSegmentResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.speaking {
		return nil, nil
	}
	return s.finishLocked(now, "eof")
}

// Reset discards any buffered or in-progress audio (invoked on audio_clear).
func (s *audioSegmenter) Reset() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.speaking = false
	s.consecActive = 0
	s.activePackets = 0
	s.utterancePkts = nil
	s.recentLevels = nil
	s.preRoll = nil
	s.uttMinDBov = 127
	s.uttHasLevelExt = false
}

// TakeWindowStats returns periodic diagnostics once per interval packets so
// wire traces record live mic levels without flooding disk.
func (s *audioSegmenter) TakeWindowStats(every uint64) (map[string]any, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if every == 0 || s.winPackets < every {
		return nil, false
	}
	out := map[string]any{
		"total_packets": s.totalPackets,
		"window_pkts":   s.winPackets,
		"has_level_ext": s.winHasExt,
		"min_dbov":      s.winMinDBov,
		"max_dbov":      s.winMaxDBov,
		"voice_hits":    s.winVoiceHits,
		"noise_floor":   math.Round(s.noiseFloor*10) / 10,
		"speaking":      s.speaking,
	}
	s.winPackets = 0
	s.winMinDBov = 127
	s.winMaxDBov = 0
	s.winVoiceHits = 0
	s.winHasExt = false
	return out, true
}

func (s *audioSegmenter) classifyLocked(pkt *rtp.Packet, level uint8, hasExt, speaking bool) bool {
	if hasExt {
		if level >= 127 {
			return false
		}
		// Skydive's WebRTC stack sets RFC 6464's voice-activity bit to true on
		// 100% of packets (even silent 55-60 dBov room tone), so classify
		// strictly from -dBov energy with Schmitt-trigger hysteresis.
		enterThresh := math.Min(float64(s.cfg.SpeechThresholdDBov), s.noiseFloor-float64(s.cfg.NoiseMarginDB))
		if !speaking {
			return float64(level) <= enterThresh
		}
		holdThresh := math.Min(float64(s.cfg.SpeechThresholdDBov+defaultHoldMarginDB), s.noiseFloor-math.Max(6.0, float64(s.cfg.NoiseMarginDB)-4.0))
		return float64(level) <= holdThresh
	}
	// Fallback when RFC 6464 ssrc-audio-level was not negotiated: treat
	// non-DTX Opus payloads (> 8 bytes) as active.
	return len(pkt.Payload) > fallbackOpusActiveMinBytes
}

func (s *audioSegmenter) updateNoiseFloorLocked(level uint8, hasExt bool, alpha float64) {
	if !hasExt || level >= 127 {
		return
	}
	s.setNoiseFloorLocked((1.0-alpha)*s.noiseFloor + alpha*float64(level))
}

func (s *audioSegmenter) setNoiseFloorLocked(nf float64) {
	if nf < minNoiseFloorDBov {
		nf = minNoiseFloorDBov
	}
	if nf > maxNoiseFloorDBov {
		nf = maxNoiseFloorDBov
	}
	s.noiseFloor = nf
}

func (s *audioSegmenter) appendPreRollLocked(pkt *rtp.Packet) {
	if s.cfg.PreRollPackets <= 0 {
		return
	}
	if len(s.preRoll) >= s.cfg.PreRollPackets {
		copy(s.preRoll, s.preRoll[1:])
		s.preRoll[len(s.preRoll)-1] = pkt
		return
	}
	s.preRoll = append(s.preRoll, pkt)
}

func (s *audioSegmenter) finishLocked(now time.Time, reason string) (*AudioSegmentResult, error) {
	pkts := s.utterancePkts
	active := s.activePackets
	start := s.speechStartAt
	minDBov := s.uttMinDBov
	hasExt := s.uttHasLevelExt
	nf := s.noiseFloor

	s.speaking = false
	s.consecActive = 0
	s.activePackets = 0
	s.utterancePkts = nil
	s.recentLevels = nil
	s.uttMinDBov = 127
	s.uttHasLevelExt = false

	if active < s.cfg.MinUtterancePackets || len(pkts) == 0 {
		return nil, nil
	}

	oggBytes, err := encodeOggOpus(pkts)
	if err != nil {
		return nil, err
	}
	dur := now.Sub(start)
	if dur < 0 {
		dur = 0
	}
	return &AudioSegmentResult{
		OggOpus: oggBytes,
		Stats: AudioUtteranceStats{
			Packets:       len(pkts),
			ActivePackets: active,
			MinDBov:       minDBov,
			NoiseFloor:    math.Round(nf*10) / 10,
			HasLevelExt:   hasExt,
			Duration:      dur,
			Reason:        reason,
		},
	}, nil
}

// encodeOggOpus wraps a slice of Opus RTP packets into a complete, self-contained
// Ogg Opus container (including BOS OpusHead, OpusTags, data pages, and EOS)
// suitable for ffmpeg / OpenAI /v1/audio/transcriptions.
func encodeOggOpus(pkts []*rtp.Packet) ([]byte, error) {
	if len(pkts) == 0 {
		return nil, errors.New("rtc: no opus packets to encode")
	}
	var buf bytes.Buffer
	w, err := oggwriter.NewWriter(
		&buf,
		oggwriter.WithSampleRate(opusSampleRate),
		oggwriter.WithChannelCount(opusChannels),
	)
	if err != nil {
		return nil, err
	}

	ssrc := pkts[0].SSRC
	if ssrc == 0 {
		ssrc = 1
	}
	track, err := w.NewTrack(ssrc)
	if err != nil {
		_ = w.Close()
		return nil, err
	}

	wrote := 0
	for _, pkt := range pkts {
		if pkt == nil || len(pkt.Payload) == 0 {
			continue
		}
		// Normalize SSRC onto the single logical Ogg track so an SSRC switch
		// mid-utterance never fails WriteRTP.
		p := *pkt
		p.SSRC = ssrc
		if err := track.WriteRTP(&p); err != nil {
			// Skip malformed/non-Opus comfort packets rather than losing the utterance.
			continue
		}
		wrote++
	}
	if err := w.Close(); err != nil {
		return nil, err
	}
	if wrote == 0 || buf.Len() == 0 {
		return nil, errors.New("rtc: no valid opus packets encoded")
	}
	return buf.Bytes(), nil
}

func cloneRTPPacket(pkt *rtp.Packet) *rtp.Packet {
	cp := *pkt
	if len(pkt.Payload) > 0 {
		cp.Payload = append([]byte(nil), pkt.Payload...)
	}
	cp.Extensions = nil
	return &cp
}

// parseAudioLevelExt extracts RFC 6464 (Voice, Level) from an RTP packet's
// negotiated ssrc-audio-level header extension.
func parseAudioLevelExt(pkt *rtp.Packet, extID uint8) (level uint8, voice bool, ok bool) {
	if pkt == nil || extID == 0 {
		return 127, false, false
	}
	raw := pkt.GetExtension(extID)
	if len(raw) == 0 {
		return 127, false, false
	}
	var ext rtp.AudioLevelExtension
	if err := ext.Unmarshal(raw); err != nil {
		return 127, false, false
	}
	return ext.Level, ext.Voice, true
}
