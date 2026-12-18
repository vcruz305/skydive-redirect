// Package bridge connects the SkydiveEvents/1 data channel to a local
// OpenAI-compatible VLM/LLM endpoint. It receives input.text.append events,
// drives a bounded computer-use loop, and emits computer.label.updated /
// computer.commands batches back to the Skydive client.
package bridge

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/vcruz305/skydive-redirect/internal/protocol"
)

// VisionMode controls whether screen frames are attached to model requests.
type VisionMode string

const (
	// VisionAuto starts with vision enabled and disables it for the session if
	// the endpoint rejects image content with HTTP 400/422.
	VisionAuto VisionMode = "auto"
	// VisionOn always attaches the latest frame when one is available.
	VisionOn VisionMode = "on"
	// VisionOff never attaches frames (text-only agent).
	VisionOff VisionMode = "off"
)

// Config configures a Session.
type Config struct {
	OpenAIBaseURL   string              // e.g. http://127.0.0.1:8889/v1
	OpenAIAPIKey    string              // default "local-emulator"
	Model           string              // if empty, auto-discover first model from GET /models
	VisionMode      VisionMode          // auto|on|off
	VisionGrid      bool                // opt-in 100px pixel coordinate grid overlay (default false)
	VisionMaxWidth  int                 // optional max width for full-screen vision JPEG (0 = native; 832 cuts ViT latency ~2.4x)
	ReasoningEffort string              // optional reasoning_effort field (e.g. "off", "low", "high"; empty omits field)
	CoordSpace      CoordSpace          // "pixels" (default in Config for tests) or "normalized_1000" (CLI default)
	MockActions     bool                // deterministic test mode (no LLM call)
	MaxSteps        int                 // max agent turns per user prompt (default 8)
	SystemPrompt    string              // optional override
	TraceWriter     io.Writer           // optional JSONL wire logger
	WindowLister    func() []WindowInfo // optional override for live macOS window-to-display map (defaults to ListOSWindows when SessionOpenDelay >= 0)

	// OpenAI-compatible speech-to-text endpoint for incoming Skydive mic audio
	// (e.g. whisper.cpp, mlx-whisper, or moonshine). Empty disables STT.
	STTBaseURL string
	STTAPIKey  string
	STTModel   string

	// Bootstrap carries the session-restore hints Skydive.app put in its
	// POST /realtime/sd offer. They are echoed inside session.created.session,
	// which Skydive verifies before accepting the session.
	Bootstrap protocol.SessionBootstrap

	// SessionOpenDelay is how long HandleOpen waits before sending
	// session.created. Sending it within ~2ms of HTTP 201 races Skydive's
	// setRemoteDescription / TransceiverPeer state transition (0 open ->
	// 1 appStarting), and Skydive then drops the DataChannel. 0 means the
	// default 50ms; a negative value skips the wait entirely (unit tests).
	SessionOpenDelay time.Duration
}

// Transport is the outbound half of the DataChannel plus frame access.
type Transport interface {
	SendText(msg []byte) error
	LatestFrameJPEG(ctx context.Context) ([]byte, error)
}

// videoFreshnessProvider is the optional half of a transport that can report
// the capture time of the newest video frame. rtc.Peer implements it; test
// doubles need not, which keeps every existing mock transport valid.
type videoFreshnessProvider interface {
	LatestVideoCaptureNTPMs() (int64, bool)
	WaitForVideoFrame(ctx context.Context, timeout time.Duration) bool
}

const (
	defaultMaxSteps      = 8
	defaultAPIKey        = "local-emulator"
	defaultBaseURL       = "http://127.0.0.1:8889/v1"
	mockResultTimeout    = 5 * time.Second
	commandResultTimeout = 30 * time.Second

	// mockStopResultTimeout is how long the mock turn waits for the stop
	// command's own result before reporting success anyway.
	mockStopResultTimeout = 500 * time.Millisecond

	// resultsQuietPeriod is the gap after a per-command result that ends the
	// batch when the remaining ids never arrive.
	resultsQuietPeriod = 250 * time.Millisecond

	// firstVideoFrameWait bounds how long a turn waits for Skydive's first
	// H.264 frame so input_video_capture_ntp_ms matches Skydive's recentPictures
	// and ±50ms freshness window.
	firstVideoFrameWait = 5 * time.Second

	labelID                  = "assistant"
	maxLabelBytes            = 200
	resultsHistoryLimitBytes = 4000

	// defaultSessionOpenDelay lets Skydive's TransceiverPeer transition from
	// state 0 (open) to 1 (appStarting)/2 (appReady) before session.created
	// arrives; otherwise the app closes the DataChannel immediately.
	defaultSessionOpenDelay = 50 * time.Millisecond

	// desktopContextHeader prefixes Skydive's session.context when it is folded
	// into the model's system prompt.
	desktopContextHeader = "\n\nDesktop context from Skydive:\n"

	// maxInitialPromptDelay caps the settle wait before the offer-supplied
	// prompt starts its turn, so a long SessionOpenDelay never stalls it.
	maxInitialPromptDelay = 50 * time.Millisecond
)

// Session owns one Skydive realtime session's bridge state.
type Session struct {
	sessionID string
	transport Transport
	cfg       Config
	client    *openAIClient
	stt       *sttClient
	sttMu     sync.Mutex

	openOnce sync.Once

	mu      sync.Mutex
	closed  bool
	closing bool // set on inbound session.close to drop trailing STT bursts
	ctx     context.Context
	cancel  context.CancelFunc
	wg      sync.WaitGroup

	turnCancel      context.CancelFunc
	turnDone        chan struct{}
	resultCh        chan []byte
	activeTurnText  string
	activeTurnAt    time.Time
	activeTurnVoice bool
	activeTurnActed bool

	batchSeq        int
	visionDisabled  bool
	model           string
	modelOwner      string
	turnMemory      []turnRecord
	lastUserInputAt time.Time

	traceMu sync.Mutex
}

const maxTurnMemory = 6

// turnRecord stores a compact summary of a completed or interrupted turn so
// follow-up commands in the same session (e.g. "Open Spotify" -> "Press play")
// retain context instead of starting amnesiac.
type turnRecord struct {
	At           time.Time
	Prompt       string
	Labels       []string
	LaunchedApps []string
	Completed    bool
}

func (s *Session) recordTurnMemory(rec turnRecord) {
	if strings.TrimSpace(rec.Prompt) == "" {
		return
	}
	if rec.At.IsZero() {
		rec.At = time.Now()
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.turnMemory = append(s.turnMemory, rec)
	if len(s.turnMemory) > maxTurnMemory {
		s.turnMemory = s.turnMemory[len(s.turnMemory)-maxTurnMemory:]
	}
}

func (s *Session) recentTurnsNote() (note string, recentApps map[string]bool) {
	s.mu.Lock()
	snap := append([]turnRecord(nil), s.turnMemory...)
	s.mu.Unlock()
	recentApps = make(map[string]bool)
	if len(snap) == 0 {
		return "", recentApps
	}
	now := time.Now()
	var b strings.Builder
	b.WriteString("Recent session history (earlier turns in this same session):\n")
	for i, tr := range snap {
		age := int(now.Sub(tr.At).Seconds())
		if age < 0 {
			age = 0
		}
		status := "interrupted/in-progress"
		if tr.Completed {
			status = "completed"
		}
		fmt.Fprintf(&b, "- Turn %d (%ds ago, %s): user asked %q", i+1, age, status, truncate(tr.Prompt, 120))
		if len(tr.LaunchedApps) > 0 {
			fmt.Fprintf(&b, "; launched apps: %s", strings.Join(tr.LaunchedApps, ", "))
			if now.Sub(tr.At) <= 45*time.Second {
				for _, app := range tr.LaunchedApps {
					recentApps[strings.ToLower(app)] = true
				}
			}
		}
		if len(tr.Labels) > 0 {
			last := tr.Labels[len(tr.Labels)-1]
			fmt.Fprintf(&b, "; last action: %q", truncate(last, 100))
		}
		b.WriteByte('\n')
	}
	return strings.TrimRight(b.String(), "\n"), recentApps
}

// NewSession creates a session. The caller must call HandleOpen then feed
// inbound DataChannel payloads to HandleMessage.
func NewSession(sessionID string, transport Transport, cfg Config) *Session {
	if cfg.MaxSteps <= 0 {
		cfg.MaxSteps = defaultMaxSteps
	}
	if strings.TrimSpace(cfg.OpenAIAPIKey) == "" {
		cfg.OpenAIAPIKey = defaultAPIKey
	}
	if strings.TrimSpace(cfg.OpenAIBaseURL) == "" {
		cfg.OpenAIBaseURL = defaultBaseURL
	}
	switch cfg.VisionMode {
	case VisionAuto, VisionOn, VisionOff:
	default:
		cfg.VisionMode = VisionAuto
	}
	if cfg.SessionOpenDelay == 0 {
		cfg.SessionOpenDelay = defaultSessionOpenDelay
	}
	if cfg.WindowLister == nil && cfg.SessionOpenDelay >= 0 {
		cfg.WindowLister = ListOSWindows
	}
	switch cfg.CoordSpace {
	case CoordNormalized1000:
	default:
		cfg.CoordSpace = CoordPixels
	}
	// Skydive sends its multi-monitor layout inside the offer's session.context.
	// Folding it into the system prompt here (rather than in systemPrompt())
	// gives the local VLM the exact desktop point bounds for every turn while
	// keeping systemPrompt() as the single source of the base text.
	if desktop := strings.TrimSpace(cfg.Bootstrap.Context); desktop != "" {
		base := cfg.SystemPrompt
		if strings.TrimSpace(base) == "" {
			base = systemPromptForCoordSpace(cfg.CoordSpace)
		}
		cfg.SystemPrompt = base + desktopContextHeader + desktop
	}

	ctx, cancel := context.WithCancel(context.Background())
	s := &Session{
		sessionID: sessionID,
		transport: transport,
		cfg:       cfg,
		ctx:       ctx,
		cancel:    cancel,
	}
	s.client = newOpenAIClient(cfg.OpenAIBaseURL, cfg.OpenAIAPIKey)
	s.stt = newSTTClient(cfg.STTBaseURL, cfg.STTAPIKey, cfg.STTModel)
	return s
}

// HandleOpen emits session.created exactly once per session, after
// cfg.SessionOpenDelay so Skydive's peer state machine has settled.
func (s *Session) HandleOpen(ctx context.Context) {
	s.openOnce.Do(func() {
		if delay := s.cfg.SessionOpenDelay; delay > 0 {
			timer := time.NewTimer(delay)
			defer timer.Stop()
			select {
			case <-timer.C:
			case <-ctx.Done():
				return
			case <-s.ctx.Done():
				// Session was closed while settling; nothing to announce.
				return
			}
		}
		msg, err := protocol.MarshalSessionCreatedWithBootstrap(s.sessionID, s.cfg.Bootstrap)
		if err != nil {
			s.emitError("internal_error", err.Error())
			return
		}
		if err := s.emit(msg); err != nil {
			return
		}
		// Skydive submits the first prompt INSIDE the offer (session.input)
		// with a submission_id. Right after receiving session.created,
		// SkydiveAppSession (0x100379a0c -> 0x10029c1ec) inserts that
		// submission_id into both pendingInputs (.user) and
		// submissionDeliveries (.sent), blocking video frame capture,
		// command execution (returning "stale_context"), and the UI spinner
		// until the server sends input.accepted with client_event_id ==
		// submission_id == InitialSubmissionID and delivery ==
		// "inference_transport".
		if prompt := strings.TrimSpace(s.cfg.Bootstrap.InitialPrompt); prompt != "" {
			s.startInitialTurn(prompt)
		}
	})
}

// startInitialTurn acknowledges the offer-supplied submission (after a brief
// settle wait so Skydive finishes registering it post-session.created) and
// schedules the first turn. The wg Add happens under s.mu so it can never race
// Close's Wait.
func (s *Session) startInitialTurn(prompt string) {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return
	}
	s.wg.Add(1)
	s.mu.Unlock()

	go func() {
		defer s.wg.Done()
		if delay := s.initialPromptDelay(); delay > 0 {
			timer := time.NewTimer(delay)
			defer timer.Stop()
			select {
			case <-timer.C:
			case <-s.ctx.Done():
				return
			}
		}
		if s.isClosed() {
			return
		}
		if subID := strings.TrimSpace(s.cfg.Bootstrap.InitialSubmissionID); subID != "" {
			if msg, err := protocol.MarshalInputAccepted(subID, subID); err == nil {
				if err := s.emit(msg); err != nil {
					return
				}
			}
		}
		s.startTurn(prompt)
	}()
}

// initialPromptDelay is min(SessionOpenDelay, 50ms); a negative SessionOpenDelay
// (unit tests) skips the wait entirely.
func (s *Session) initialPromptDelay() time.Duration {
	delay := s.cfg.SessionOpenDelay
	if delay <= 0 {
		return 0
	}
	if delay > maxInitialPromptDelay {
		return maxInitialPromptDelay
	}
	return delay
}

// HandleMessage decodes and dispatches a single inbound DataChannel message.
func (s *Session) HandleMessage(ctx context.Context, data []byte) {
	s.trace("in", data)

	ev, err := protocol.ParseInboundEvent(data)
	if err != nil {
		s.emitError("bad_event", err.Error())
		return
	}

	switch {
	case ev.Type == "input.text.append":
		s.handleInputText(ev)
	case ev.Type == "computer.command.results":
		s.deliverResult(data)
	case ev.Type == "audio_clear":
		if resetter, ok := s.transport.(interface{ ResetAudioInput() }); ok {
			resetter.ResetAudioInput()
		}
	case ev.Type == "session.close":
		// Client dismissed the session: block late trailing STT turns and
		// cancel any in-flight LLM/STT work immediately.
		s.mu.Lock()
		s.closing = true
		cancel := s.turnCancel
		s.mu.Unlock()
		if cancel != nil {
			cancel()
		}
	case ev.Type == "computer.input.nack":
		s.mu.Lock()
		s.lastUserInputAt = time.Now()
		s.mu.Unlock()
	case ev.Type == "telemetry.report",
		ev.Type == "tool.result.submit",
		strings.HasPrefix(ev.Type, "memory."):
		// Traced above; intentionally ignored.
	default:
		// Unknown event types are traced and ignored so the client never stalls.
	}
}

// cancelActiveTurn stops any currently running turn without closing the whole
// session (used on inbound session.close).
func (s *Session) cancelActiveTurn() {
	s.mu.Lock()
	cancel := s.turnCancel
	s.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

// Close cancels any in-flight turn and waits for bridge goroutines to exit.
func (s *Session) Close() {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		s.wg.Wait()
		return
	}
	s.closed = true
	turnCancel := s.turnCancel
	cancel := s.cancel
	s.mu.Unlock()

	if turnCancel != nil {
		turnCancel()
	}
	cancel()
	s.wg.Wait()
}

func (s *Session) handleInputText(ev *protocol.InboundEvent) {
	clientEventID := ev.EventID
	if clientEventID == "" {
		clientEventID = ev.ClientEventID
	}
	if clientEventID == "" {
		clientEventID = ev.ID
	}
	if clientEventID == "" {
		clientEventID = "evt_unknown"
	}

	if msg, err := protocol.MarshalInputAccepted(clientEventID, ev.SubmissionID); err == nil {
		_ = s.emit(msg)
	}

	prompt := ev.Text
	if strings.TrimSpace(prompt) == "" {
		prompt = ev.Message
	}
	s.startTurn(prompt)
}

const voiceCoalesceWindow = 4500 * time.Millisecond

// HandleAudioUtterance transcribes one segmented microphone utterance (Ogg
// Opus) via the configured STT endpoint and, if speech was recognized, feeds
// the transcript into the normal computer-use turn loop. Rapid multi-clause
// pauses during dictation (before Step 0 has executed an action) are coalesced
// into a single combined prompt instead of cancelling and discarding earlier clauses.
func (s *Session) HandleAudioUtterance(ctx context.Context, oggOpus []byte, duration time.Duration) {
	if len(oggOpus) == 0 {
		return
	}
	s.mu.Lock()
	if s.closed || s.closing || s.stt == nil {
		s.mu.Unlock()
		return
	}
	s.wg.Add(1)
	s.mu.Unlock()
	defer s.wg.Done()

	// Preserve chronological ordering if two utterances finish back-to-back.
	s.sttMu.Lock()
	defer s.sttMu.Unlock()

	reqCtx := s.ctx
	if ctx != nil && ctx.Err() != nil {
		return
	}

	t0 := time.Now()
	transcript, err := s.stt.Transcribe(reqCtx, oggOpus, "utterance.ogg")
	elapsedMs := time.Since(t0).Milliseconds()
	if err != nil {
		if reqCtx.Err() == nil {
			if b, merr := json.Marshal(map[string]any{
				"type":        "voice_stt_error",
				"error":       err.Error(),
				"audio_bytes": len(oggOpus),
				"duration_ms": duration.Milliseconds(),
				"stt_ms":      elapsedMs,
			}); merr == nil {
				s.trace("meta", b)
			}
		}
		return
	}

	if b, merr := json.Marshal(map[string]any{
		"type":        "voice_transcript",
		"text":        transcript,
		"audio_bytes": len(oggOpus),
		"duration_ms": duration.Milliseconds(),
		"stt_ms":      elapsedMs,
	}); merr == nil {
		s.trace("meta", b)
	}

	s.mu.Lock()
	closedOrClosing := s.closed || s.closing
	combined := transcript
	if !closedOrClosing && transcript != "" &&
		s.activeTurnVoice && !s.activeTurnActed &&
		s.activeTurnText != "" && time.Since(s.activeTurnAt) <= voiceCoalesceWindow &&
		shouldCoalesceVoice(s.activeTurnText, transcript) {
		combined = s.activeTurnText + " " + transcript
	}
	s.mu.Unlock()

	if transcript == "" || closedOrClosing {
		return
	}

	s.sendLabel("Heard: " + combined)
	s.startTurnWithSource(combined, true)
}

func (s *Session) markTurnActed() {
	s.mu.Lock()
	s.activeTurnActed = true
	s.mu.Unlock()
}

// shouldCoalesceVoice prevents a tiny 1-word startup noise artifact (e.g.
// "Rich.") from being glued onto a fresh standalone command ("Open up Spotify."),
// while still merging real multi-clause dictation ("Open Notes." + "And create
// a new note.", or "Open up the." + "Old church basement and press play.").
func shouldCoalesceVoice(prev, next string) bool {
	prevWords := strings.Fields(strings.TrimSpace(prev))
	nextWords := strings.Fields(strings.TrimSpace(next))
	if len(prevWords) == 0 || len(nextWords) == 0 {
		return false
	}
	if len(prevWords) == 1 {
		firstNext := strings.ToLower(strings.Trim(nextWords[0], ".,!?;:"))
		switch firstNext {
		case "open", "click", "press", "pause", "play", "close", "quit", "switch", "go", "scroll", "type", "search", "find", "start", "stop":
			return false
		}
	}
	return true
}

// startTurn cancels any previous in-flight turn and serializes the new one
// behind it. The turn goroutine is tracked by s.wg so Close() never leaks.
func (s *Session) startTurn(prompt string) {
	s.startTurnWithSource(prompt, false)
}

func (s *Session) startTurnWithSource(prompt string, fromVoice bool) {
	s.mu.Lock()
	if s.closed || s.closing {
		s.mu.Unlock()
		return
	}
	prevCancel, prevDone := s.turnCancel, s.turnDone
	turnCtx, turnCancel := context.WithCancel(s.ctx)
	done := make(chan struct{})
	s.turnCancel = turnCancel
	s.turnDone = done
	s.activeTurnText = strings.TrimSpace(prompt)
	s.activeTurnAt = time.Now()
	s.activeTurnVoice = fromVoice
	s.activeTurnActed = false
	s.wg.Add(1)
	s.mu.Unlock()

	if prevCancel != nil {
		prevCancel()
	}

	go func() {
		defer s.wg.Done()
		defer close(done)
		defer turnCancel()

		if prevDone != nil {
			select {
			case <-prevDone:
			case <-turnCtx.Done():
				return
			}
		}
		s.runTurn(turnCtx, prompt)
	}()
}

func (s *Session) runTurn(ctx context.Context, prompt string) {
	results := make(chan []byte, 16)

	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return
	}
	s.resultCh = results
	s.mu.Unlock()

	defer func() {
		s.mu.Lock()
		if s.resultCh == results {
			s.resultCh = nil
		}
		s.mu.Unlock()
	}()

	if ctx.Err() != nil {
		return
	}
	if s.cfg.MockActions {
		s.runMockTurn(ctx, prompt, results)
		return
	}
	s.runOpenAITurn(ctx, prompt, results)
}

// runMockTurn is the deterministic mode used by tests and by --mock-actions.
// It moves the cursor to a fixed desktop point, sleeps, and stops — the
// smallest sequence that exercises Skydive's command decoder end to end.
//
// Each batch is stamped with the newest video frame's NTP capture time and the
// turn waits for EVERY command result in the batch, because Skydive emits one
// computer.command.results event per command.
func (s *Session) runMockTurn(ctx context.Context, prompt string, results <-chan []byte) {
	s.waitForFirstVideoFrame(ctx)
	s.sendLabel("Local emulator connected")

	seq, expected, err := s.sendActions([]map[string]any{
		{"type": "computer.move", "x": map[string]any{"absolute": 300}, "y": map[string]any{"absolute": 300}},
		{"type": "computer.sleep", "ms": 200},
	})
	if err != nil {
		return
	}

	// Wait for EVERY command id in the batch (Skydive sends one results event
	// per command). A partial batch still lets the turn continue rather than
	// stalling forever on a client that under-reports.
	got, complete := waitForBatchResults(ctx, results, seq, expected, mockResultTimeout)
	if len(got) == 0 || ctx.Err() != nil {
		return
	}
	_ = complete

	stopSeq, stopExpected, err := s.sendActions([]map[string]any{{"type": "computer.stop"}})
	if err != nil {
		return
	}
	// The turn is finished either way; do not stall on the stop's result.
	_, _ = waitForBatchResults(ctx, results, stopSeq, stopExpected, mockStopResultTimeout)
	if ctx.Err() != nil {
		return
	}
	s.sendLabel("Local emulator mock OK")
}

// waitForFirstVideoFrame gives a real RTC transport a chance to deliver its
// first H.264 frame before commands are fired. Skydive skips any command whose
// input_video_capture_ntp_ms is missing or stale, and freshness is only
// checkable once the first frame exists. Unit tests use a fake transport
// without freshness support (and a negative SessionOpenDelay), so this is a
// no-op there.
func (s *Session) waitForFirstVideoFrame(ctx context.Context) {
	if s.cfg.SessionOpenDelay < 0 {
		return
	}
	vp, ok := s.transport.(videoFreshnessProvider)
	if !ok {
		return
	}
	vp.WaitForVideoFrame(ctx, firstVideoFrameWait)
}

// currentVideoCaptureNTPMs is the timestamp stamped on every CommandUpdate: the
// newest received video frame's capture time when the transport can report one,
// otherwise the current NTP clock.
func (s *Session) currentVideoCaptureNTPMs() int64 {
	if vp, ok := s.transport.(videoFreshnessProvider); ok {
		if ts, fromAbs := vp.LatestVideoCaptureNTPMs(); ts > 0 {
			_ = fromAbs
			return ts
		}
	}
	return protocol.NowNTPMs()
}

func (s *Session) deliverResult(data []byte) {
	s.mu.Lock()
	ch := s.resultCh
	s.mu.Unlock()
	if ch == nil {
		return
	}
	payload := append([]byte(nil), data...)
	select {
	case ch <- payload:
	default:
		// Never block the DataChannel read loop on a slow turn.
	}
}

func (s *Session) sendLabel(title string) {
	if strings.TrimSpace(title) == "" {
		return
	}
	msg, err := protocol.MarshalLabelUpdated(labelID, truncate(title, maxLabelBytes))
	if err != nil {
		return
	}
	_ = s.emit(msg)
}

// sendActions emits one computer.commands batch with monotonic batch_seq and
// ids of the form cmd_<batch_seq>_<index>. Actions are translated through
// normalizeActions first, so both mock mode and LLM mode always emit 100%
// Skydive-valid "computer.*" commands.
//
// Every update carries input_video_capture_ntp_ms: Skydive's isActionFresh
// (0x1004602a8) silently skips the whole batch with code "stale_context" when
// the key is missing or < 1. The expected command ids are returned so callers
// can wait for all of them.
func (s *Session) sendActions(actions []map[string]any) (int, []string, error) {
	actions = normalizeActions(actions)
	if len(actions) == 0 {
		s.mu.Lock()
		seq := s.batchSeq
		s.mu.Unlock()
		return seq, nil, nil
	}
	seq := s.nextBatchSeq()
	captureNTPMs := s.currentVideoCaptureNTPMs()
	if captureNTPMs < 1 {
		captureNTPMs = protocol.NowNTPMs()
	}
	updates := make([]protocol.CommandUpdate, 0, len(actions))
	expected := make([]string, 0, len(actions))
	for i, action := range actions {
		id := fmt.Sprintf("cmd_%d_%d", seq, i+1)
		updates = append(updates, protocol.CommandUpdate{
			Op:                     "ready",
			ID:                     id,
			Command:                action,
			InputVideoCaptureNTPMs: captureNTPMs,
		})
		expected = append(expected, id)
	}
	msg, err := protocol.MarshalComputerCommands(seq, updates)
	if err != nil {
		return seq, expected, err
	}
	if err := s.emit(msg); err != nil {
		s.emitError("transport_error", err.Error())
		return seq, expected, err
	}
	return seq, expected, nil
}

func (s *Session) nextBatchSeq() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.batchSeq++
	return s.batchSeq
}

// computerCommandPrefix is the mandatory prefix on every command.type.
// Skydive.app checks hasPrefix("computer.") (0x100b9b304) and otherwise throws
// "Unsupported Skydive command ...", dropping the DataChannel.
const computerCommandPrefix = "computer."

// normalizeActions rewrites model-facing action maps into the exact command
// schemas Skydive.app decodes, dropping entries that have no valid wire form.
// Passing already-normalized "computer.*" commands through is a no-op, so the
// translator is safe to apply on every path (mock mode and LLM mode).
func normalizeActions(actions []map[string]any) []map[string]any {
	out, _ := normalizeActionsWithDropped(actions)
	return out
}

// normalizeActionsWithDropped translates actions into Skydive wire commands
// and also returns the count of non-nil input actions that had no valid wire
// form so the agent loop can warn the model instead of failing silently.
func normalizeActionsWithDropped(actions []map[string]any) ([]map[string]any, int) {
	out := make([]map[string]any, 0, len(actions))
	dropped := 0
	for _, action := range actions {
		if action == nil {
			continue
		}
		expanded := normalizeAction(action)
		if len(expanded) == 0 {
			dropped++
			continue
		}
		out = append(out, expanded...)
	}
	if len(out) == 0 {
		return nil, dropped
	}
	return out, dropped
}

// normalizeAction expands one action into zero or more wire commands. Clicks
// and drags that carry coordinates expand into a preceding computer.move,
// because Skydive's computer.click acts at the CURRENT cursor position.
func normalizeAction(action map[string]any) []map[string]any {
	rawType := strings.ToLower(strings.TrimSpace(strOr(action["type"], "")))
	if rawType == "" {
		return nil
	}
	name := strings.TrimPrefix(rawType, computerCommandPrefix)

	switch name {
	case "move":
		xVal, yVal, _ := extractPointSpec(action)
		return []map[string]any{{
			"type": "computer.move",
			"x":    xVal,
			"y":    yVal,
		}}
	case "click", "left_click", "leftclick":
		clicks := intOr(action["clicks"], intOr(action["count"], 1))
		if clicks < 1 {
			clicks = 1
		}
		if clicks > 3 {
			clicks = 3
		}
		btn := strOr(action["button"], "left")
		out := make([]map[string]any, 0, clicks*2)
		if xVal, yVal, ok := extractPointSpec(action); ok {
			out = append(out, map[string]any{
				"type": "computer.move",
				"x":    xVal,
				"y":    yVal,
			})
		}
		for i := 0; i < clicks; i++ {
			if i > 0 {
				out = append(out, map[string]any{"type": "computer.sleep", "ms": 60.0})
			}
			out = append(out, map[string]any{
				"type":   "computer.click",
				"button": btn,
			})
		}
		return out
	case "double_click", "doubleclick", "dblclick":
		out := make([]map[string]any, 0, 4)
		if xVal, yVal, ok := extractPointSpec(action); ok {
			out = append(out, map[string]any{
				"type": "computer.move",
				"x":    xVal,
				"y":    yVal,
			})
		}
		btn := strOr(action["button"], "left")
		out = append(out,
			map[string]any{"type": "computer.click", "button": btn},
			map[string]any{"type": "computer.sleep", "ms": 60.0},
			map[string]any{"type": "computer.click", "button": btn},
		)
		return out
	case "right_click", "rightclick":
		out := make([]map[string]any, 0, 2)
		if xVal, yVal, ok := extractPointSpec(action); ok {
			out = append(out, map[string]any{
				"type": "computer.move",
				"x":    xVal,
				"y":    yVal,
			})
		}
		out = append(out, map[string]any{
			"type":   "computer.click",
			"button": "right",
		})
		return out
	case "drag":
		out := make([]map[string]any, 0, 3)
		// Support both {"x","y"} and {"from_x","from_y","to_x","to_y"} / {"start_x",...}.
		if hasKeyPair(action, "from_x", "from_y") {
			out = append(out, map[string]any{
				"type": "computer.move",
				"x":    axisSpec(action["from_x"]),
				"y":    axisSpec(action["from_y"]),
			})
		} else if hasKeyPair(action, "start_x", "start_y") {
			out = append(out, map[string]any{
				"type": "computer.move",
				"x":    axisSpec(action["start_x"]),
				"y":    axisSpec(action["start_y"]),
			})
		} else if xVal, yVal, ok := extractPointSpec(action); ok {
			out = append(out, map[string]any{
				"type": "computer.move",
				"x":    xVal,
				"y":    yVal,
			})
		}
		out = append(out, map[string]any{
			"type":   "computer.drag",
			"button": strOr(action["button"], "left"),
		})
		if hasKeyPair(action, "to_x", "to_y") {
			out = append(out,
				map[string]any{
					"type": "computer.move",
					"x":    axisSpec(action["to_x"]),
					"y":    axisSpec(action["to_y"]),
				},
				map[string]any{"type": "computer.release"},
			)
		} else if hasKeyPair(action, "end_x", "end_y") {
			out = append(out,
				map[string]any{
					"type": "computer.move",
					"x":    axisSpec(action["end_x"]),
					"y":    axisSpec(action["end_y"]),
				},
				map[string]any{"type": "computer.release"},
			)
		}
		return out
	case "scroll":
		// Both dx and dy are required ints.
		return []map[string]any{{
			"type": "computer.scroll",
			"dx":   intOr(action["dx"], 0),
			"dy":   intOr(action["dy"], 0),
		}}
	case "text", "type":
		text := extractTextPayload(action)
		if text == "" {
			return nil
		}
		// macOS CGEventKeyboardSetUnicodeString ignores or mangles '\n' in
		// apps like Apple Notes. Expand multiline text into alternating
		// computer.text segments and real computer.press("return") keystrokes.
		normText := strings.ReplaceAll(text, "\r\n", "\n")
		normText = strings.ReplaceAll(normText, "\r", "\n")
		if !strings.Contains(normText, "\n") {
			return []map[string]any{{"type": "computer.text", "text": text}}
		}
		lines := strings.Split(normText, "\n")
		out := make([]map[string]any, 0, len(lines)*2)
		for i, line := range lines {
			if line != "" {
				out = append(out, map[string]any{"type": "computer.text", "text": line})
			}
			if i < len(lines)-1 {
				out = append(out, map[string]any{"type": "computer.press", "key": "return"})
			}
		}
		if len(out) == 0 {
			return nil
		}
		return out
	case "press", "hold":
		return normalizeKeyAction(name, action)
	case "keydown", "key_down":
		return normalizeKeyAction("hold", action)
	case "keyup", "key_up":
		return []map[string]any{{"type": "computer.release"}}
	case "hotkey", "shortcut":
		return normalizeHotkeyAction(action)
	case "sleep":
		return []map[string]any{{"type": "computer.sleep", "ms": extractSleepMs(action, 200)}}
	case "wait":
		// computer.wait takes an absolute "timestamp"; "ms" belongs to sleep.
		if ts, ok := action["timestamp"]; ok && ts != nil {
			return []map[string]any{{"type": "computer.wait", "timestamp": floatOr(ts, 0)}}
		}
		return []map[string]any{{"type": "computer.sleep", "ms": extractSleepMs(action, 200)}}
	case "stop", "hangup", "release":
		return []map[string]any{{"type": "computer." + name}}
	}

	// Unknown name: only commands Skydive already understands may pass through.
	if strings.HasPrefix(rawType, computerCommandPrefix) {
		return []map[string]any{action}
	}
	return nil
}

// skydiveNamedKeys are the non-character key names accepted in Skydive's
// computer.press / computer.hold "key" field (recovered from 0x1003fc0..0x1004c00).
var skydiveNamedKeys = map[string]string{
	"cmd":           "cmd",
	"command":       "command",
	"⌘":             "cmd",
	"meta":          "cmd",
	"super":         "cmd",
	"right_cmd":     "right_cmd",
	"right_command": "right_command",
	"shift":         "shift",
	"⇧":             "shift",
	"right_shift":   "right_shift",
	"option":        "option",
	"opt":           "option",
	"⌥":             "option",
	"alt":           "option",
	"right_option":  "right_option",
	"ctrl":          "ctrl",
	"control":       "control",
	"⌃":             "ctrl",
	"right_ctrl":    "right_ctrl",
	"right_control": "right_control",
	"fn":            "fn",
	"return":        "return",
	"ret":           "return",
	"enter":         "enter",
	"tab":           "tab",
	"space":         "space",
	"spacebar":      "space",
	"space_bar":     "space",
	"backspace":     "backspace",
	"back_space":    "backspace",
	"delete":        "delete",
	"del":           "delete",
	"esc":           "esc",
	"escape":        "escape",
	"home":          "home",
	"end":           "end",
	"pageup":        "pageup",
	"page_up":       "pageup",
	"pagedown":      "pagedown",
	"page_down":     "pagedown",
	"left":          "left",
	"arrow_left":    "left",
	"left_arrow":    "left",
	"arrowleft":     "left",
	"right":         "right",
	"arrow_right":   "right",
	"right_arrow":   "right",
	"arrowright":    "right",
	"up":            "up",
	"arrow_up":      "up",
	"up_arrow":      "up",
	"arrowup":       "up",
	"down":          "down",
	"arrow_down":    "down",
	"down_arrow":    "down",
	"arrowdown":     "down",
	"help":          "help",
	"equal":         "equal",
	"minus":         "minus",
	"left_bracket":  "left_bracket",
	"right_bracket": "right_bracket",
	"apostrophe":    "apostrophe",
	"semicolon":     "semicolon",
	"backslash":     "backslash",
	"comma":         "comma",
	"slash":         "slash",
	"period":        "period",
	"grave":         "grave",
	"f1":            "f1", "f2": "f2", "f3": "f3", "f4": "f4",
	"f5": "f5", "f6": "f6", "f7": "f7", "f8": "f8",
	"f9": "f9", "f10": "f10", "f11": "f11", "f12": "f12",
	"f13": "f13", "f14": "f14", "f15": "f15", "f16": "f16",
	"f17": "f17", "f18": "f18", "f19": "f19", "f20": "f20",
}

func makeKeyCommand(op, raw string) map[string]any {
	token := strings.TrimSpace(raw)
	if token == "" {
		return nil
	}
	lower := strings.ToLower(token)
	if canonical, ok := skydiveNamedKeys[lower]; ok {
		return map[string]any{"type": "computer." + op, "key": canonical}
	}
	if len([]rune(token)) == 1 {
		return map[string]any{"type": "computer." + op, "character": token}
	}
	return map[string]any{"type": "computer." + op, "key": lower}
}

func normalizeKeyAction(op string, action map[string]any) []map[string]any {
	for _, field := range []string{"key", "name", "value"} {
		if key := strOr(action[field], ""); key != "" {
			if strings.Contains(key, "+") && op == "press" {
				return expandKeyChord(strings.Split(key, "+"))
			}
			if cmd := makeKeyCommand(op, key); cmd != nil {
				return []map[string]any{cmd}
			}
		}
	}
	if ch := strOr(action["character"], ""); ch != "" {
		return []map[string]any{{"type": "computer." + op, "character": ch}}
	}
	if keys := stringList(action["keys"]); len(keys) > 0 {
		if op == "press" && len(keys) > 1 {
			return expandKeyChord(keys)
		}
		out := make([]map[string]any, 0, len(keys))
		for _, k := range keys {
			if cmd := makeKeyCommand(op, k); cmd != nil {
				out = append(out, cmd)
			}
		}
		return out
	}
	return nil
}

// normalizeHotkeyAction handles Skydive's split between symbolic macOS hotkeys
// (e.g. "space_left", "space_right" via computer.hotkey) and normal keyboard
// chords (e.g. "cmd+space", "cmd+c"), which Skydive rejects on computer.hotkey
// with invalid_command and instead executes via hold + press + release.
func normalizeHotkeyAction(action map[string]any) []map[string]any {
	if keys := stringList(action["keys"]); len(keys) > 1 {
		return expandKeyChord(keys)
	}
	var combo string
	for _, field := range []string{"name", "key", "hotkey", "combo", "chord", "shortcut", "value"} {
		if v := strOr(action[field], ""); v != "" {
			combo = v
			break
		}
	}
	if combo == "" {
		combo = strings.Join(stringList(action["keys"]), "+")
	}
	if combo == "" {
		return nil
	}
	if strings.Contains(combo, "+") {
		return expandKeyChord(strings.Split(combo, "+"))
	}
	return []map[string]any{{"type": "computer.hotkey", "name": combo}}
}

func expandKeyChord(parts []string) []map[string]any {
	cleaned := make([]string, 0, len(parts))
	for _, p := range parts {
		if t := strings.TrimSpace(p); t != "" {
			cleaned = append(cleaned, t)
		}
	}
	if len(cleaned) == 0 {
		return nil
	}
	if len(cleaned) == 1 {
		if cmd := makeKeyCommand("press", cleaned[0]); cmd != nil {
			return []map[string]any{cmd}
		}
		return nil
	}
	out := make([]map[string]any, 0, len(cleaned)+1)
	for _, mod := range cleaned[:len(cleaned)-1] {
		if cmd := makeKeyCommand("hold", mod); cmd != nil {
			out = append(out, cmd)
		}
	}
	if cmd := makeKeyCommand("press", cleaned[len(cleaned)-1]); cmd != nil {
		out = append(out, cmd)
	}
	out = append(out, map[string]any{"type": "computer.release"})
	return out
}

// batchResultTiming computes a deadline and per-result quiet period large
// enough for every computer.sleep in actions to finish without premature
// quiet-period cutoff.
func batchResultTiming(actions []map[string]any) (timeout, quietPeriod time.Duration) {
	var totalSleep, maxSleep time.Duration
	for _, a := range actions {
		t, _ := a["type"].(string)
		if t != "computer.sleep" && t != "sleep" {
			continue
		}
		if ms, ok := numberOr(a["ms"]); ok && ms > 0 {
			d := time.Duration(ms) * time.Millisecond
			totalSleep += d
			if d > maxSleep {
				maxSleep = d
			}
		}
	}
	quietPeriod = 2 * time.Second
	if need := maxSleep + 1500*time.Millisecond; need > quietPeriod {
		quietPeriod = need
	}
	timeout = commandResultTimeout
	if need := totalSleep + 15*time.Second; need > timeout {
		timeout = need
	}
	return timeout, quietPeriod
}

// hasPoint reports whether the action carries a usable x/y coordinate.
func hasPoint(action map[string]any) bool {
	_, _, ok := extractPointSpec(action)
	return ok
}

// extractPointSpec reads pixel coordinates from top-level x/y or common nested
// VLM forms: coordinate/coordinates/point/pos/position as [x, y] or {"x", "y"}.
func extractPointSpec(action map[string]any) (map[string]any, map[string]any, bool) {
	if hasKeyPair(action, "x", "y") {
		return axisSpec(action["x"]), axisSpec(action["y"]), true
	}
	for _, field := range []string{"coordinate", "coordinates", "point", "pos", "position"} {
		raw, ok := action[field]
		if !ok || raw == nil {
			continue
		}
		switch v := raw.(type) {
		case []any:
			if len(v) >= 2 {
				return axisSpec(v[0]), axisSpec(v[1]), true
			}
		case map[string]any:
			if hasKeyPair(v, "x", "y") {
				return axisSpec(v["x"]), axisSpec(v["y"]), true
			}
		case string:
			// Tolerate "540,320" or "540, 320" strings if a model emits them.
			parts := strings.Split(strings.Trim(v, " ()[]"), ",")
			if len(parts) == 2 {
				if _, okX := numberOr(parts[0]); okX {
					if _, okY := numberOr(parts[1]); okY {
						return axisSpec(parts[0]), axisSpec(parts[1]), true
					}
				}
			}
		}
	}
	// Also tolerate {"type":"click","key":"540,320"} if a model puts coords in "key".
	if rawKey, ok := action["key"].(string); ok && strings.Contains(rawKey, ",") {
		parts := strings.Split(strings.Trim(rawKey, " ()[]"), ",")
		if len(parts) == 2 {
			if _, okX := numberOr(parts[0]); okX {
				if _, okY := numberOr(parts[1]); okY {
					return axisSpec(parts[0]), axisSpec(parts[1]), true
				}
			}
		}
	}
	return axisSpec(nil), axisSpec(nil), false
}

// extractTextPayload extracts typed text from any common field name models use.
func extractTextPayload(action map[string]any) string {
	for _, field := range []string{"text", "value", "content", "string", "input", "key"} {
		if s := strOr(action[field], ""); s != "" {
			return s
		}
	}
	return ""
}

// extractSleepMs extracts a sleep duration in milliseconds from numeric fields
// (ms, duration_ms, duration, milliseconds, seconds) or labeled strings like
// "400ms", "ms:400", or "0.5s".
func extractSleepMs(action map[string]any, def float64) float64 {
	for _, field := range []string{"ms", "duration_ms", "milliseconds", "duration", "time", "value", "key"} {
		raw, ok := action[field]
		if !ok || raw == nil {
			continue
		}
		if n, isNum := numberOr(raw); isNum && n > 0 {
			return n
		}
		if s, isStr := raw.(string); isStr {
			if ms, parsed := parseDurationMsString(s); parsed && ms > 0 {
				return ms
			}
		}
	}
	if sec, ok := numberOr(action["seconds"]); ok && sec > 0 {
		return sec * 1000
	}
	return def
}

func parseDurationMsString(raw string) (float64, bool) {
	s := strings.ToLower(strings.TrimSpace(raw))
	if s == "" {
		return 0, false
	}
	s = strings.TrimPrefix(s, "ms:")
	s = strings.TrimPrefix(s, "ms=")
	s = strings.TrimSpace(s)
	if strings.HasSuffix(s, "ms") {
		if n, err := strconv.ParseFloat(strings.TrimSpace(strings.TrimSuffix(s, "ms")), 64); err == nil {
			return n, true
		}
	}
	if strings.HasSuffix(s, "s") {
		if n, err := strconv.ParseFloat(strings.TrimSpace(strings.TrimSuffix(s, "s")), 64); err == nil {
			return n * 1000, true
		}
	}
	if n, err := strconv.ParseFloat(s, 64); err == nil {
		return n, true
	}
	return 0, false
}

func hasKeyPair(action map[string]any, kx, ky string) bool {
	for _, key := range []string{kx, ky} {
		v, ok := action[key]
		if !ok || v == nil {
			continue
		}
		if _, isMap := v.(map[string]any); isMap {
			return true
		}
		if _, isNum := numberOr(v); isNum {
			return true
		}
	}
	return false
}

// axisSpec converts an axis value into the nested shape Skydive decodes
// (0x100b96fa8): {"absolute": <uint>} or {"relative": <int>}.
func axisSpec(v any) map[string]any {
	if m, ok := v.(map[string]any); ok {
		spec := make(map[string]any, 2)
		if abs, hasAbs := m["absolute"]; hasAbs {
			if n, isNum := numberOr(abs); isNum {
				rounded := int(math.Round(n))
				if rounded < 0 {
					rounded = 0
				}
				spec["absolute"] = rounded
			} else {
				spec["absolute"] = 0
			}
		}
		if rel, hasRel := m["relative"]; hasRel {
			spec["relative"] = intOr(rel, 0)
		}
		if len(spec) == 0 {
			spec["absolute"] = 0
		}
		return spec
	}
	n, ok := numberOr(v)
	if !ok {
		return map[string]any{"absolute": 0}
	}
	abs := int(math.Round(n))
	if abs < 0 {
		abs = 0
	}
	return map[string]any{"absolute": abs}
}

// numberOr coerces a JSON-decoded numeric value into a float64.
func numberOr(v any) (float64, bool) {
	switch n := v.(type) {
	case float64:
		return n, true
	case float32:
		return float64(n), true
	case int:
		return float64(n), true
	case int32:
		return float64(n), true
	case int64:
		return float64(n), true
	case uint:
		return float64(n), true
	case uint64:
		return float64(n), true
	case json.Number:
		f, err := n.Float64()
		if err != nil {
			return 0, false
		}
		return f, true
	case string:
		f, err := strconv.ParseFloat(strings.TrimSpace(n), 64)
		if err != nil {
			return 0, false
		}
		return f, true
	default:
		return 0, false
	}
}

func floatOr(v any, def float64) float64 {
	if n, ok := numberOr(v); ok {
		return n
	}
	return def
}

func intOr(v any, def int) int {
	if n, ok := numberOr(v); ok {
		return int(math.Round(n))
	}
	return def
}

func strOr(v any, def string) string {
	if s, ok := v.(string); ok {
		if trimmed := strings.TrimSpace(s); trimmed != "" {
			return trimmed
		}
	}
	return def
}

// stringList flattens a []any/[]string/string value into a []string.
func stringList(v any) []string {
	switch list := v.(type) {
	case []string:
		return list
	case []any:
		out := make([]string, 0, len(list))
		for _, item := range list {
			if s, ok := item.(string); ok && strings.TrimSpace(s) != "" {
				out = append(out, strings.TrimSpace(s))
			}
		}
		return out
	case string:
		if strings.TrimSpace(list) == "" {
			return nil
		}
		return []string{strings.TrimSpace(list)}
	default:
		return nil
	}
}

func (s *Session) emit(msg []byte) error {
	if len(msg) == 0 {
		return nil
	}
	s.mu.Lock()
	closed := s.closed
	s.mu.Unlock()
	if closed {
		return nil
	}
	s.trace("out", msg)
	return s.transport.SendText(msg)
}

func (s *Session) emitError(code, message string) {
	msg, err := protocol.MarshalError(code, message)
	if err != nil {
		return
	}
	_ = s.emit(msg)
}

func (s *Session) isClosed() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.closed
}

func (s *Session) useVision() bool {
	switch s.cfg.VisionMode {
	case VisionOff:
		return false
	case VisionOn:
		return true
	default:
		s.mu.Lock()
		defer s.mu.Unlock()
		return !s.visionDisabled
	}
}

func (s *Session) disableVision() {
	s.mu.Lock()
	s.visionDisabled = true
	s.mu.Unlock()
}

// trace appends one JSONL line describing an inbound or outbound wire message.
func (s *Session) trace(dir string, msg []byte) {
	if s.cfg.TraceWriter == nil {
		return
	}
	raw := json.RawMessage(append([]byte(nil), msg...))
	if !json.Valid(raw) {
		quoted, err := json.Marshal(string(msg))
		if err != nil {
			return
		}
		raw = json.RawMessage(quoted)
	}
	line, err := json.Marshal(struct {
		TS    string          `json:"ts"`
		Dir   string          `json:"dir"`
		Event json.RawMessage `json:"event"`
	}{
		TS:    time.Now().UTC().Format(time.RFC3339Nano),
		Dir:   dir,
		Event: raw,
	})
	if err != nil {
		return
	}
	line = append(line, '\n')

	s.traceMu.Lock()
	defer s.traceMu.Unlock()
	_, _ = s.cfg.TraceWriter.Write(line)
}

// commandResultsMsg is the subset of a computer.command.results payload the
// bridge inspects. Skydive emits ONE such event per command in a batch.
type commandResultsMsg struct {
	Type     string `json:"type"`
	BatchSeq int    `json:"batch_seq"`
	Results  []struct {
		CommandID string `json:"command_id"`
		ID        string `json:"id"`
		Status    string `json:"status"`
	} `json:"results"`
	Outcome string `json:"outcome"`
}

// resultIDs returns the command ids carried by one results event.
func (m commandResultsMsg) resultIDs() []string {
	out := make([]string, 0, len(m.Results))
	for _, r := range m.Results {
		switch {
		case r.CommandID != "":
			out = append(out, r.CommandID)
		case r.ID != "":
			out = append(out, r.ID)
		}
	}
	return out
}

// waitForBatchResults collects the per-command computer.command.results events
// for one batch. A batch is complete once every expected id has been seen; a
// short quiet period after the last result also ends the wait (so a client that
// collapses a batch into one event, or a unit test that answers only the first
// command, still makes progress).
//
// It returns the concatenated payloads of every matching event and reports
// whether all expected ids actually arrived.
func waitForBatchResults(ctx context.Context, results <-chan []byte, seq int, expectedIDs []string, timeout time.Duration) ([]byte, bool) {
	return waitForBatchResultsWithQuiet(ctx, results, seq, expectedIDs, timeout, resultsQuietPeriod)
}

func waitForBatchResultsWithQuiet(ctx context.Context, results <-chan []byte, seq int, expectedIDs []string, timeout, quietPeriod time.Duration) ([]byte, bool) {
	if len(expectedIDs) == 0 {
		return nil, true
	}
	if quietPeriod <= 0 {
		quietPeriod = resultsQuietPeriod
	}
	pending := make(map[string]struct{}, len(expectedIDs))
	for _, id := range expectedIDs {
		pending[id] = struct{}{}
	}

	deadline := time.NewTimer(timeout)
	defer deadline.Stop()

	quiet := time.NewTimer(quietPeriod)
	defer quiet.Stop()
	if !quiet.Stop() {
		<-quiet.C
	}

	var collected [][]byte
	complete := func() bool { return len(pending) == 0 }

	for {
		select {
		case <-ctx.Done():
			return joinResults(collected), false
		case <-deadline.C:
			return joinResults(collected), complete()
		case <-quiet.C:
			// Nothing else arrived for this batch; hand back what we have.
			if len(collected) > 0 {
				return joinResults(collected), complete()
			}
		case data := <-results:
			var msg commandResultsMsg
			if err := json.Unmarshal(data, &msg); err != nil {
				continue
			}
			if msg.Type != "" && msg.Type != "computer.command.results" {
				continue
			}
			if msg.BatchSeq != 0 && seq != 0 && msg.BatchSeq != seq {
				// Stale batch from a previous turn; keep waiting for ours.
				continue
			}
			ids := msg.resultIDs()
			if len(ids) == 0 {
				// A batch-level message (no per-command ids) satisfies the batch.
				collected = append(collected, data)
				if complete() {
					return joinResults(collected), true
				}
				continue
			}
			matched := false
			for _, id := range ids {
				if _, ok := pending[id]; ok {
					delete(pending, id)
					matched = true
				}
			}
			if !matched {
				continue
			}
			collected = append(collected, data)
			if complete() {
				return joinResults(collected), true
			}
			// More per-command events may be right behind this one; wait a
			// short while for them instead of returning early.
			if !quiet.Stop() {
				select {
				case <-quiet.C:
				default:
				}
			}
			quiet.Reset(quietPeriod)
		}
	}
}

// joinResults concatenates multiple computer.command.results payloads into one
// JSON array so the VLM sees every command's outcome in a single message.
func joinResults(payloads [][]byte) []byte {
	switch len(payloads) {
	case 0:
		return nil
	case 1:
		return payloads[0]
	}
	out := make([]byte, 0, 256*len(payloads))
	out = append(out, '[')
	for i, p := range payloads {
		if i > 0 {
			out = append(out, ',')
		}
		out = append(out, p...)
	}
	out = append(out, ']')
	return out
}

func summarizeResults(data []byte) string {
	return truncate(string(data), resultsHistoryLimitBytes)
}

func truncate(s string, max int) string {
	if max <= 0 || len(s) <= max {
		return s
	}
	if max <= 3 {
		return s[:max]
	}
	return s[:max-3] + "..."
}
