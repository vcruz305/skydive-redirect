// Package server exposes the Skydive local emulator's HTTPS companion API and
// the WebRTC (SkydiveEvents/1) signaling endpoint.
//
// The HTTP surface mirrors the handful of chatgpt.com / ab.chatgpt.com
// endpoints Skydive.app calls, and POST /realtime/sd upgrades the client into a
// pion WebRTC session whose single negotiated DataChannel is bridged to a local
// OpenAI-compatible endpoint.
package server

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/rand"
	"crypto/tls"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/vcruz305/skydive-redirect/internal/bridge"
	"github.com/vcruz305/skydive-redirect/internal/protocol"
	"github.com/vcruz305/skydive-redirect/internal/rtc"
)

const (
	defaultListenAddr = "127.0.0.1:443"

	// shutdownGrace bounds how long ListenAndServe waits for in-flight HTTP
	// requests before dropping them.
	shutdownGrace = 5 * time.Second

	// readHeaderTimeout protects the listener from slowloris-style stalls.
	readHeaderTimeout = 10 * time.Second

	// defaultSessionOpenDelay is the settle window between HTTP 201 and
	// session.created; Skydive closes the DataChannel if the event arrives
	// before TransceiverPeer moves off state 0 (open).
	defaultSessionOpenDelay = 50 * time.Millisecond

	// maxOfferSessionTraceBytes caps how much of the offer's "session" object
	// is written to the JSONL trace.
	maxOfferSessionTraceBytes = 2048

	// maxTelemetryBytes bounds how much of a /rgstr (telemetry) body is read
	// before it is discarded; Skydive batches can be large and none of it is
	// ever echoed back.
	maxTelemetryBytes = 64 << 10

	// maxTelemetryBodyTrace caps the traced copy of a telemetry body.
	maxTelemetryBodyTrace = 2048

	// maxTelemetryEvents / maxTelemetryValueTrace bound extracted event data.
	maxTelemetryEvents     = 32
	maxTelemetryValueTrace = 256
)

// Config configures a Server.
type Config struct {
	ListenAddr   string
	TLSConfig    *tls.Config // nil = plain HTTP (tests)
	RTCConfig    rtc.Config
	BridgeConfig bridge.Config
	ExtraGates   []string
	TracePath    string // optional JSONL file path

	// ProxyUpstream forwards non-Skydive requests for chatgpt.com and
	// ab.chatgpt.com transparently to the real upstream servers (bypassing
	// /etc/hosts via direct UDP DNS) so browsers can use chatgpt.com normally
	// while local routing is active for Skydive.app.
	ProxyUpstream bool
	UpstreamDNS   []string // optional override DNS servers (host:port)

	testUpstreamURL *url.URL // test-only override for upstream proxy target
}

// Server is the emulator's HTTP + realtime endpoint host. It is safe for
// concurrent use.
type Server struct {
	cfg       Config
	trace     *traceWriter
	proxy     *upstreamProxy
	mux       *http.ServeMux
	closeOnce sync.Once

	mu         sync.Mutex
	sessions   map[string]*activeSession
	closed     bool
	httpServer *http.Server
}

// activeSession is one live WebRTC client plus its bridge state.
type activeSession struct {
	id     string
	peer   *rtc.Peer
	bridge *bridge.Session
}

// New validates the configuration and prepares the HTTP routes. No socket is
// opened until ListenAndServe is called.
func New(cfg Config) (*Server, error) {
	if strings.TrimSpace(cfg.ListenAddr) == "" {
		cfg.ListenAddr = defaultListenAddr
	}
	// The emulator is local-only by design: loopback host candidates are what
	// make it work with Wi-Fi off.
	cfg.RTCConfig.IncludeLoopbackICE = true

	trace, err := newTraceWriter(cfg.TracePath)
	if err != nil {
		return nil, err
	}

	var proxy *upstreamProxy
	if cfg.ProxyUpstream || cfg.testUpstreamURL != nil {
		proxy = newUpstreamProxy(cfg.UpstreamDNS, cfg.testUpstreamURL)
	}

	s := &Server{
		cfg:      cfg,
		trace:    trace,
		proxy:    proxy,
		mux:      http.NewServeMux(),
		sessions: make(map[string]*activeSession),
	}
	s.routes()
	return s, nil
}

// routes wires the exact companion endpoints Skydive.app calls.
func (s *Server) routes() {
	s.mux.HandleFunc("/realtime/sd", s.handleConnect)
	s.mux.HandleFunc("/v1/connect", s.handleConnect)

	s.mux.HandleFunc("/backend-api/tbo/primary", s.handleTBOPrimary)
	s.mux.HandleFunc("/backend-api/wham/usage", s.handleWHAMUsage)

	s.mux.HandleFunc("/v1/initialize", s.handleInitialize)
	s.mux.HandleFunc("/v1/initialize/", s.handleInitialize)

	s.mux.HandleFunc("/v1/rgstr", s.handleRegistered)
	s.mux.HandleFunc("/ces/v1/rgstr", s.handleRegistered)
	s.mux.HandleFunc("/v1/sdk_exception", s.handleRegistered)
	s.mux.HandleFunc("/backend-api/conversation/voice/skydive/feedback/complete", s.handleRegistered)

	// Skydive probes robots.txt (HEAD first) and ships OTLP telemetry.
	s.mux.HandleFunc("/robots.txt", s.handleRobots)
	s.mux.HandleFunc("/otlp/v1/metrics", s.handleOTLP)
	s.mux.HandleFunc("/otlp/v1/traces", s.handleOTLP)
	s.mux.HandleFunc("/otlp/v1/logs", s.handleOTLP)

	s.mux.HandleFunc("/healthz", s.handleHealthz)

	// Anything else is a 404, logged with method/host/path.
	s.mux.HandleFunc("/", s.handleNotFound)
}

// Handler returns the instrumented HTTP handler (request logging included).
func (s *Server) Handler() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rec := &statusRecorder{ResponseWriter: w, status: http.StatusOK}
		s.mux.ServeHTTP(rec, r)
		if s.trace != nil && !rec.proxied {
			s.trace.logRequest(r.Method, r.Host, r.URL.Path, rec.status)
		}
	})
}

// ActiveSessions reports how many WebRTC sessions are currently live.
func (s *Server) ActiveSessions() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.sessions)
}

// ListenAndServe binds cfg.ListenAddr and serves until ctx is cancelled, then
// gracefully drains HTTP, closes every active session, and returns nil.
func (s *Server) ListenAndServe(ctx context.Context) error {
	ln, err := net.Listen("tcp", s.cfg.ListenAddr)
	if err != nil {
		return fmt.Errorf("server: listen on %s: %w", s.cfg.ListenAddr, err)
	}

	var listeners []net.Listener
	if s.cfg.TLSConfig != nil {
		listeners = append(listeners, tls.NewListener(ln, s.cfg.TLSConfig))
	} else {
		listeners = append(listeners, ln)
	}

	// /etc/hosts redirects both 127.0.0.1 and ::1 for chatgpt.com. When binding
	// 127.0.0.1:<port>, best-effort also bind [::1]:<port> so browsers' IPv6
	// Happy Eyeballs connects on the first SYN instead of waiting for fallback.
	if host, port, splitErr := net.SplitHostPort(s.cfg.ListenAddr); splitErr == nil && host == "127.0.0.1" && port != "0" {
		if ln6, err6 := net.Listen("tcp6", net.JoinHostPort("::1", port)); err6 == nil {
			if s.cfg.TLSConfig != nil {
				listeners = append(listeners, tls.NewListener(ln6, s.cfg.TLSConfig))
			} else {
				listeners = append(listeners, ln6)
			}
		}
	}

	srv := &http.Server{
		Handler:           s.Handler(),
		ReadHeaderTimeout: readHeaderTimeout,
	}

	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		for _, l := range listeners {
			_ = l.Close()
		}
		return errors.New("server: already closed")
	}
	s.httpServer = srv
	s.mu.Unlock()

	serveErr := make(chan error, len(listeners))
	for _, l := range listeners {
		l := l
		go func() { serveErr <- srv.Serve(l) }()
	}

	select {
	case err := <-serveErr:
		if errors.Is(err, http.ErrServerClosed) {
			return nil
		}
		return err
	case <-ctx.Done():
	}

	shutdownCtx, cancel := context.WithTimeout(context.Background(), shutdownGrace)
	defer cancel()
	if err := srv.Shutdown(shutdownCtx); err != nil && !errors.Is(err, http.ErrServerClosed) {
		log.Printf("server: shutdown: %v", err)
	}
	s.closeSessions()
	return nil
}

// Close stops the listener (if any), closes every active session, and closes
// the trace file. It is idempotent.
func (s *Server) Close() error {
	var errs []error
	s.closeOnce.Do(func() {
		s.closeSessions()

		s.mu.Lock()
		srv := s.httpServer
		s.httpServer = nil
		s.mu.Unlock()
		if srv != nil {
			if err := srv.Close(); err != nil && !errors.Is(err, http.ErrServerClosed) {
				errs = append(errs, err)
			}
		}

		if s.trace != nil {
			if err := s.trace.Close(); err != nil {
				errs = append(errs, err)
			}
		}
	})
	return errors.Join(errs...)
}

// closeSessions closes every tracked peer + bridge session exactly once and
// clears the registry.
func (s *Server) closeSessions() {
	s.mu.Lock()
	s.closed = true
	entries := make([]*activeSession, 0, len(s.sessions))
	for id, sess := range s.sessions {
		entries = append(entries, sess)
		delete(s.sessions, id)
	}
	s.mu.Unlock()

	for _, sess := range entries {
		if sess.bridge != nil {
			sess.bridge.Close()
		}
		if sess.peer != nil {
			_ = sess.peer.Close()
		}
	}
}

// removeSession drops a session from the registry (called from OnClose).
func (s *Server) removeSession(id string) {
	s.mu.Lock()
	delete(s.sessions, id)
	s.mu.Unlock()
}

// addSession registers a live session. It reports false when the server or the
// session has already been torn down.
func (s *Server) addSession(sess *activeSession) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return false
	}
	s.sessions[sess.id] = sess
	return true
}

// handleConnect implements POST /realtime/sd and POST /v1/connect.
func (s *Server) handleConnect(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		writeJSONError(w, http.StatusMethodNotAllowed, "method_not_allowed")
		return
	}

	body, ok := readBodyLimited(w, r, protocol.MaxOfferBytes)
	if !ok {
		return
	}

	var offer protocol.OfferRequest
	if err := json.Unmarshal(body, &offer); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid_offer")
		return
	}
	if strings.TrimSpace(offer.Transport.SDP) == "" {
		writeJSONError(w, http.StatusBadRequest, "missing_sdp")
		return
	}

	sessionID := s.newSessionID()

	// Skydive asks for a specific task-state revision / history session and
	// closes the DataChannel unless session.created echoes them back exactly.
	boot := protocol.ExtractSessionBootstrap(offer.Session)
	if s.trace != nil {
		s.trace.logOfferSession(sessionID, boot.RawSummary, offer.Session)
	}

	holder := &sessionHolder{ready: make(chan struct{})}
	s.mu.Lock()
	closed := s.closed
	s.mu.Unlock()
	if closed {
		writeJSONError(w, http.StatusServiceUnavailable, "server_closed")
		return
	}

	callbacks := rtc.Callbacks{
		OnOpen: func() {
			if sess, ok := holder.session(); ok {
				sess.HandleOpen(context.Background())
			}
		},
		OnMessage: func(data []byte, isBinary bool) {
			sess, ok := holder.session()
			if !ok {
				return
			}
			// Binary frames are not part of SkydiveEvents/1; the bridge traces
			// and ignores anything it cannot decode.
			sess.HandleMessage(context.Background(), data)
		},
		OnClose: func(reason string) {
			holder.markClosed()
			if sess, ok := holder.session(); ok {
				sess.Close()
			}
			s.removeSession(sessionID)
			if s.trace != nil {
				s.trace.logSession(sessionID, "closed", reason)
			}
		},
		OnTrack: func(kind, mime, fmtp string, ssrc uint32, extIDs map[string]uint8) {
			if s.trace != nil {
				s.trace.logTrack(sessionID, kind, mime, fmtp, ssrc, extIDs)
			}
		},
		OnVideoFrameMeta: func(count uint64, size int, keyframe bool, captureNTPMs int64, fromAbsCaptureTime bool) {
			if s.trace != nil {
				s.trace.logVideoFrame(sessionID, count, size, keyframe, captureNTPMs, fromAbsCaptureTime)
			}
		},
		OnAudioUtterance: func(oggOpus []byte, duration time.Duration, stats rtc.AudioUtteranceStats) {
			if sess, ok := holder.session(); ok {
				sess.HandleAudioUtterance(context.Background(), oggOpus, duration)
			}
		},
		OnAudioMeta: func(kind string, fields map[string]any) {
			if s.trace != nil {
				s.trace.logAudioMeta(sessionID, kind, fields)
			}
		},
	}

	peer, answerSDP, err := rtc.NewAnswerPeer(r.Context(), offer.Transport.SDP, s.cfg.RTCConfig, callbacks)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "webrtc_failed")
		return
	}
	if s.trace != nil {
		// Only media/codec/direction/extmap lines: never ICE credentials or
		// DTLS fingerprints.
		s.trace.logSDP(sessionID, offer.Transport.SDP, answerSDP)
	}

	bridgeCfg := s.cfg.BridgeConfig
	if s.trace != nil {
		bridgeCfg.TraceWriter = s.trace
	}
	bridgeCfg.Bootstrap = boot
	if bridgeCfg.SessionOpenDelay == 0 {
		bridgeCfg.SessionOpenDelay = defaultSessionOpenDelay
	}
	sess := bridge.NewSession(sessionID, peer, bridgeCfg)

	if !holder.set(peer, sess) {
		// The peer died between creation and wiring; do not leak it.
		_ = peer.Close()
		writeJSONError(w, http.StatusInternalServerError, "webrtc_failed")
		return
	}

	entry := &activeSession{id: sessionID, peer: peer, bridge: sess}
	if !s.addSession(entry) {
		holder.markClosed()
		sess.Close()
		_ = peer.Close()
		writeJSONError(w, http.StatusServiceUnavailable, "server_closed")
		return
	}
	if s.trace != nil {
		s.trace.logSession(sessionID, "created", r.RemoteAddr)
	}

	answer := protocol.AnswerResponse{
		Session: protocol.SessionInfo{ID: sessionID},
		Transport: protocol.TransportSDP{
			Type: protocol.TransportWebRTC,
			SDP:  answerSDP,
		},
	}
	if answer.Transport.Type != protocol.TransportWebRTC {
		// Defensive: exactly one transport type is accepted by Skydive.app.
		holder.markClosed()
		sess.Close()
		_ = peer.Close()
		s.removeSession(sessionID)
		writeJSONError(w, http.StatusInternalServerError, "bad_answer")
		return
	}

	payload, err := json.Marshal(answer)
	if err != nil {
		holder.markClosed()
		sess.Close()
		_ = peer.Close()
		s.removeSession(sessionID)
		writeJSONError(w, http.StatusInternalServerError, "encode_failed")
		return
	}

	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(http.StatusCreated)
	_, _ = w.Write(payload)
}

func (s *Server) handleTBOPrimary(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		w.Header().Set("Allow", http.MethodGet)
		writeJSONError(w, http.StatusMethodNotAllowed, "method_not_allowed")
		return
	}
	writeJSONBytes(w, http.StatusOK, protocol.BuildTBOPrimaryResponse())
}

func (s *Server) maybeProxyBrowser(w http.ResponseWriter, r *http.Request) bool {
	if s.proxy == nil || !isBrowserRequest(r) {
		return false
	}
	if rec, ok := w.(*statusRecorder); ok {
		rec.proxied = true
	}
	if s.proxy.ServeHTTP(w, r) {
		return true
	}
	if rec, ok := w.(*statusRecorder); ok {
		rec.proxied = false
	}
	return false
}

func (s *Server) handleWHAMUsage(w http.ResponseWriter, r *http.Request) {
	if s.maybeProxyBrowser(w, r) {
		return
	}
	if r.Method != http.MethodGet {
		w.Header().Set("Allow", http.MethodGet)
		writeJSONError(w, http.StatusMethodNotAllowed, "method_not_allowed")
		return
	}
	// The Authorization header and the account header are read for identity
	// extraction only; neither value is ever logged or echoed verbatim.
	body := protocol.BuildWHAMUsageResponse(
		r.Header.Get("Authorization"),
		r.Header.Get("ChatGPT-Account-ID"),
	)
	writeJSONBytes(w, http.StatusOK, body)
}

func (s *Server) handleInitialize(w http.ResponseWriter, r *http.Request) {
	if s.maybeProxyBrowser(w, r) {
		return
	}
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		writeJSONError(w, http.StatusMethodNotAllowed, "method_not_allowed")
		return
	}
	drainBody(r)
	writeJSONBytes(w, http.StatusOK, protocol.BuildStatsigInitializeResponse(s.cfg.ExtraGates))
}

// handleRegistered answers Statsig's /rgstr and the voice-feedback endpoint with
// 202 {}. The body is bounded-read (and gunzipped) purely so the JSONL trace can
// record what Skydive reported; a malformed body never changes the response.
func (s *Server) handleRegistered(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/backend-api/conversation/voice/skydive/feedback/complete" && s.maybeProxyBrowser(w, r) {
		return
	}
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		writeJSONError(w, http.StatusMethodNotAllowed, "method_not_allowed")
		return
	}
	body := readTelemetryBody(r)
	if s.trace != nil && len(body) > 0 {
		s.trace.logTelemetry(r.Host, r.URL.Path, body)
	}
	writeJSONBytes(w, http.StatusAccepted, []byte(`{}`))
}

// handleRobots answers Skydive's HEAD-then-GET /robots.txt probes with 200 so
// the app never treats the host as hostile.
func (s *Server) handleRobots(w http.ResponseWriter, r *http.Request) {
	if s.maybeProxyBrowser(w, r) {
		return
	}
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		w.Header().Set("Allow", http.MethodGet+", "+http.MethodHead)
		writeJSONError(w, http.StatusMethodNotAllowed, "method_not_allowed")
		return
	}
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(http.StatusOK)
	if r.Method == http.MethodHead {
		return
	}
	_, _ = w.Write([]byte("User-agent: *\nDisallow:\n"))
}

// handleOTLP drains OTLP telemetry exports and acknowledges them with 202 {}.
func (s *Server) handleOTLP(w http.ResponseWriter, r *http.Request) {
	if s.maybeProxyBrowser(w, r) {
		return
	}
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		writeJSONError(w, http.StatusMethodNotAllowed, "method_not_allowed")
		return
	}
	drainBody(r)
	writeJSONBytes(w, http.StatusAccepted, []byte(`{}`))
}

func (s *Server) handleHealthz(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		w.Header().Set("Allow", http.MethodGet)
		writeJSONError(w, http.StatusMethodNotAllowed, "method_not_allowed")
		return
	}
	body, err := json.Marshal(map[string]any{
		"status":          "ok",
		"active_sessions": s.ActiveSessions(),
		"openai_base_url": s.cfg.BridgeConfig.OpenAIBaseURL,
		"model":           s.cfg.BridgeConfig.Model,
		"vision_mode":     string(s.cfg.BridgeConfig.VisionMode),
		"vision_grid":     s.cfg.BridgeConfig.VisionGrid,
		"coord_space":     string(s.cfg.BridgeConfig.CoordSpace),
		"stt_enabled":     strings.TrimSpace(s.cfg.BridgeConfig.STTBaseURL) != "",
		"proxy_upstream":  s.proxy != nil,
		"mock_actions":    s.cfg.BridgeConfig.MockActions,
	})
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "encode_failed")
		return
	}
	writeJSONBytes(w, http.StatusOK, body)
}

func (s *Server) handleNotFound(w http.ResponseWriter, r *http.Request) {
	if s.proxy != nil {
		if rec, ok := w.(*statusRecorder); ok {
			rec.proxied = true
		}
		if s.proxy.ServeHTTP(w, r) {
			return
		}
		if rec, ok := w.(*statusRecorder); ok {
			rec.proxied = false
		}
	}
	writeJSONError(w, http.StatusNotFound, "not_found")
}

// newSessionID returns a random, collision-free session identifier.
func (s *Server) newSessionID() string {
	for {
		var buf [12]byte
		if _, err := rand.Read(buf[:]); err != nil {
			// crypto/rand failing is fatal-ish; fall back to the clock so the
			// client still gets a unique-enough id rather than a 500.
			return fmt.Sprintf("sess_%d", time.Now().UnixNano())
		}
		id := "sess_" + hex.EncodeToString(buf[:])
		s.mu.Lock()
		_, taken := s.sessions[id]
		s.mu.Unlock()
		if !taken {
			return id
		}
	}
}

// sessionHolder publishes the rtc.Peer and bridge.Session to the peer
// callbacks. Callbacks fire on pion goroutines that can race with the
// NewAnswerPeer return path, so access is always guarded and readers block
// until the pair is published (or the peer is closed).
type sessionHolder struct {
	ready chan struct{}

	mu     sync.Mutex
	peer   *rtc.Peer
	sess   *bridge.Session
	frozen bool // set once the peer closed; no late publication allowed
}

// set publishes the pair exactly once. It returns false if the peer closed
// first (in which case nothing is published).
func (h *sessionHolder) set(peer *rtc.Peer, sess *bridge.Session) bool {
	h.mu.Lock()
	if h.frozen {
		h.mu.Unlock()
		return false
	}
	h.peer = peer
	h.sess = sess
	h.mu.Unlock()
	close(h.ready)
	return true
}

// markClosed prevents future publication and unblocks waiters.
func (h *sessionHolder) markClosed() {
	h.mu.Lock()
	if !h.frozen {
		h.frozen = true
		select {
		case <-h.ready:
		default:
			// Reuse ready as the "published" latch; a separate closed latch
			// keeps waiters from hanging.
			close(h.ready)
		}
	}
	h.mu.Unlock()
}

// session returns the published bridge session, waiting for publication.
func (h *sessionHolder) session() (*bridge.Session, bool) {
	<-h.ready
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.sess == nil {
		return nil, false
	}
	return h.sess, true
}

// traceWriter is a mutex-guarded JSONL sink shared by the HTTP request logger
// and every bridge session.
type traceWriter struct {
	mu sync.Mutex
	f  *os.File
}

func newTraceWriter(path string) (*traceWriter, error) {
	path = strings.TrimSpace(path)
	if path == "" {
		return nil, nil
	}
	abs, err := filepath.Abs(path)
	if err != nil {
		return nil, fmt.Errorf("server: resolve trace path %q: %w", path, err)
	}
	if err := os.MkdirAll(filepath.Dir(abs), 0o755); err != nil {
		return nil, fmt.Errorf("server: create trace directory: %w", err)
	}
	f, err := os.OpenFile(abs, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return nil, fmt.Errorf("server: open trace file %q: %w", abs, err)
	}
	return &traceWriter{f: f}, nil
}

// Write satisfies io.Writer so the bridge can share the same JSONL file.
func (t *traceWriter) Write(p []byte) (int, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.f == nil {
		return len(p), nil
	}
	return t.f.Write(p)
}

// logRequest appends one HTTP access record. Authorization values are never
// included: only method, host, path and the response status.
func (t *traceWriter) logRequest(method, host, path string, status int) {
	t.writeLine(map[string]any{
		"ts":   time.Now().UTC().Format(time.RFC3339Nano),
		"dir":  "http",
		"kind": "request",
		"meth": method,
		"host": host,
		"path": path,
		"code": status,
	})
}

func (t *traceWriter) logSession(sessionID, event, detail string) {
	t.writeLine(map[string]any{
		"ts":         time.Now().UTC().Format(time.RFC3339Nano),
		"dir":        "http",
		"kind":       "session",
		"session_id": sessionID,
		"event":      event,
		"detail":     detail,
	})
}

// sdpTracePrefixes is the allowlist of SDP lines the trace may record: media
// sections, codecs, directions and header extensions. ICE credentials
// (a=ice-ufrag / a=ice-pwd) and DTLS fingerprints are deliberately absent, so
// they can never reach the trace file.
var sdpTracePrefixes = []string{
	"m=",
	"a=mid:",
	"a=sendonly",
	"a=recvonly",
	"a=sendrecv",
	"a=inactive",
	"a=rtpmap:",
	"a=fmtp:",
	"a=extmap:",
	"a=rtcp-fb:",
}

// sdpMediaLines keeps only the trace-safe SDP lines, in order.
func sdpMediaLines(sdp string) []string {
	out := make([]string, 0, 16)
	for _, line := range strings.Split(sdp, "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		for _, prefix := range sdpTracePrefixes {
			if strings.HasPrefix(line, prefix) {
				out = append(out, line)
				break
			}
		}
	}
	return out
}

// logSDP records the negotiation-relevant lines of both SDPs. Never the raw
// bodies: they carry ICE credentials and DTLS fingerprints.
func (t *traceWriter) logSDP(sessionID, offerSDP, answerSDP string) {
	t.writeLine(map[string]any{
		"ts":           time.Now().UTC().Format(time.RFC3339Nano),
		"dir":          "http",
		"kind":         "sdp",
		"session_id":   sessionID,
		"offer_media":  sdpMediaLines(offerSDP),
		"answer_media": sdpMediaLines(answerSDP),
	})
}

// logTrack records one negotiated remote track plus its header-extension ids.
func (t *traceWriter) logTrack(sessionID, kind, mime, fmtp string, ssrc uint32, extIDs map[string]uint8) {
	ext := make(map[string]int, len(extIDs))
	for uri, id := range extIDs {
		ext[uri] = int(id)
	}
	t.writeLine(map[string]any{
		"ts":         time.Now().UTC().Format(time.RFC3339Nano),
		"dir":        "rtc",
		"kind":       "track",
		"session_id": sessionID,
		"track_kind": kind,
		"mime":       mime,
		"fmtp":       fmtp,
		"ssrc":       ssrc,
		"extmap":     ext,
	})
}

// logVideoFrame records keyframes, the first few video frames, and every 20th
// delta frame so frame flow and PLI refreshes are visible without flooding.
func (t *traceWriter) logVideoFrame(sessionID string, count uint64, bytes int, keyframe bool, captureNTPMs int64, fromAbs bool) {
	if !keyframe && count > 5 && count%20 != 0 {
		return
	}
	t.writeLine(map[string]any{
		"ts":               time.Now().UTC().Format(time.RFC3339Nano),
		"dir":              "rtc",
		"kind":             "video_frame",
		"session_id":       sessionID,
		"count":            count,
		"bytes":            bytes,
		"keyframe":         keyframe,
		"capture_ntp_ms":   captureNTPMs,
		"from_abs_capture": fromAbs,
	})
}

// logAudioMeta records periodic mic-level diagnostics and VAD state transitions.
func (t *traceWriter) logAudioMeta(sessionID, kind string, fields map[string]any) {
	rec := map[string]any{
		"ts":         time.Now().UTC().Format(time.RFC3339Nano),
		"dir":        "rtc",
		"kind":       kind,
		"session_id": sessionID,
	}
	for k, v := range fields {
		rec[k] = v
	}
	t.writeLine(rec)
}

// logOfferSession records what Skydive sent in the POST /realtime/sd offer's
// "session" object. The HTTP Authorization header is never logged, and the raw
// session JSON is capped at maxOfferSessionTraceBytes.
func (t *traceWriter) logOfferSession(sessionID string, summary map[string]any, offerSession json.RawMessage) {
	rec := map[string]any{
		"ts":         time.Now().UTC().Format(time.RFC3339Nano),
		"dir":        "http",
		"kind":       "offer_session",
		"session_id": sessionID,
		"summary":    summary,
	}
	body := bytes.TrimSpace(offerSession)
	if len(body) > 0 {
		truncated := false
		if len(body) > maxOfferSessionTraceBytes {
			body = body[:maxOfferSessionTraceBytes]
			truncated = true
		}
		rec["offer_session"] = string(body)
		rec["offer_session_bytes"] = len(bytes.TrimSpace(offerSession))
		rec["offer_session_truncated"] = truncated
	}
	t.writeLine(rec)
}

// logTelemetry records a sanitized, size-capped /rgstr (Statsig) telemetry
// body. HTTP headers are never logged. When the payload is JSON with an
// "events" array the compact event list is recorded alongside a truncated raw
// body; anything else is recorded as a truncated string.
func (t *traceWriter) logTelemetry(host, path string, body []byte) {
	rec := map[string]any{
		"ts":         time.Now().UTC().Format(time.RFC3339Nano),
		"dir":        "http",
		"kind":       "telemetry",
		"host":       host,
		"path":       path,
		"body_bytes": len(body),
		"truncated":  len(body) > maxTelemetryBodyTrace,
		"body":       sanitizeTelemetryBody(body),
	}
	if events, ok := telemetryEvents(body); ok {
		rec["events"] = events
	}
	t.writeLine(rec)
}

func (t *traceWriter) writeLine(rec map[string]any) {
	if t == nil {
		return
	}
	line, err := json.Marshal(rec)
	if err != nil {
		return
	}
	line = append(line, '\n')
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.f == nil {
		return
	}
	_, _ = t.f.Write(line)
}

func (t *traceWriter) Close() error {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.f == nil {
		return nil
	}
	err := t.f.Close()
	t.f = nil
	return err
}

// statusRecorder captures the response status for access logging while
// preserving http.Flusher (SSE streaming) and http.Hijacker (WebSockets).
type statusRecorder struct {
	http.ResponseWriter
	status      int
	wroteHeader bool
	proxied     bool
}

func (r *statusRecorder) WriteHeader(code int) {
	if !r.wroteHeader {
		r.status = code
		r.wroteHeader = true
	}
	r.ResponseWriter.WriteHeader(code)
}

func (r *statusRecorder) Write(b []byte) (int, error) {
	if !r.wroteHeader {
		r.wroteHeader = true
	}
	return r.ResponseWriter.Write(b)
}

// Flush forwards SSE flushes to the underlying ResponseWriter.
func (r *statusRecorder) Flush() {
	if f, ok := r.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

// Hijack forwards WebSocket / HTTP upgrade hijacks to the underlying writer.
func (r *statusRecorder) Hijack() (net.Conn, *bufio.ReadWriter, error) {
	if h, ok := r.ResponseWriter.(http.Hijacker); ok {
		return h.Hijack()
	}
	return nil, nil, errors.New("response writer does not support hijacking")
}

// Unwrap lets http.ResponseController reach the underlying writer.
func (r *statusRecorder) Unwrap() http.ResponseWriter { return r.ResponseWriter }

// readBodyLimited reads at most limit bytes, answering 413 when the request
// body is larger.
func readBodyLimited(w http.ResponseWriter, r *http.Request, limit int64) ([]byte, bool) {
	if r.Body == nil {
		return nil, true
	}
	defer r.Body.Close()

	data, err := io.ReadAll(io.LimitReader(r.Body, limit+1))
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "bad_body")
		return nil, false
	}
	if int64(len(data)) > limit {
		writeJSONError(w, http.StatusRequestEntityTooLarge, "payload_too_large")
		return nil, false
	}
	return data, true
}

// readTelemetryBody reads at most maxTelemetryBytes of a telemetry body and
// gunzips it when Content-Encoding says gzip (or the gzip magic bytes are
// present). Any failure degrades to the raw bytes; the caller still answers 202.
func readTelemetryBody(r *http.Request) []byte {
	if r.Body == nil {
		return nil
	}
	defer r.Body.Close()

	raw, err := io.ReadAll(io.LimitReader(r.Body, maxTelemetryBytes))
	if err != nil || len(raw) == 0 {
		return nil
	}
	encoded := strings.Contains(strings.ToLower(r.Header.Get("Content-Encoding")), "gzip")
	zipped := len(raw) > 2 && raw[0] == 0x1f && raw[1] == 0x8b
	if !encoded && !zipped {
		return raw
	}
	zr, err := gzip.NewReader(bytes.NewReader(raw))
	if err != nil {
		return raw
	}
	defer zr.Close()
	decoded, err := io.ReadAll(io.LimitReader(zr, maxTelemetryBytes))
	if err != nil && len(decoded) == 0 {
		return raw
	}
	return decoded
}

// telemetryEvents extracts a compact [{eventName, value, metadata}] list from a
// Statsig-style {"events":[...]} payload. It reports false when the body is not
// JSON or carries no events array.
func telemetryEvents(body []byte) ([]map[string]any, bool) {
	var probe struct {
		Events []map[string]json.RawMessage `json:"events"`
	}
	if err := json.Unmarshal(body, &probe); err != nil || len(probe.Events) == 0 {
		return nil, false
	}
	n := len(probe.Events)
	if n > maxTelemetryEvents {
		n = maxTelemetryEvents
	}
	out := make([]map[string]any, 0, n)
	for _, ev := range probe.Events[:n] {
		item := make(map[string]any, 3)
		for _, key := range []string{"eventName", "event_name", "name"} {
			if v, ok := compactTelemetryValue(ev[key]); ok {
				item["eventName"] = v
				break
			}
		}
		for _, key := range []string{"value", "eventValue"} {
			if v, ok := compactTelemetryValue(ev[key]); ok {
				item["value"] = v
				break
			}
		}
		for _, key := range []string{"metadata", "eventMetadata"} {
			if v, ok := compactTelemetryValue(ev[key]); ok {
				item["metadata"] = v
				break
			}
		}
		out = append(out, item)
	}
	return out, true
}

// compactTelemetryValue re-encodes one JSON value compactly, truncating values
// that would bloat the trace.
func compactTelemetryValue(raw json.RawMessage) (any, bool) {
	if len(bytes.TrimSpace(raw)) == 0 || bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
		return nil, false
	}
	compact, err := json.Marshal(json.RawMessage(raw))
	if err != nil || len(compact) == 0 {
		return nil, false
	}
	if len(compact) > maxTelemetryValueTrace {
		return truncateTraceString(string(compact), maxTelemetryValueTrace), true
	}
	return json.RawMessage(compact), true
}

// sanitizeTelemetryBody renders a body as a single trace-safe line, stripping
// control characters that would corrupt the JSONL stream.
func sanitizeTelemetryBody(body []byte) string {
	var b strings.Builder
	b.Grow(len(body))
	for _, r := range string(body) {
		if r == '\n' || r == '\r' || r == '\t' {
			b.WriteByte(' ')
			continue
		}
		if r < 0x20 || r == 0x7f {
			continue
		}
		b.WriteRune(r)
	}
	return truncateTraceString(b.String(), maxTelemetryBodyTrace)
}

func truncateTraceString(s string, max int) string {
	if max <= 0 || len(s) <= max {
		return s
	}
	return s[:max]
}

// drainBody consumes and discards a bounded request body so the connection can
// be reused.
func drainBody(r *http.Request) {
	if r.Body == nil {
		return
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(r.Body, 1<<20))
	_ = r.Body.Close()
}

func writeJSONBytes(w http.ResponseWriter, status int, body []byte) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_, _ = w.Write(body)
}

func writeJSONError(w http.ResponseWriter, status int, code string) {
	body, err := json.Marshal(map[string]string{"error": code})
	if err != nil {
		body = []byte(`{"error":"internal"}`)
	}
	writeJSONBytes(w, status, body)
}
