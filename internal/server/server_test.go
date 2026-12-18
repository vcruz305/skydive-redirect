package server

import (
	"bytes"
	"compress/gzip"
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/pion/webrtc/v4"
	"github.com/pion/webrtc/v4/pkg/media"

	"github.com/vcruz305/skydive-redirect/internal/bridge"
	"github.com/vcruz305/skydive-redirect/internal/certs"
	"github.com/vcruz305/skydive-redirect/internal/protocol"
	"github.com/vcruz305/skydive-redirect/internal/rtc"
)

// --- helpers ---------------------------------------------------------------

func testFFmpeg(t *testing.T) string {
	t.Helper()
	if p := rtc.ResolveFFmpegPath(""); p != "" {
		return p
	}
	t.Skip("ffmpeg not available")
	return ""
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
	return data
}

// skydiveClient replicates Skydive.app's PeerConnection setup: max-bundle,
// loopback ICE, Opus + H.264 sendrecv tracks, and the single negotiated
// DataChannel (label "", id 0).
func skydiveClient(t *testing.T) (*webrtc.PeerConnection, *webrtc.DataChannel, *webrtc.TrackLocalStaticSample, string) {
	t.Helper()

	var se webrtc.SettingEngine
	se.SetIncludeLoopbackCandidate(true)

	me := &webrtc.MediaEngine{}
	if err := me.RegisterDefaultCodecs(); err != nil {
		t.Fatalf("register default codecs: %v", err)
	}
	// Skydive.app offers abs-capture-time for both kinds; without it the answer
	// cannot carry per-frame capture timestamps.
	for _, kind := range []webrtc.RTPCodecType{webrtc.RTPCodecTypeVideo, webrtc.RTPCodecTypeAudio} {
		if err := me.RegisterHeaderExtension(webrtc.RTPHeaderExtensionCapability{URI: rtc.AbsCaptureTimeURI}, kind); err != nil {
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
		t.Fatal("client offer SDP missing ICE candidates")
	}
	return pc, dc, video, local.SDP
}

// wireMessage is a decoded server -> client SkydiveEvents/1 message.
type wireMessage struct {
	Type          string `json:"type"`
	Delivery      string `json:"delivery"`
	ClientEventID string `json:"client_event_id"`
	SubmissionID  string `json:"submission_id"`
	LabelID       string `json:"label_id"`
	Title         string `json:"title"`
	BatchSeq      int    `json:"batch_seq"`
	Code          string `json:"code"`
	Error         struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
	Session struct {
		ID            string          `json:"id"`
		StateRevision *int            `json:"state_revision"`
		History       json.RawMessage `json:"history"`
		WindowIndex   *int            `json:"window_index"`
	} `json:"session"`
	Updates []struct {
		Op      string         `json:"op"`
		ID      string         `json:"command_id"`
		Command map[string]any `json:"command"`
	} `json:"updates"`
}

type msgSink struct {
	mu   sync.Mutex
	msgs []wireMessage
}

func (s *msgSink) add(data []byte) {
	var m wireMessage
	if err := json.Unmarshal(data, &m); err != nil {
		return
	}
	s.mu.Lock()
	s.msgs = append(s.msgs, m)
	s.mu.Unlock()
}

func (s *msgSink) snapshot() []wireMessage {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]wireMessage(nil), s.msgs...)
}

func (s *msgSink) waitFor(t *testing.T, d time.Duration, desc string, pred func([]wireMessage) bool) []wireMessage {
	t.Helper()
	deadline := time.Now().Add(d)
	for {
		msgs := s.snapshot()
		if pred(msgs) {
			return msgs
		}
		if time.Now().After(deadline) {
			b, _ := json.Marshal(msgs)
			t.Fatalf("timeout waiting for %s; got %s", desc, b)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func messageTypes(msgs []wireMessage) []string {
	out := make([]string, 0, len(msgs))
	for _, m := range msgs {
		out = append(out, m.Type)
	}
	return out
}

func hasCommand(msgs []wireMessage, typ string) bool {
	for _, m := range msgs {
		for _, u := range m.Updates {
			if s, _ := u.Command["type"].(string); s == typ {
				return true
			}
		}
	}
	return false
}

func hasLabel(msgs []wireMessage, title string) bool {
	for _, m := range msgs {
		if m.Type == "computer.label.updated" && m.Title == title {
			return true
		}
	}
	return false
}

func writeTestJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(v)
}

// testJWT builds an unsigned JWT carrying claims, enough for the emulator's
// identity extraction (which never verifies signatures).
func testJWT(t *testing.T, claims map[string]any) string {
	t.Helper()
	enc := base64.RawURLEncoding
	header, err := json.Marshal(map[string]string{"alg": "none", "typ": "JWT"})
	if err != nil {
		t.Fatalf("marshal jwt header: %v", err)
	}
	payload, err := json.Marshal(claims)
	if err != nil {
		t.Fatalf("marshal jwt payload: %v", err)
	}
	return enc.EncodeToString(header) + "." + enc.EncodeToString(payload) + ".sig"
}

// newTrustingClient returns an HTTPS client that trusts only the emulator CA
// and presents the given SNI, mimicking Skydive.app.
func newTrustingClient(t *testing.T, caPath, serverName string) *http.Client {
	t.Helper()
	pemBytes, err := os.ReadFile(caPath)
	if err != nil {
		t.Fatalf("read CA cert: %v", err)
	}
	pool := x509.NewCertPool()
	if !pool.AppendCertsFromPEM(pemBytes) {
		t.Fatal("failed to load emulator CA into pool")
	}
	return &http.Client{
		Timeout: 30 * time.Second,
		Transport: &http.Transport{
			TLSClientConfig: &tls.Config{
				RootCAs:    pool,
				ServerName: serverName,
				MinVersion: tls.VersionTLS12,
				// The test listener speaks HTTP/1.1 only; pinning ALPN avoids
				// negotiating h2 against a plain http.Server.
				NextProtos: []string{"http/1.1"},
			},
		},
	}
}

func doJSON(t *testing.T, c *http.Client, method, url string, body []byte, headers map[string]string) (*http.Response, []byte) {
	t.Helper()
	var rdr io.Reader
	if body != nil {
		rdr = bytes.NewReader(body)
	}
	req, err := http.NewRequest(method, url, rdr)
	if err != nil {
		t.Fatalf("new request %s %s: %v", method, url, err)
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	resp, err := c.Do(req)
	if err != nil {
		t.Fatalf("%s %s: %v", method, url, err)
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read %s %s body: %v", method, url, err)
	}
	return resp, data
}

// chatRequest is a decoded /chat/completions request from the bridge.
type chatRequest struct {
	Model    string `json:"model"`
	Messages []struct {
		Role    string          `json:"role"`
		Content json.RawMessage `json:"content"`
	} `json:"messages"`
}

func (r chatRequest) body() string {
	b, _ := json.Marshal(r)
	return string(b)
}

// --- the end-to-end test ---------------------------------------------------

// freePort reserves and releases a loopback port, returning it as an address.
func freePort(t *testing.T) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("reserve port: %v", err)
	}
	addr := ln.Addr().String()
	if err := ln.Close(); err != nil {
		t.Fatalf("release port: %v", err)
	}
	return addr
}

// TestListenAndServeGracefulShutdown covers the production listen path:
// TLS socket, healthz reachable, and a clean return on context cancellation.
func TestListenAndServeGracefulShutdown(t *testing.T) {
	dir := t.TempDir()
	bundle, err := certs.Ensure(dir, nil)
	if err != nil {
		t.Fatalf("certs.Ensure: %v", err)
	}

	addr := freePort(t)
	srv, err := New(Config{
		ListenAddr: addr,
		TLSConfig:  bundle.TLSConfig,
		BridgeConfig: bridge.Config{
			OpenAIBaseURL: "http://127.0.0.1:1/v1",
			VisionMode:    bridge.VisionOff,
			MockActions:   true,
		},
	})
	if err != nil {
		t.Fatalf("server.New: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	go func() { errCh <- srv.ListenAndServe(ctx) }()

	client := newTrustingClient(t, bundle.CACertPath, "chatgpt.com")
	deadline := time.Now().Add(10 * time.Second)
	var lastErr error
	for {
		resp, err := client.Get("https://" + addr + "/healthz")
		if err == nil {
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				break
			}
			lastErr = fmt.Errorf("status %d", resp.StatusCode)
		} else {
			lastErr = err
		}
		if time.Now().After(deadline) {
			t.Fatalf("healthz never became reachable: %v", lastErr)
		}
		time.Sleep(20 * time.Millisecond)
	}

	cancel()
	select {
	case err := <-errCh:
		if err != nil {
			t.Fatalf("ListenAndServe returned %v, want nil after cancellation", err)
		}
	case <-time.After(15 * time.Second):
		t.Fatal("ListenAndServe did not return after context cancellation")
	}
	if got := srv.ActiveSessions(); got != 0 {
		t.Fatalf("ActiveSessions = %d after shutdown, want 0", got)
	}
	if err := srv.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	// Idempotent.
	if err := srv.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
}

func TestServerEndToEnd(t *testing.T) {
	ffmpegPath := testFFmpeg(t)

	dir := t.TempDir()
	bundle, err := certs.Ensure(dir, nil)
	if err != nil {
		t.Fatalf("certs.Ensure: %v", err)
	}
	annexB := encodeTestH264(t, ffmpegPath, filepath.Join(dir, "frame.h264"))

	// Mock OpenAI-compatible endpoint: advertises one model and answers with a
	// two-step action plan once the screenshot arrives.
	var (
		chatMu sync.Mutex
		chats  []chatRequest
		step   int
		model  = "test-vlm"
	)
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		writeTestJSON(w, map[string]any{"data": []any{map[string]any{"id": model}}})
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var req chatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Errorf("decode chat request: %v", err)
			http.Error(w, "bad request", http.StatusBadRequest)
			return
		}
		chatMu.Lock()
		chats = append(chats, req)
		step++
		n := step
		chatMu.Unlock()

		if n == 1 {
			writeTestJSON(w, map[string]any{
				"choices": []any{map[string]any{
					"message": map[string]any{
						"content": `{"label":"clicking Settings","actions":[{"type":"click","x":864,"y":279,"button":"left"}],"done":false}`,
					},
				}},
			})
			return
		}
		writeTestJSON(w, map[string]any{
			"choices": []any{map[string]any{
				"message": map[string]any{
					"content": "```json\n{\"label\":\"finished\",\"actions\":[{\"type\":\"stop\"}],\"done\":true}\n```",
				},
			}},
		})
	})
	mock := httptest.NewServer(mux)
	defer mock.Close()

	tracePath := filepath.Join(dir, "wire.jsonl")
	srv, err := New(Config{
		ListenAddr: "127.0.0.1:0",
		TLSConfig:  bundle.TLSConfig,
		RTCConfig: rtc.Config{
			FFmpegPath:         ffmpegPath,
			IncludeLoopbackICE: true,
		},
		BridgeConfig: bridge.Config{
			OpenAIBaseURL: mock.URL + "/v1",
			OpenAIAPIKey:  "test-key",
			Model:         model,
			VisionMode:    bridge.VisionOn,
			MaxSteps:      4,
		},
		ExtraGates: []string{"custom-extra-gate"},
		TracePath:  tracePath,
	})
	if err != nil {
		t.Fatalf("server.New: %v", err)
	}
	t.Cleanup(func() { _ = srv.Close() })

	// Real TLS listener on an ephemeral loopback port.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	tlsLn := tls.NewListener(ln, bundle.TLSConfig)
	httpSrv := &http.Server{Handler: srv.Handler()}
	go func() { _ = httpSrv.Serve(tlsLn) }()
	t.Cleanup(func() { _ = httpSrv.Close() })

	base := "https://" + ln.Addr().String()
	client := newTrustingClient(t, bundle.CACertPath, "chatgpt.com")
	abClient := newTrustingClient(t, bundle.CACertPath, "ab.chatgpt.com")

	// --- GET /healthz ------------------------------------------------------
	resp, body := doJSON(t, client, http.MethodGet, base+"/healthz", nil, nil)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("/healthz status = %d, want 200", resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "application/json") {
		t.Fatalf("/healthz content-type = %q", ct)
	}
	var health struct {
		Status         string `json:"status"`
		ActiveSessions int    `json:"active_sessions"`
		OpenAIBaseURL  string `json:"openai_base_url"`
		Model          string `json:"model"`
		VisionMode     string `json:"vision_mode"`
		MockActions    bool   `json:"mock_actions"`
	}
	if err := json.Unmarshal(body, &health); err != nil {
		t.Fatalf("decode /healthz: %v (%s)", err, body)
	}
	if health.Status != "ok" || health.ActiveSessions != 0 {
		t.Fatalf("/healthz = %+v", health)
	}
	if health.OpenAIBaseURL != mock.URL+"/v1" || health.Model != model || health.VisionMode != "on" || health.MockActions {
		t.Fatalf("/healthz config echo = %+v", health)
	}

	// Cert must also cover ab.chatgpt.com.
	resp, _ = doJSON(t, abClient, http.MethodGet, base+"/healthz", nil, nil)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("ab.chatgpt.com /healthz status = %d", resp.StatusCode)
	}

	// --- GET /backend-api/tbo/primary -------------------------------------
	resp, body = doJSON(t, client, http.MethodGet, base+"/backend-api/tbo/primary", nil, nil)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("/backend-api/tbo/primary status = %d", resp.StatusCode)
	}
	var tbo struct {
		Selection struct {
			Available bool `json:"available"`
		} `json:"selection"`
	}
	if err := json.Unmarshal(body, &tbo); err != nil {
		t.Fatalf("decode tbo: %v (%s)", err, body)
	}
	if tbo.Selection.Available {
		t.Fatalf("tbo selection.available = true, want false")
	}

	// --- GET /backend-api/wham/usage (JWT identity echo) ------------------
	jwt := testJWT(t, map[string]any{
		"https://api.openai.com/auth": map[string]any{
			"chatgpt_user_id":    "user-e2e-123",
			"chatgpt_account_id": "acct-jwt-999",
		},
	})
	resp, body = doJSON(t, client, http.MethodGet, base+"/backend-api/wham/usage", nil, map[string]string{
		"Authorization":      "Bearer " + jwt,
		"ChatGPT-Account-ID": "acct-header-777",
	})
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("/backend-api/wham/usage status = %d", resp.StatusCode)
	}
	var wham struct {
		UserID       string `json:"user_id"`
		AccountID    string `json:"account_id"`
		LimitReached bool   `json:"limit_reached"`
		HasCredits   bool   `json:"has_credits"`
		RateLimit    struct {
			Allowed bool `json:"allowed"`
		} `json:"rate_limit"`
	}
	if err := json.Unmarshal(body, &wham); err != nil {
		t.Fatalf("decode wham: %v (%s)", err, body)
	}
	if wham.UserID != "user-e2e-123" {
		t.Fatalf("wham user_id = %q, want user-e2e-123", wham.UserID)
	}
	if wham.AccountID != "acct-header-777" {
		t.Fatalf("wham account_id = %q, want acct-header-777", wham.AccountID)
	}
	if wham.LimitReached || !wham.HasCredits || !wham.RateLimit.Allowed {
		t.Fatalf("wham flags = %+v", wham)
	}

	// --- POST /v1/initialize ----------------------------------------------
	resp, body = doJSON(t, abClient, http.MethodPost, base+"/v1/initialize", []byte(`{"user":{"userID":"e2e"}}`), nil)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("/v1/initialize status = %d", resp.StatusCode)
	}
	var statsig struct {
		HasUpdates   bool `json:"has_updates"`
		FeatureGates map[string]struct {
			Value bool `json:"value"`
		} `json:"feature_gates"`
	}
	if err := json.Unmarshal(body, &statsig); err != nil {
		t.Fatalf("decode initialize: %v (%s)", err, body)
	}
	if !statsig.HasUpdates {
		t.Fatal("initialize has_updates = false")
	}
	if g, ok := statsig.FeatureGates[protocol.StatsigDJB2("skydive-onboarding")]; !ok || !g.Value {
		t.Fatalf("initialize missing enabled skydive-onboarding (djb2) gate")
	}
	if g, ok := statsig.FeatureGates[protocol.StatsigSHA256Base64("skydive-recordings")]; !ok || !g.Value {
		t.Fatalf("initialize missing enabled skydive-recordings (sha256) gate")
	}
	if g, ok := statsig.FeatureGates[protocol.StatsigSHA256Base64("custom-extra-gate")]; !ok || !g.Value {
		t.Fatalf("initialize missing extra gate from config")
	}
	// Prefix form must also work.
	resp, _ = doJSON(t, abClient, http.MethodPost, base+"/v1/initialize/", []byte(`{}`), nil)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("/v1/initialize/ status = %d", resp.StatusCode)
	}

	// --- POST /v1/rgstr (and friends) -> 202 {} ---------------------------
	for _, path := range []string{"/v1/rgstr", "/ces/v1/rgstr", "/backend-api/conversation/voice/skydive/feedback/complete"} {
		resp, body = doJSON(t, abClient, http.MethodPost, base+path, []byte(`{"events":[{"name":"x"}]}`), nil)
		if resp.StatusCode != http.StatusAccepted {
			t.Fatalf("%s status = %d, want 202", path, resp.StatusCode)
		}
		if strings.TrimSpace(string(body)) != "{}" {
			t.Fatalf("%s body = %q, want {}", path, body)
		}
	}

	// Skydive gzips its Statsig batches; the 202 must not depend on decoding.
	var gz bytes.Buffer
	zw := gzip.NewWriter(&gz)
	if _, err := zw.Write([]byte(`{"events":[{"eventName":"skydive_e2e_telemetry","value":1,"metadata":{"detail":"gzip"}}]}`)); err != nil {
		t.Fatalf("gzip write: %v", err)
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("gzip close: %v", err)
	}
	gzReq, err := http.NewRequest(http.MethodPost, base+"/ces/v1/rgstr", bytes.NewReader(gz.Bytes()))
	if err != nil {
		t.Fatalf("new gzip request: %v", err)
	}
	gzReq.Header.Set("Content-Type", "application/json")
	gzReq.Header.Set("Content-Encoding", "gzip")
	gzResp, err := abClient.Do(gzReq)
	if err != nil {
		t.Fatalf("POST gzipped /ces/v1/rgstr: %v", err)
	}
	gzBody, _ := io.ReadAll(gzResp.Body)
	_ = gzResp.Body.Close()
	if gzResp.StatusCode != http.StatusAccepted {
		t.Fatalf("gzipped /ces/v1/rgstr status = %d, want 202 (%s)", gzResp.StatusCode, gzBody)
	}

	// A corrupt gzip body (declared encoded) must still answer 202.
	badReq, err := http.NewRequest(http.MethodPost, base+"/ces/v1/rgstr", bytes.NewReader([]byte("not gzip at all")))
	if err != nil {
		t.Fatalf("new bad gzip request: %v", err)
	}
	badReq.Header.Set("Content-Encoding", "gzip")
	badResp, err := abClient.Do(badReq)
	if err != nil {
		t.Fatalf("POST corrupt gzip /ces/v1/rgstr: %v", err)
	}
	_, _ = io.Copy(io.Discard, badResp.Body)
	_ = badResp.Body.Close()
	if badResp.StatusCode != http.StatusAccepted {
		t.Fatalf("corrupt gzip /ces/v1/rgstr status = %d, want 202", badResp.StatusCode)
	}

	// --- HEAD/GET /robots.txt -> 200 --------------------------------------
	resp, body = doJSON(t, abClient, http.MethodHead, base+"/robots.txt", nil, nil)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("HEAD /robots.txt status = %d, want 200", resp.StatusCode)
	}
	if len(body) != 0 {
		t.Fatalf("HEAD /robots.txt body = %q, want empty", body)
	}
	for _, meth := range []string{http.MethodGet, http.MethodHead} {
		resp, body = doJSON(t, client, meth, base+"/robots.txt", nil, nil)
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("%s /robots.txt status = %d, want 200", meth, resp.StatusCode)
		}
		if meth == http.MethodGet && !strings.Contains(string(body), "User-agent: *") {
			t.Fatalf("GET /robots.txt body = %q", body)
		}
	}

	// --- POST /otlp/v1/{metrics,traces,logs} -> 202 {} --------------------
	for _, path := range []string{"/otlp/v1/metrics", "/otlp/v1/traces", "/otlp/v1/logs"} {
		resp, body = doJSON(t, client, http.MethodPost, base+path, []byte(`{"resourceMetrics":[]}`), nil)
		if resp.StatusCode != http.StatusAccepted {
			t.Fatalf("POST %s status = %d, want 202", path, resp.StatusCode)
		}
		if strings.TrimSpace(string(body)) != "{}" {
			t.Fatalf("POST %s body = %q, want {}", path, body)
		}
	}

	// --- unknown route -> 404 --------------------------------------------
	resp, body = doJSON(t, client, http.MethodGet, base+"/nope", nil, nil)
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("/nope status = %d, want 404", resp.StatusCode)
	}
	if strings.TrimSpace(string(body)) != `{"error":"not_found"}` {
		t.Fatalf("/nope body = %q", body)
	}

	// --- oversized offer -> 413 ------------------------------------------
	huge := bytes.Repeat([]byte("a"), protocol.MaxOfferBytes+1)
	resp, _ = doJSON(t, client, http.MethodPost, base+"/realtime/sd", huge, nil)
	if resp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("oversized offer status = %d, want 413", resp.StatusCode)
	}

	// --- POST /realtime/sd + full WebRTC session --------------------------
	pc, dc, videoTrack, offerSDP := skydiveClient(t)

	sink := &msgSink{}
	dcOpen := make(chan struct{}, 1)
	dc.OnOpen(func() {
		select {
		case dcOpen <- struct{}{}:
		default:
		}
	})
	dc.OnMessage(func(msg webrtc.DataChannelMessage) {
		sink.add(msg.Data)
	})

	// Skydive asks for a specific task-state revision and history session; the
	// emulator must echo both back inside session.created.session or the app
	// closes the DataChannel (~1ms after the event).
	offerJSON, err := json.Marshal(map[string]any{
		"session": map[string]any{
			"client":         "skydive-e2e",
			"state_snapshot": map[string]any{"revision": 7},
			"history": map[string]any{
				"id":     "hist_1",
				"number": 1,
				"resume": true,
			},
		},
		"transport": map[string]any{
			"type": "webrtc",
			"sdp":  offerSDP,
		},
	})
	if err != nil {
		t.Fatalf("marshal offer: %v", err)
	}
	resp, body = doJSON(t, client, http.MethodPost, base+"/realtime/sd", offerJSON, nil)
	if resp.StatusCode != http.StatusCreated {
		t.Fatalf("/realtime/sd status = %d, want 201 (%s)", resp.StatusCode, body)
	}
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "application/json") {
		t.Fatalf("/realtime/sd content-type = %q", ct)
	}

	var answer protocol.AnswerResponse
	if err := json.Unmarshal(body, &answer); err != nil {
		t.Fatalf("decode answer: %v (%s)", err, body)
	}
	if answer.Session.ID == "" {
		t.Fatal("answer session.id is empty")
	}
	if answer.Transport.Type != protocol.TransportWebRTC {
		t.Fatalf("answer transport.type = %q, want webrtc", answer.Transport.Type)
	}
	if !strings.Contains(answer.Transport.SDP, "a=candidate:") {
		t.Fatalf("answer SDP has no ICE candidates:\n%s", answer.Transport.SDP)
	}

	if err := pc.SetRemoteDescription(webrtc.SessionDescription{
		Type: webrtc.SDPTypeAnswer,
		SDP:  answer.Transport.SDP,
	}); err != nil {
		t.Fatalf("client set remote description: %v", err)
	}

	select {
	case <-dcOpen:
	case <-time.After(15 * time.Second):
		t.Fatalf("datachannel never opened; messages=%v", messageTypes(sink.snapshot()))
	}
	if dc.ID() == nil || *dc.ID() != 0 {
		t.Fatalf("client datachannel id = %v, want 0", dc.ID())
	}
	if got := srv.ActiveSessions(); got != 1 {
		t.Fatalf("ActiveSessions = %d, want 1", got)
	}

	created := sink.waitFor(t, 10*time.Second, "session.created echo", func(msgs []wireMessage) bool {
		for _, m := range msgs {
			if m.Type == "session.created" && m.Session.ID == answer.Session.ID {
				return true
			}
		}
		return false
	})
	var createdMsg *wireMessage
	for i := range created {
		if created[i].Type == "session.created" {
			createdMsg = &created[i]
			break
		}
	}
	if createdMsg == nil {
		t.Fatalf("no session.created: %v", messageTypes(created))
	}
	if createdMsg.Session.StateRevision == nil || *createdMsg.Session.StateRevision != 7 {
		t.Fatalf("session.created state_revision = %v, want 7", createdMsg.Session.StateRevision)
	}
	var echoedHistory struct {
		ID     string `json:"id"`
		Number int    `json:"number"`
		Resume bool   `json:"resume"`
	}
	if err := json.Unmarshal(createdMsg.Session.History, &echoedHistory); err != nil {
		t.Fatalf("session.created history: %v (%s)", err, createdMsg.Session.History)
	}
	if echoedHistory.ID != "hist_1" || echoedHistory.Number != 1 || !echoedHistory.Resume {
		t.Fatalf("session.created history = %+v", echoedHistory)
	}
	// The offer above carries history WITHOUT window_index. Skydive.app closes
	// the DataChannel (0x100b91f74) unless session.created supplies a
	// non-negative window_index, so it must default to 0.
	if createdMsg.Session.WindowIndex == nil {
		t.Fatalf("session.created omitted window_index; Skydive would reject the history session")
	}
	if got := *createdMsg.Session.WindowIndex; got != 0 {
		t.Fatalf("session.created window_index = %d, want 0", got)
	}

	// Push real H.264 keyframes so LatestFrameJPEG has something to decode.
	stopFrames := make(chan struct{})
	framesDone := make(chan struct{})
	go func() {
		defer close(framesDone)
		ticker := time.NewTicker(40 * time.Millisecond)
		defer ticker.Stop()
		for {
			select {
			case <-stopFrames:
				return
			case <-ticker.C:
				_ = videoTrack.WriteSample(media.Sample{
					Data:     append([]byte(nil), annexB...),
					Duration: 33 * time.Millisecond,
				})
			}
		}
	}()
	defer func() {
		close(stopFrames)
		<-framesDone
	}()
	time.Sleep(750 * time.Millisecond)

	if err := dc.SendText(`{"type":"input.text.append","event_id":"evt_e2e","submission_id":"sub_e2e","text":"click the settings icon"}`); err != nil {
		t.Fatalf("client send input.text.append: %v", err)
	}

	sink.waitFor(t, 15*time.Second, "input.accepted", func(msgs []wireMessage) bool {
		for _, m := range msgs {
			if m.Type == "input.accepted" {
				if m.Delivery != protocol.DeliveryInferenceTransport {
					t.Fatalf("input.accepted delivery = %q, want %q", m.Delivery, protocol.DeliveryInferenceTransport)
				}
				if m.ClientEventID != "evt_e2e" {
					t.Fatalf("input.accepted client_event_id = %q", m.ClientEventID)
				}
				return true
			}
		}
		return false
	})

	msgs := sink.waitFor(t, 20*time.Second, "first command batch", func(msgs []wireMessage) bool {
		return hasCommand(msgs, "computer.click")
	})
	if !hasLabel(msgs, "clicking Settings") {
		t.Fatalf("missing label from model: %v", messageTypes(msgs))
	}
	var firstBatch *wireMessage
	for i := range msgs {
		if msgs[i].Type == "computer.commands" && hasCommand([]wireMessage{msgs[i]}, "computer.click") {
			firstBatch = &msgs[i]
			break
		}
	}
	if firstBatch == nil || firstBatch.BatchSeq != 1 {
		t.Fatalf("unexpected first batch: %+v", firstBatch)
	}
	// Skydive's computer.click acts at the current cursor, so a click carrying
	// coordinates must arrive as computer.move followed by computer.click.
	if len(firstBatch.Updates) != 2 {
		t.Fatalf("first batch updates = %d, want 2: %+v", len(firstBatch.Updates), firstBatch.Updates)
	}
	if firstBatch.Updates[0].ID != "cmd_1_1" || firstBatch.Updates[0].Op != "ready" {
		t.Fatalf("unexpected update: %+v", firstBatch.Updates[0])
	}
	if typ, _ := firstBatch.Updates[0].Command["type"].(string); typ != "computer.move" {
		t.Fatalf("first command type = %q, want computer.move", typ)
	}
	if typ, _ := firstBatch.Updates[1].Command["type"].(string); typ != "computer.click" {
		t.Fatalf("second command type = %q, want computer.click", typ)
	}
	for axis, want := range map[string]float64{"x": 864, "y": 279} {
		spec, ok := firstBatch.Updates[0].Command[axis].(map[string]any)
		if !ok {
			t.Fatalf("move %s = %v, want nested {absolute:...}", axis, firstBatch.Updates[0].Command[axis])
		}
		if n, _ := spec["absolute"].(float64); n != want {
			t.Fatalf("move %s.absolute = %v, want %v", axis, spec["absolute"], want)
		}
	}

	// The bridge must have sent the decoded JPEG to the model.
	chatMu.Lock()
	gotChats := append([]chatRequest(nil), chats...)
	chatMu.Unlock()
	if len(gotChats) == 0 {
		t.Fatal("mock model received no chat completion request")
	}
	firstReq := gotChats[0].body()
	if !strings.Contains(firstReq, "image_url") {
		t.Fatalf("first model request had no image_url: %s", firstReq)
	}
	if !strings.Contains(firstReq, "data:image/jpeg;base64,") {
		t.Fatalf("first model request had no JPEG data URL: %s", firstReq)
	}
	if gotChats[0].Model != model {
		t.Fatalf("model = %q, want %q", gotChats[0].Model, model)
	}

	// Return command results; the model's second step stops the turn.
	if err := dc.SendText(`{"type":"computer.command.results","batch_seq":1,"results":[{"id":"cmd_1_1","ok":true,"outcome":"success"}]}`); err != nil {
		t.Fatalf("client send command results: %v", err)
	}

	sink.waitFor(t, 20*time.Second, "final stop + finished label", func(msgs []wireMessage) bool {
		return hasCommand(msgs, "computer.stop") && hasLabel(msgs, "finished")
	})

	// --- clean shutdown ---------------------------------------------------
	if err := pc.Close(); err != nil {
		t.Fatalf("client pc.Close: %v", err)
	}
	deadline := time.Now().Add(15 * time.Second)
	for srv.ActiveSessions() != 0 {
		if time.Now().After(deadline) {
			t.Fatalf("ActiveSessions = %d after client close, want 0", srv.ActiveSessions())
		}
		time.Sleep(20 * time.Millisecond)
	}

	// The JSONL trace must be present and must never contain the JWT.
	traceBytes, err := os.ReadFile(tracePath)
	if err != nil {
		t.Fatalf("read trace file: %v", err)
	}
	trace := string(traceBytes)
	if !strings.Contains(trace, `"dir":"http"`) {
		t.Fatalf("trace has no http records:\n%s", trace)
	}
	if !strings.Contains(trace, "/realtime/sd") {
		t.Fatalf("trace has no /realtime/sd record")
	}
	if strings.Contains(trace, jwt) {
		t.Fatal("trace file leaked the Authorization bearer token")
	}
	if !strings.Contains(trace, `"dir":"in"`) || !strings.Contains(trace, `"dir":"out"`) {
		t.Fatalf("trace has no bridge wire records")
	}
	// The offer's session summary must be traced for live debugging.
	if !strings.Contains(trace, `"kind":"offer_session"`) {
		t.Fatalf("trace has no offer_session record")
	}
	if !strings.Contains(trace, `"state_revision":7`) {
		t.Fatalf("trace offer_session summary missing state_revision 7")
	}
	if strings.Contains(trace, "Authorization") {
		t.Fatalf("trace leaked an Authorization header")
	}
	// SDP negotiation, negotiated tracks and video frames must all be visible,
	// yet ICE credentials / DTLS fingerprints must never reach the file.
	for _, want := range []string{`"kind":"sdp"`, `"kind":"track"`, `"kind":"video_frame"`, "abs-capture-time"} {
		if !strings.Contains(trace, want) {
			t.Fatalf("trace missing %s", want)
		}
	}
	for _, secret := range []string{"ice-ufrag", "ice-pwd", "fingerprint"} {
		if strings.Contains(trace, secret) {
			t.Fatalf("trace leaked SDP secret %q", secret)
		}
	}
	// /rgstr telemetry bodies must be traced (sanitized) for live debugging.
	if !strings.Contains(trace, `"kind":"telemetry"`) {
		t.Fatalf("trace has no telemetry record")
	}
	if !strings.Contains(trace, "skydive_e2e_telemetry") {
		t.Fatalf("trace telemetry record missing the gzipped event name")
	}
	if !strings.Contains(trace, `"path":"/ces/v1/rgstr"`) {
		t.Fatalf("trace telemetry record missing the /ces/v1/rgstr path")
	}
	for _, line := range strings.Split(strings.TrimSpace(trace), "\n") {
		if line == "" {
			continue
		}
		if !json.Valid([]byte(line)) {
			t.Fatalf("trace line is not valid JSON (body sanitization failed): %q", line)
		}
	}
}

// TestLogSDPRedactsICECredentials locks the SDP trace contract: media, codec,
// direction and extmap lines are recorded, but ICE credentials and DTLS
// fingerprints never reach the JSONL file.
func TestLogSDPRedactsICECredentials(t *testing.T) {
	offer := strings.Join([]string{
		"v=0",
		"o=- 1 2 IN IP4 127.0.0.1",
		"s=-",
		"t=0 0",
		"a=group:BUNDLE 0 1 2",
		"m=audio 9 UDP/TLS/RTP/SAVPF 111",
		"a=mid:0",
		"a=sendrecv",
		"a=rtpmap:111 opus/48000/2",
		"a=extmap:4 http://www.webrtc.org/experiments/rtp-hdrext/abs-capture-time",
		"a=ice-ufrag:uFrAgSeCrEt",
		"a=ice-pwd:pWdSeCrEtSeCrEt",
		"a=fingerprint:sha-256 AA:BB:CC:DD:EE:FF:00:11",
	}, "\r\n")
	answer := strings.Join([]string{
		"v=0",
		"m=video 9 UDP/TLS/RTP/SAVPF 96",
		"a=mid:1",
		"a=recvonly",
		"a=rtpmap:96 H264/90000",
		"a=fmtp:96 level-asymmetry-allowed=1;packetization-mode=1",
		"a=rtcp-fb:96 nack pli",
		"a=extmap:4 http://www.webrtc.org/experiments/rtp-hdrext/abs-capture-time",
		"a=ice-ufrag:uFrAgSeCrEt2",
		"a=ice-pwd:pWdSeCrEtSeCrEt2",
		"a=fingerprint:sha-256 11:22:33:44:55:66:77:88",
		"m=application 9 UDP/DTLS/SCTP webrtc-datachannel",
		"a=mid:2",
		"a=sendrecv",
	}, "\r\n")

	path := filepath.Join(t.TempDir(), "trace.jsonl")
	tw, err := newTraceWriter(path)
	if err != nil {
		t.Fatalf("newTraceWriter: %v", err)
	}
	tw.logSDP("sess_sdp", offer, answer)
	if err := tw.Close(); err != nil {
		t.Fatalf("close trace: %v", err)
	}

	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read trace: %v", err)
	}
	line := strings.TrimSpace(string(raw))
	for _, secret := range []string{"uFrAgSeCrEt", "pWdSeCrEt", "fingerprint", "ice-ufrag", "ice-pwd"} {
		if strings.Contains(line, secret) {
			t.Fatalf("trace leaked %q: %s", secret, line)
		}
	}

	var rec struct {
		Dir         string   `json:"dir"`
		Kind        string   `json:"kind"`
		SessionID   string   `json:"session_id"`
		OfferMedia  []string `json:"offer_media"`
		AnswerMedia []string `json:"answer_media"`
	}
	if err := json.Unmarshal([]byte(line), &rec); err != nil {
		t.Fatalf("trace line is not valid JSON: %v (%s)", err, line)
	}
	if rec.Dir != "http" || rec.Kind != "sdp" || rec.SessionID != "sess_sdp" {
		t.Fatalf("trace record = %+v", rec)
	}
	if !containsLine(rec.OfferMedia, "m=audio 9 UDP/TLS/RTP/SAVPF 111") {
		t.Fatalf("offer media lines missing the audio m-line: %v", rec.OfferMedia)
	}
	if !containsLine(rec.AnswerMedia, "a=fmtp:96 level-asymmetry-allowed=1;packetization-mode=1") {
		t.Fatalf("answer media lines missing fmtp: %v", rec.AnswerMedia)
	}
	if !containsLine(rec.AnswerMedia, "a=recvonly") {
		t.Fatalf("answer media lines missing the direction: %v", rec.AnswerMedia)
	}
	extSeen := false
	for _, l := range rec.AnswerMedia {
		if strings.HasPrefix(l, "a=extmap:4 http://www.webrtc.org/experiments/rtp-hdrext/abs-capture-time") {
			extSeen = true
		}
	}
	if !extSeen {
		t.Fatalf("answer media lines missing abs-capture-time extmap: %v", rec.AnswerMedia)
	}
}

func containsLine(lines []string, want string) bool {
	for _, l := range lines {
		if l == want {
			return true
		}
	}
	return false
}

// TestLogVideoFrameSamplesEarlyFramesOnly keeps the trace useful without
// flooding it: frames 1-5 and every 20th afterwards.
func TestLogVideoFrameSamplesEarlyFramesOnly(t *testing.T) {
	path := filepath.Join(t.TempDir(), "frames.jsonl")
	tw, err := newTraceWriter(path)
	if err != nil {
		t.Fatalf("newTraceWriter: %v", err)
	}
	for _, count := range []uint64{1, 2, 5, 6, 19, 20, 40} {
		tw.logVideoFrame("sess_v", count, 1024, count == 1, 4_000_000_000_000+int64(count), false)
	}
	if err := tw.Close(); err != nil {
		t.Fatalf("close trace: %v", err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read trace: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	if len(lines) != 5 {
		t.Fatalf("logged %d frames, want 5 (1,2,5,20,40): %s", len(lines), raw)
	}
	for _, line := range lines {
		var rec struct {
			Dir     string `json:"dir"`
			Kind    string `json:"kind"`
			Capture int64  `json:"capture_ntp_ms"`
		}
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			t.Fatalf("invalid frame record %q: %v", line, err)
		}
		if rec.Dir != "rtc" || rec.Kind != "video_frame" || rec.Capture <= 0 {
			t.Fatalf("frame record = %+v", rec)
		}
	}
}
