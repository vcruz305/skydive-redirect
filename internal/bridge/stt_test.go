package bridge

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestSTTClientTranscribeMultipartAndAuth(t *testing.T) {
	var gotAuth, gotModel, gotFormat, gotFilename string
	var gotAudio []byte

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/audio/transcriptions" {
			http.Error(w, "bad path: "+r.URL.Path, http.StatusNotFound)
			return
		}
		gotAuth = r.Header.Get("Authorization")
		if err := r.ParseMultipartForm(1 << 20); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		gotModel = r.FormValue("model")
		gotFormat = r.FormValue("response_format")
		f, hdr, err := r.FormFile("file")
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		defer f.Close()
		gotFilename = hdr.Filename
		gotAudio, _ = io.ReadAll(f)

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]string{"text": "  open   calculator  "})
	}))
	defer srv.Close()

	c := newSTTClient(srv.URL+"/v1", "secret-token", "whisper-small")
	text, err := c.Transcribe(context.Background(), []byte("OggS-fake-opus"), "utterance.ogg")
	if err != nil {
		t.Fatalf("Transcribe: %v", err)
	}
	if text != "open calculator" {
		t.Fatalf("got %q, want %q", text, "open calculator")
	}
	if gotAuth != "Bearer secret-token" {
		t.Fatalf("Authorization=%q", gotAuth)
	}
	if gotModel != "whisper-small" || gotFormat != "json" || gotFilename != "utterance.ogg" {
		t.Fatalf("fields model=%q format=%q file=%q", gotModel, gotFormat, gotFilename)
	}
	if string(gotAudio) != "OggS-fake-opus" {
		t.Fatalf("audio payload mismatch: %q", string(gotAudio))
	}

	if cleanTranscript("... ! ? ") != "" {
		t.Fatalf("expected punctuation-only transcript to clean to empty")
	}
}

type resettableTransport struct {
	*fakeTransport
	resets atomic.Int32
}

func (r *resettableTransport) ResetAudioInput() {
	r.resets.Add(1)
}

func TestSessionHandleAudioUtteranceTriggersTurnAndAudioClearResets(t *testing.T) {
	// Mock STT server.
	sttSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]string{"text": "click the X tab"})
	}))
	defer sttSrv.Close()

	// Mock OpenAI LLM server capturing the user message triggered by voice.
	var mu sync.Mutex
	var gotPrompt string
	llmSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/v1/models" {
			_, _ = w.Write([]byte(`{"data":[{"id":"test-vlm"}]}`))
			return
		}
		var req struct {
			Messages []struct {
				Role    string `json:"role"`
				Content any    `json:"content"`
			} `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		mu.Lock()
		for _, m := range req.Messages {
			if m.Role == "user" {
				if s, ok := m.Content.(string); ok {
					gotPrompt = s
				}
			}
		}
		mu.Unlock()
		resp := `{"choices":[{"message":{"content":"{\"label\":\"Clicking X tab\",\"actions\":[{\"type\":\"move\",\"x\":200,\"y\":40},{\"type\":\"click\"}],\"done\":true}"}}]}`
		_, _ = w.Write([]byte(resp))
	}))
	defer llmSrv.Close()

	ft := &fakeTransport{}
	rt := &resettableTransport{fakeTransport: ft}
	sess := NewSession("sess_voice_test", rt, Config{
		OpenAIBaseURL:    llmSrv.URL + "/v1",
		VisionMode:       VisionOff,
		STTBaseURL:       sttSrv.URL + "/v1",
		SessionOpenDelay: -1,
	})
	defer sess.Close()

	sess.HandleOpen(context.Background())

	// audio_clear must invoke ResetAudioInput on the transport.
	sess.HandleMessage(context.Background(), []byte(`{"type":"audio_clear"}`))
	if rt.resets.Load() != 1 {
		t.Fatalf("expected 1 ResetAudioInput call on audio_clear, got %d", rt.resets.Load())
	}

	// Feed a segmented voice utterance and verify it becomes a real agent turn.
	sess.HandleAudioUtterance(context.Background(), []byte("OggS-test"), 900*time.Millisecond)

	getRaw := func() [][]byte {
		ft.mu.Lock()
		defer ft.mu.Unlock()
		return append([][]byte(nil), ft.raw...)
	}

	deadline := time.Now().Add(4 * time.Second)
	sawHeardLabel := false
	sawCommands := false
	for time.Now().Before(deadline) {
		for _, raw := range getRaw() {
			s := string(raw)
			if strings.Contains(s, `"Heard: click the X tab"`) {
				sawHeardLabel = true
			}
			if strings.Contains(s, `"type":"computer.commands"`) && strings.Contains(s, `"type":"computer.move"`) {
				sawCommands = true
			}
		}
		if sawHeardLabel && sawCommands {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if !sawHeardLabel {
		t.Fatalf("expected 'Heard: click the X tab' label, got: %q", getRaw())
	}
	if !sawCommands {
		t.Fatalf("expected computer.commands batch from voice turn, got: %q", getRaw())
	}

	mu.Lock()
	p := gotPrompt
	mu.Unlock()
	if p != "click the X tab" {
		t.Fatalf("LLM user prompt = %q, want %q", p, "click the X tab")
	}
}

func TestVoiceUtteranceCoalescingAndSessionCloseDrop(t *testing.T) {
	var sttCalls int
	sttSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sttCalls++
		w.Header().Set("Content-Type", "application/json")
		switch sttCalls {
		case 1:
			_, _ = w.Write([]byte(`{"text":"Open Notes and create a new note."}`))
		case 2:
			_, _ = w.Write([]byte(`{"text":"And type buy groceries."}`))
		default:
			_, _ = w.Write([]byte(`{"text":"Late trailing speech after close."}`))
		}
	}))
	defer sttSrv.Close()

	var mu sync.Mutex
	var prompts []string
	llmSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/v1/models" {
			_, _ = w.Write([]byte(`{"data":[{"id":"test-vlm"}]}`))
			return
		}
		var req struct {
			Messages []struct {
				Role    string `json:"role"`
				Content any    `json:"content"`
			} `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		for _, m := range req.Messages {
			if m.Role == "user" {
				if s, ok := m.Content.(string); ok {
					mu.Lock()
					prompts = append(prompts, s)
					mu.Unlock()
				}
			}
		}
		// Slow first call slightly so the second dictation fragment arrives before Step 0 dispatches!
		time.Sleep(120 * time.Millisecond)
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"{\"label\":\"Done\",\"actions\":[{\"type\":\"stop\"}],\"done\":true}"}}]}`))
	}))
	defer llmSrv.Close()

	ft := &fakeTransport{}
	sess := NewSession("sess_coalesce", ft, Config{
		OpenAIBaseURL:    llmSrv.URL + "/v1",
		VisionMode:       VisionOff,
		STTBaseURL:       sttSrv.URL + "/v1",
		SessionOpenDelay: -1,
	})
	defer sess.Close()
	sess.HandleOpen(context.Background())

	// Two rapid dictation clauses before Step 0 completes -> must coalesce!
	sess.HandleAudioUtterance(context.Background(), []byte("OggS-1"), 900*time.Millisecond)
	sess.HandleAudioUtterance(context.Background(), []byte("OggS-2"), 900*time.Millisecond)

	deadline := time.Now().Add(4 * time.Second)
	sawCombined := false
	for time.Now().Before(deadline) {
		mu.Lock()
		for _, p := range prompts {
			if strings.Contains(p, "Open Notes and create a new note.") && strings.Contains(p, "And type buy groceries.") {
				sawCombined = true
			}
		}
		mu.Unlock()
		if sawCombined {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
	if !sawCombined {
		mu.Lock()
		t.Fatalf("expected coalesced prompt, got prompts=%q", prompts)
		mu.Unlock()
	}

	// After session.close arrives, late trailing utterances must be dropped cleanly.
	sess.HandleMessage(context.Background(), []byte(`{"type":"session.close","event_id":"close_1"}`))
	before := len(ft.rawSnapshot())
	sess.HandleAudioUtterance(context.Background(), []byte("OggS-3"), 900*time.Millisecond)
	time.Sleep(50 * time.Millisecond)
	if len(ft.rawSnapshot()) != before {
		t.Fatalf("utterance after session.close should be ignored")
	}
}
