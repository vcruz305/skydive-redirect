package bridge

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"image"
	"image/jpeg"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/vcruz305/skydive-redirect/internal/protocol"
)

// wireMsg is a decoded outbound bridge message, used for assertions.
type wireMsg struct {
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
		Op                     string         `json:"op"`
		ID                     string         `json:"command_id"`
		Command                map[string]any `json:"command"`
		InputVideoCaptureNTPMs int64          `json:"input_video_capture_ntp_ms"`
	} `json:"updates"`
}

type fakeTransport struct {
	mu       sync.Mutex
	msgs     []wireMsg
	raw      [][]byte
	frames   [][]byte
	frameErr error
}

func (f *fakeTransport) SendText(msg []byte) error {
	var m wireMsg
	if err := json.Unmarshal(msg, &m); err != nil {
		return errors.New("fake transport: invalid JSON sent: " + err.Error())
	}
	cp := append([]byte(nil), msg...)
	f.mu.Lock()
	f.msgs = append(f.msgs, m)
	f.raw = append(f.raw, cp)
	f.mu.Unlock()
	return nil
}

func (f *fakeTransport) LatestFrameJPEG(ctx context.Context) ([]byte, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.frameErr != nil {
		return nil, f.frameErr
	}
	if len(f.frames) == 0 {
		return nil, errors.New("no frame yet")
	}
	return append([]byte(nil), f.frames[len(f.frames)-1]...), nil
}

func (f *fakeTransport) setFrames(frames ...[]byte) {
	f.mu.Lock()
	f.frames = frames
	f.mu.Unlock()
}

func (f *fakeTransport) snapshot() []wireMsg {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]wireMsg(nil), f.msgs...)
}

func (f *fakeTransport) rawSnapshot() [][]byte {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([][]byte, len(f.raw))
	for i, b := range f.raw {
		out[i] = append([]byte(nil), b...)
	}
	return out
}

func dump(msgs []wireMsg) string {
	b, _ := json.Marshal(msgs)
	return string(b)
}

func waitFor(t *testing.T, f *fakeTransport, timeout time.Duration, desc string, pred func([]wireMsg) bool) []wireMsg {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for {
		msgs := f.snapshot()
		if pred(msgs) {
			return msgs
		}
		if time.Now().After(deadline) {
			t.Fatalf("timeout waiting for %s; got %d messages: %s", desc, len(msgs), dump(msgs))
		}
		time.Sleep(2 * time.Millisecond)
	}
}

func countType(msgs []wireMsg, typ string) int {
	n := 0
	for _, m := range msgs {
		if m.Type == typ {
			n++
		}
	}
	return n
}

func commandTypes(m wireMsg) []string {
	out := make([]string, 0, len(m.Updates))
	for _, u := range m.Updates {
		s, _ := u.Command["type"].(string)
		out = append(out, s)
	}
	return out
}

func hasStopCommand(msgs []wireMsg) bool {
	for _, m := range msgs {
		if m.Type != "computer.commands" {
			continue
		}
		for _, ct := range commandTypes(m) {
			if ct == "computer.stop" {
				return true
			}
		}
	}
	return false
}

func hasCommand(msgs []wireMsg, typ string) bool {
	for _, m := range msgs {
		for _, ct := range commandTypes(m) {
			if ct == typ {
				return true
			}
		}
	}
	return false
}

func indexOfLabel(msgs []wireMsg, title string) int {
	for i, m := range msgs {
		if m.Type == "computer.label.updated" && m.Title == title {
			return i
		}
	}
	return -1
}

func TestHandleOpenEmitsSessionCreated(t *testing.T) {
	ft := &fakeTransport{}
	s := NewSession("sess-open", ft, Config{SessionOpenDelay: -1})
	defer s.Close()

	s.HandleOpen(context.Background())
	s.HandleOpen(context.Background()) // duplicate must not double-send

	msgs := ft.snapshot()
	if len(msgs) != 1 {
		t.Fatalf("expected exactly 1 message after duplicate open, got %d: %s", len(msgs), dump(msgs))
	}
	if msgs[0].Type != "session.created" {
		t.Fatalf("type = %q, want session.created", msgs[0].Type)
	}
	if msgs[0].Session.ID != "sess-open" {
		t.Fatalf("session.id = %q, want sess-open", msgs[0].Session.ID)
	}
	if !json.Valid(ft.rawSnapshot()[0]) {
		t.Fatal("session.created is not valid JSON")
	}
}

func TestHandleOpenEchoesBootstrap(t *testing.T) {
	rev := 7
	hist := json.RawMessage(`{"id":"hist_1","number":1,"resume":true,"retention_days":30,"remaining_items":4,"last_item_sequence":99}`)
	ft := &fakeTransport{}
	s := NewSession("sess-boot", ft, Config{
		SessionOpenDelay: -1,
		Bootstrap: protocol.SessionBootstrap{
			StateRevision: &rev,
			History:       hist,
		},
	})
	defer s.Close()

	s.HandleOpen(context.Background())

	msgs := ft.snapshot()
	if len(msgs) != 1 || msgs[0].Type != "session.created" {
		t.Fatalf("expected exactly 1 session.created, got %s", dump(msgs))
	}
	got := msgs[0]
	if got.Session.ID != "sess-boot" {
		t.Fatalf("session.id = %q", got.Session.ID)
	}
	if got.Session.StateRevision == nil || *got.Session.StateRevision != 7 {
		t.Fatalf("session.state_revision = %v, want 7 (%s)", got.Session.StateRevision, ft.rawSnapshot()[0])
	}
	if len(got.Session.History) == 0 {
		t.Fatalf("session.history missing: %s", ft.rawSnapshot()[0])
	}
	// Every requested history field must survive the round trip verbatim.
	var echoed, want map[string]any
	if err := json.Unmarshal(got.Session.History, &echoed); err != nil {
		t.Fatalf("decode echoed history: %v", err)
	}
	if err := json.Unmarshal(hist, &want); err != nil {
		t.Fatalf("decode want history: %v", err)
	}
	if len(echoed) != len(want) {
		t.Fatalf("history field count = %d, want %d (%s)", len(echoed), len(want), got.Session.History)
	}
	for k, v := range want {
		if echoed[k] != v {
			t.Fatalf("history[%q] = %v, want %v", k, echoed[k], v)
		}
	}
	// The echo must sit inside the nested "session" object.
	var envelope struct {
		Type    string `json:"type"`
		Session struct {
			ID            string          `json:"id"`
			StateRevision *int            `json:"state_revision"`
			History       json.RawMessage `json:"history"`
		} `json:"session"`
	}
	if err := json.Unmarshal(ft.rawSnapshot()[0], &envelope); err != nil {
		t.Fatalf("decode envelope: %v", err)
	}
	if envelope.Session.StateRevision == nil || *envelope.Session.StateRevision != 7 {
		t.Fatalf("nested state_revision = %v", envelope.Session.StateRevision)
	}
}

func TestHandleOpenWithoutBootstrapOmitsOptionalFields(t *testing.T) {
	ft := &fakeTransport{}
	s := NewSession("sess-plain", ft, Config{SessionOpenDelay: -1})
	defer s.Close()

	s.HandleOpen(context.Background())

	raw := ft.rawSnapshot()
	if len(raw) != 1 {
		t.Fatalf("expected 1 message, got %d", len(raw))
	}
	want := `{"type":"session.created","session":{"id":"sess-plain"}}`
	if string(raw[0]) != want {
		t.Fatalf("got %s want %s", raw[0], want)
	}
}

func TestHandleOpenDefaultsWindowIndexWhenHistoryPresent(t *testing.T) {
	// Skydive's POST /realtime/sd offer carries history WITHOUT window_index.
	// session.created must still include window_index: 0, otherwise the app
	// throws "Skydive did not restore the requested history session."
	hist := json.RawMessage(`{"id":"hist_1","number":1,"resume":true}`)
	ft := &fakeTransport{}
	s := NewSession("sess-wi", ft, Config{
		SessionOpenDelay: -1,
		Bootstrap:        protocol.SessionBootstrap{History: hist},
	})
	defer s.Close()

	s.HandleOpen(context.Background())

	msgs := ft.snapshot()
	if len(msgs) != 1 || msgs[0].Type != "session.created" {
		t.Fatalf("expected 1 session.created, got %s", dump(msgs))
	}
	if msgs[0].Session.WindowIndex == nil {
		t.Fatalf("session.created omitted window_index: %s", ft.rawSnapshot()[0])
	}
	if got := *msgs[0].Session.WindowIndex; got != 0 {
		t.Fatalf("session.window_index = %d, want 0 (%s)", got, ft.rawSnapshot()[0])
	}
	if !strings.Contains(string(ft.rawSnapshot()[0]), `"window_index":0`) {
		t.Fatalf("window_index missing from wire bytes: %s", ft.rawSnapshot()[0])
	}
}

func TestHandleOpenRunsInitialPrompt(t *testing.T) {
	ft := &fakeTransport{}
	const subID = "0C608333-1111-2222-3333-444455556666"
	s := NewSession("sess-init", ft, Config{
		SessionOpenDelay: -1,
		MockActions:      true,
		MaxSteps:         2,
		Bootstrap: protocol.SessionBootstrap{
			InitialPrompt:       "hello test",
			InitialSubmissionID: subID,
			History:             json.RawMessage(`{"id":"hist_1","number":1,"resume":true}`),
			Context:             "Display IDs in thumbnail order (left,top,right,bottom in desktop points):\n1=(0,0,1728,1117) SIZE=10.9",
		},
	})
	defer s.Close()

	ctx := context.Background()
	s.HandleOpen(ctx)

	// The turn must acknowledge the offer submission with input.accepted
	// (client_event_id == submission_id == InitialSubmissionID) before
	// emitting commands; otherwise Skydive keeps pendingInputs[.user] set,
	// withholds video frames, and skips commands with "stale_context".
	msgs := waitFor(t, ft, 2*time.Second, "initial prompt input.accepted + label + move batch", func(ms []wireMsg) bool {
		return countType(ms, "session.created") == 1 &&
			countType(ms, "input.accepted") == 1 &&
			countType(ms, "computer.label.updated") >= 1 &&
			hasCommand(ms, "computer.move")
	})

	if msgs[0].Type != "session.created" {
		t.Fatalf("first message = %q, want session.created (%s)", msgs[0].Type, dump(msgs))
	}
	if msgs[1].Type != "input.accepted" {
		t.Fatalf("second message = %q, want input.accepted (%s)", msgs[1].Type, dump(msgs))
	}
	if msgs[1].Delivery != protocol.DeliveryInferenceTransport {
		t.Fatalf("input.accepted delivery = %q, want %q", msgs[1].Delivery, protocol.DeliveryInferenceTransport)
	}
	if msgs[1].ClientEventID != subID || msgs[1].SubmissionID != subID {
		t.Fatalf("input.accepted ids = (%q, %q), want (%q, %q)", msgs[1].ClientEventID, msgs[1].SubmissionID, subID, subID)
	}

	// Finishing the turn works normally through computer.command.results.
	s.HandleMessage(ctx, []byte(`{"type":"computer.command.results","batch_seq":1,"results":[{"command_id":"cmd_1_1","status":"executed"},{"command_id":"cmd_1_2","status":"executed"}]}`))
	msgs = waitFor(t, ft, 2*time.Second, "stop + final label", func(ms []wireMsg) bool {
		return hasStopCommand(ms) && indexOfLabel(ms, "Local emulator mock OK") >= 0
	})
	if n := countType(msgs, "input.accepted"); n != 1 {
		t.Fatalf("expected exactly 1 input.accepted across turn; got %d (%s)", n, dump(msgs))
	}
}

func TestHandleOpenInitialPromptWithoutSubmissionIDSkipsInputAccepted(t *testing.T) {
	ft := &fakeTransport{}
	s := NewSession("sess-init-nosub", ft, Config{
		SessionOpenDelay: -1,
		MockActions:      true,
		Bootstrap: protocol.SessionBootstrap{
			InitialPrompt: "hello without submission id",
		},
	})
	defer s.Close()

	s.HandleOpen(context.Background())

	msgs := waitFor(t, ft, 2*time.Second, "label + move without input.accepted", func(ms []wireMsg) bool {
		return countType(ms, "session.created") == 1 &&
			hasCommand(ms, "computer.move")
	})
	if n := countType(msgs, "input.accepted"); n != 0 {
		t.Fatalf("expected 0 input.accepted when InitialSubmissionID is empty; got %d (%s)", n, dump(msgs))
	}
}

func TestInitialPromptNotRunWhenSessionClosed(t *testing.T) {
	ft := &fakeTransport{}
	s := NewSession("sess-init-closed", ft, Config{
		SessionOpenDelay: -1,
		MockActions:      true,
		Bootstrap:        protocol.SessionBootstrap{InitialPrompt: "should never run"},
	})
	s.Close()

	s.HandleOpen(context.Background())

	if msgs := ft.snapshot(); len(msgs) != 0 {
		t.Fatalf("closed session still emitted: %s", dump(msgs))
	}
}

func TestSystemPromptIncludesDesktopContext(t *testing.T) {
	layout := "1=(0,0,1728,1117) SIZE=10.9\n2=(1728,0,3440,1117)"

	var mu sync.Mutex
	var reqs []chatReq
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		writeModels(w, "m1")
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var req chatReq
		_ = json.NewDecoder(r.Body).Decode(&req)
		mu.Lock()
		reqs = append(reqs, req)
		mu.Unlock()
		writeChatJSON(w, `{"label":"done","actions":[{"type":"stop"}],"done":true}`)
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	ft := &fakeTransport{}
	s := NewSession("sess-ctx", ft, Config{
		SessionOpenDelay: -1,
		OpenAIBaseURL:    srv.URL + "/v1",
		VisionMode:       VisionOff,
		Bootstrap:        protocol.SessionBootstrap{Context: layout},
	})
	defer s.Close()

	ctx := context.Background()
	s.HandleOpen(ctx)
	s.HandleMessage(ctx, []byte(`{"type":"input.text.append","event_id":"evt_ctx","text":"hi"}`))

	waitFor(t, ft, 5*time.Second, "stop", func(ms []wireMsg) bool { return hasStopCommand(ms) })

	mu.Lock()
	defer mu.Unlock()
	if len(reqs) == 0 {
		t.Fatal("model received no request")
	}
	body := reqs[0].body()
	if !strings.Contains(body, "Desktop context from Skydive:") {
		t.Fatalf("system prompt missing desktop context header: %s", body)
	}
	if !strings.Contains(body, "2=(1728,0,3440,1117)") {
		t.Fatalf("system prompt missing display bounds: %s", body)
	}
}

func TestHandleOpenSettleDelayPostponesSessionCreated(t *testing.T) {
	ft := &fakeTransport{}
	s := NewSession("sess-delay", ft, Config{SessionOpenDelay: 60 * time.Millisecond})
	defer s.Close()

	done := make(chan struct{})
	go func() {
		s.HandleOpen(context.Background())
		close(done)
	}()

	time.Sleep(15 * time.Millisecond)
	if n := len(ft.snapshot()); n != 0 {
		t.Fatalf("session.created sent before the settle delay elapsed (%d messages)", n)
	}
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("HandleOpen did not return after the settle delay")
	}
	waitFor(t, ft, time.Second, "session.created after delay", func(ms []wireMsg) bool {
		return countType(ms, "session.created") == 1
	})
}

func TestHandleOpenDelayCancelledByClose(t *testing.T) {
	ft := &fakeTransport{}
	s := NewSession("sess-delay-close", ft, Config{SessionOpenDelay: time.Hour})

	done := make(chan struct{})
	go func() {
		s.HandleOpen(context.Background())
		close(done)
	}()
	time.Sleep(20 * time.Millisecond)
	s.Close()

	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("HandleOpen ignored session close during the settle delay")
	}
	if n := countType(ft.snapshot(), "session.created"); n != 0 {
		t.Fatalf("session.created emitted after close (%d)", n)
	}
}

func TestErrorEventUsesNestedErrorObject(t *testing.T) {
	ft := &fakeTransport{}
	s := NewSession("sess-errshape", ft, Config{SessionOpenDelay: -1})
	defer s.Close()

	s.HandleMessage(context.Background(), []byte(`{not json`))

	msgs := waitFor(t, ft, 2*time.Second, "error event", func(ms []wireMsg) bool {
		return countType(ms, "error") == 1
	})
	var errMsg *wireMsg
	for i := range msgs {
		if msgs[i].Type == "error" {
			errMsg = &msgs[i]
			break
		}
	}
	if errMsg == nil {
		t.Fatalf("no error event: %s", dump(msgs))
	}
	if errMsg.Error.Code != "bad_event" || errMsg.Error.Message == "" {
		t.Fatalf("nested error = %+v", errMsg.Error)
	}
	// The top-level code/message shape is what Skydive rejects; ensure the
	// code only appears nested.
	var raw map[string]json.RawMessage
	for _, b := range ft.rawSnapshot() {
		var probe map[string]json.RawMessage
		if json.Unmarshal(b, &probe) == nil && string(probe["type"]) == `"error"` {
			raw = probe
			break
		}
	}
	if raw == nil {
		t.Fatal("error event not found in raw capture")
	}
	if _, ok := raw["code"]; ok {
		t.Fatalf("error event must not carry a top-level code: %v", raw)
	}
	if _, ok := raw["error"]; !ok {
		t.Fatalf("error event missing nested error object: %v", raw)
	}
}

func TestMockActionsRoundTrip(t *testing.T) {
	var trace bytes.Buffer
	ft := &fakeTransport{}
	s := NewSession("sess-mock", ft, Config{
		SessionOpenDelay: -1,
		MockActions:      true,
		VisionMode:       VisionAuto,
		MaxSteps:         2,
		TraceWriter:      &trace,
	})
	defer s.Close()

	ctx := context.Background()
	s.HandleOpen(ctx)
	s.HandleMessage(ctx, []byte(`{"type":"input.text.append","event_id":"evt_1","submission_id":"sub_1","text":"open the settings window"}`))

	msgs := waitFor(t, ft, 2*time.Second, "accepted + label + move batch", func(ms []wireMsg) bool {
		return countType(ms, "input.accepted") == 1 &&
			countType(ms, "computer.label.updated") >= 1 &&
			hasCommand(ms, "computer.move")
	})

	var accepted *wireMsg
	for i := range msgs {
		if msgs[i].Type == "input.accepted" {
			accepted = &msgs[i]
			break
		}
	}
	if accepted == nil {
		t.Fatalf("no input.accepted: %s", dump(msgs))
	}
	if accepted.Delivery != "inference_transport" {
		t.Fatalf("delivery = %q, want inference_transport", accepted.Delivery)
	}
	if accepted.ClientEventID != "evt_1" {
		t.Fatalf("client_event_id = %q, want evt_1", accepted.ClientEventID)
	}
	if accepted.SubmissionID != "sub_1" {
		t.Fatalf("submission_id = %q, want sub_1", accepted.SubmissionID)
	}

	// The mock turn must emit a Skydive-valid batch: a nested-absolute move
	// followed by a sleep, with ids of the documented cmd_1_<n> shape.
	var moveBatch *wireMsg
	for i := range msgs {
		if msgs[i].Type == "computer.commands" && hasCommand([]wireMsg{msgs[i]}, "computer.move") {
			moveBatch = &msgs[i]
			break
		}
	}
	if moveBatch == nil {
		t.Fatalf("no move batch: %s", dump(msgs))
	}
	if moveBatch.BatchSeq != 1 {
		t.Fatalf("first batch_seq = %d, want 1", moveBatch.BatchSeq)
	}
	if len(moveBatch.Updates) != 2 {
		t.Fatalf("move batch updates = %d, want 2: %s", len(moveBatch.Updates), dump(msgs))
	}
	if moveBatch.Updates[0].Op != "ready" || moveBatch.Updates[0].ID != "cmd_1_1" {
		t.Fatalf("unexpected move update: %+v", moveBatch.Updates[0])
	}
	if moveBatch.Updates[1].ID != "cmd_1_2" {
		t.Fatalf("second update id = %q, want cmd_1_2", moveBatch.Updates[1].ID)
	}
	if types := commandTypes(*moveBatch); types[0] != "computer.move" || types[1] != "computer.sleep" {
		t.Fatalf("move batch types = %v, want [computer.move computer.sleep]", types)
	}
	for _, axis := range []string{"x", "y"} {
		spec, ok := moveBatch.Updates[0].Command[axis].(map[string]any)
		if !ok {
			t.Fatalf("move %s = %v, want nested {absolute:...}", axis, moveBatch.Updates[0].Command[axis])
		}
		if n, _ := spec["absolute"].(float64); n != 300 {
			t.Fatalf("move %s.absolute = %v, want 300", axis, spec["absolute"])
		}
	}
	if ms, _ := moveBatch.Updates[1].Command["ms"].(float64); ms <= 0 {
		t.Fatalf("sleep command ms = %v, want > 0", moveBatch.Updates[1].Command["ms"])
	}
	if i := indexOfLabel(msgs, "Local emulator connected"); i < 0 || i > 3 {
		t.Fatalf("expected early label update before commands; got %s", dump(msgs))
	}

	// Feed the client's command results; the mock turn should finish with stop + label.
	s.HandleMessage(ctx, []byte(`{"type":"computer.command.results","batch_seq":1,"results":[{"id":"cmd_1_1","ok":true}],"outcome":"ok"}`))

	msgs = waitFor(t, ft, 2*time.Second, "stop + final label", func(ms []wireMsg) bool {
		return hasStopCommand(ms) && indexOfLabel(ms, "Local emulator mock OK") >= 0
	})

	stopIdx := -1
	for i, m := range msgs {
		if m.Type == "computer.commands" && hasCommand([]wireMsg{m}, "computer.stop") {
			stopIdx = i
			break
		}
	}
	doneIdx := indexOfLabel(msgs, "Local emulator mock OK")
	if stopIdx < 0 || doneIdx < 0 || stopIdx > doneIdx {
		t.Fatalf("expected stop commands before final label; got %s", dump(msgs))
	}

	// Trace must be valid JSONL with both directions represented.
	dirs := map[string]int{}
	for _, line := range strings.Split(strings.TrimSpace(trace.String()), "\n") {
		if line == "" {
			continue
		}
		var entry struct {
			TS    string          `json:"ts"`
			Dir   string          `json:"dir"`
			Event json.RawMessage `json:"event"`
		}
		if err := json.Unmarshal([]byte(line), &entry); err != nil {
			t.Fatalf("invalid trace JSONL line %q: %v", line, err)
		}
		if entry.TS == "" || entry.Dir == "" || len(entry.Event) == 0 || !json.Valid(entry.Event) {
			t.Fatalf("incomplete trace line %q", line)
		}
		dirs[entry.Dir]++
	}
	if dirs["in"] == 0 || dirs["out"] == 0 {
		t.Fatalf("trace dirs = %v, want both in and out", dirs)
	}
}

func TestInputAcceptedFallsBackToEventID(t *testing.T) {
	ft := &fakeTransport{}
	s := NewSession("sess-id", ft, Config{SessionOpenDelay: -1, MockActions: true})
	defer s.Close()

	s.HandleOpen(context.Background())
	s.HandleMessage(context.Background(), []byte(`{"type":"input.text.append","id":"legacy-id","text":"hi"}`))

	msgs := waitFor(t, ft, 2*time.Second, "input.accepted with id fallback", func(ms []wireMsg) bool {
		return countType(ms, "input.accepted") == 1
	})
	for _, m := range msgs {
		if m.Type == "input.accepted" {
			if m.ClientEventID != "legacy-id" {
				t.Fatalf("client_event_id = %q, want legacy-id", m.ClientEventID)
			}
			if m.Delivery != "inference_transport" {
				t.Fatalf("delivery = %q", m.Delivery)
			}
			return
		}
	}
}

type chatReq struct {
	Model    string `json:"model"`
	Messages []struct {
		Role    string          `json:"role"`
		Content json.RawMessage `json:"content"`
	} `json:"messages"`
}

func (r chatReq) body() string {
	b, _ := json.Marshal(r)
	return string(b)
}

func (r chatReq) hasImage() bool {
	return strings.Contains(r.body(), "image_url")
}

func hasContent(r chatReq, sub string) bool {
	return strings.Contains(r.body(), sub)
}

func writeChatJSON(w http.ResponseWriter, content string) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"choices": []any{
			map[string]any{"message": map[string]any{"content": content}},
		},
	})
}

func writeModels(w http.ResponseWriter, ids ...string) {
	data := make([]any, 0, len(ids))
	for _, id := range ids {
		data = append(data, map[string]any{"id": id})
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{"data": data})
}

func TestOpenAIMultiStepWithVision(t *testing.T) {
	var mu sync.Mutex
	var reqs []chatReq
	modelHits := 0
	step := 0

	mux := http.NewServeMux()
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		modelHits++
		mu.Unlock()
		if got := r.Header.Get("Authorization"); got != "Bearer test-key" {
			t.Errorf("models auth = %q", got)
		}
		writeModels(w, "test-vlm", "other")
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		if got := r.Header.Get("Authorization"); got != "Bearer test-key" {
			t.Errorf("chat auth = %q", got)
		}
		var req chatReq
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Errorf("decode chat request: %v", err)
			http.Error(w, "bad request", http.StatusBadRequest)
			return
		}
		mu.Lock()
		reqs = append(reqs, req)
		step++
		n := step
		mu.Unlock()

		if n == 1 {
			writeChatJSON(w, `{"label":"clicking Settings","actions":[{"type":"click","x":864,"y":279,"button":"left"}],"done":false}`)
			return
		}
		writeChatJSON(w, "```json\n{\"label\":\"finished\",\"actions\":[{\"type\":\"stop\"}],\"done\":true}\n```")
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	ft := &fakeTransport{}
	ft.setFrames([]byte("fake-jpeg-bytes"))
	s := NewSession("sess-ai", ft, Config{
		SessionOpenDelay: -1,
		OpenAIBaseURL:    srv.URL + "/v1",
		OpenAIAPIKey:     "test-key",
		VisionMode:       VisionAuto,
		MaxSteps:         4,
	})
	defer s.Close()

	ctx := context.Background()
	s.HandleOpen(ctx)
	s.HandleMessage(ctx, []byte(`{"type":"input.text.append","event_id":"evt_ai","submission_id":"sub_ai","text":"click the settings icon"}`))

	msgs := waitFor(t, ft, 5*time.Second, "first click batch", func(ms []wireMsg) bool {
		return hasCommand(ms, "computer.click")
	})

	var first *wireMsg
	for i := range msgs {
		if msgs[i].Type == "computer.commands" && hasCommand([]wireMsg{msgs[i]}, "computer.click") {
			first = &msgs[i]
			break
		}
	}
	if first == nil || first.BatchSeq != 1 {
		t.Fatalf("unexpected first batch: %s", dump(msgs))
	}
	// A click that carries coordinates must arrive as move-then-click, because
	// Skydive's computer.click acts at the current cursor position.
	if len(first.Updates) != 2 {
		t.Fatalf("first batch updates = %d, want 2: %s", len(first.Updates), dump(msgs))
	}
	if types := commandTypes(*first); types[0] != "computer.move" || types[1] != "computer.click" {
		t.Fatalf("first batch types = %v, want [computer.move computer.click]", types)
	}
	if first.Updates[0].ID != "cmd_1_1" || first.Updates[0].Op != "ready" {
		t.Fatalf("unexpected first update: %+v", first.Updates[0])
	}
	if first.Updates[1].ID != "cmd_1_2" {
		t.Fatalf("second update id = %q, want cmd_1_2", first.Updates[1].ID)
	}
	for axis, want := range map[string]float64{"x": 864, "y": 279} {
		spec, ok := first.Updates[0].Command[axis].(map[string]any)
		if !ok {
			t.Fatalf("move %s = %v, want nested {absolute:...}", axis, first.Updates[0].Command[axis])
		}
		if n, _ := spec["absolute"].(float64); n != want {
			t.Fatalf("move %s.absolute = %v, want %v", axis, spec["absolute"], want)
		}
	}
	if button, _ := first.Updates[1].Command["button"].(string); button != "left" {
		t.Fatalf("click button = %q, want left", button)
	}
	if indexOfLabel(msgs, "clicking Settings") < 0 {
		t.Fatalf("missing model label: %s", dump(msgs))
	}

	mu.Lock()
	if len(reqs) != 1 {
		mu.Unlock()
		t.Fatalf("expected 1 model request after first batch, got %d", len(reqs))
	}
	firstReq := reqs[0]
	mu.Unlock()
	if firstReq.Model != "test-vlm" {
		t.Fatalf("model = %q, want test-vlm from /models discovery", firstReq.Model)
	}
	if !firstReq.hasImage() {
		t.Fatalf("first request did not include the JPEG frame: %s", firstReq.body())
	}
	if !strings.Contains(firstReq.body(), "data:image/jpeg;base64,") {
		t.Fatalf("first request missing data URL: %s", firstReq.body())
	}

	// Deliver command results; the turn should continue to step 2 and stop.
	s.HandleMessage(ctx, []byte(`{"type":"computer.command.results","batch_seq":1,"results":[{"id":"cmd_1_1","ok":true}]}`))

	msgs = waitFor(t, ft, 5*time.Second, "final stop", func(ms []wireMsg) bool {
		return hasStopCommand(ms) && indexOfLabel(ms, "finished") >= 0
	})
	if !hasStopCommand(msgs) {
		t.Fatalf("no stop command: %s", dump(msgs))
	}

	mu.Lock()
	defer mu.Unlock()
	if len(reqs) < 2 {
		t.Fatalf("expected a second model request, got %d", len(reqs))
	}
	if !hasContent(reqs[1], "computer.command.results") {
		t.Fatalf("second request missing command results: %s", reqs[1].body())
	}
	if modelHits != 1 {
		t.Fatalf("GET /models called %d times, want exactly 1", modelHits)
	}
}

func TestOpenAIVisionAutoFallbackToTextOnly(t *testing.T) {
	var mu sync.Mutex
	var reqs []chatReq
	chatCalls := 0

	mux := http.NewServeMux()
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		writeModels(w, "text-only-model")
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var req chatReq
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, "bad request", http.StatusBadRequest)
			return
		}
		mu.Lock()
		reqs = append(reqs, req)
		chatCalls++
		mu.Unlock()

		if req.hasImage() {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":{"message":"image content is not supported","type":"invalid_request_error"}}`))
			return
		}
		writeChatJSON(w, "The settings window is open; the task is complete.")
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	ft := &fakeTransport{}
	ft.setFrames([]byte("frame"))
	s := NewSession("sess-fallback", ft, Config{
		SessionOpenDelay: -1,
		OpenAIBaseURL:    srv.URL + "/v1",
		VisionMode:       VisionAuto,
		MaxSteps:         3,
	})
	defer s.Close()

	ctx := context.Background()
	s.HandleOpen(ctx)
	s.HandleMessage(ctx, []byte(`{"type":"input.text.append","event_id":"evt_fb","text":"is settings open?"}`))

	msgs := waitFor(t, ft, 5*time.Second, "plain-text fallback label + stop", func(ms []wireMsg) bool {
		return hasStopCommand(ms) && indexOfLabel(ms, "The settings window is open; the task is complete.") >= 0
	})
	if !hasStopCommand(msgs) {
		t.Fatalf("missing stop: %s", dump(msgs))
	}
	if indexOfLabel(msgs, "The settings window is open; the task is complete.") < 0 {
		t.Fatalf("plain text was not used as the label: %s", dump(msgs))
	}

	mu.Lock()
	if len(reqs) < 2 {
		mu.Unlock()
		t.Fatalf("expected vision attempt then text-only retry, got %d requests", len(reqs))
	}
	if !reqs[0].hasImage() {
		mu.Unlock()
		t.Fatalf("first request should have included an image")
	}
	for i, req := range reqs[1:] {
		if req.hasImage() {
			mu.Unlock()
			t.Fatalf("request %d still included an image after fallback: %s", i+1, req.body())
		}
	}
	mu.Unlock()

	// Vision stays disabled for the rest of the session.
	before := len(reqs)
	s.HandleMessage(ctx, []byte(`{"type":"input.text.append","event_id":"evt_fb2","text":"second question"}`))
	waitFor(t, ft, 5*time.Second, "second turn completion", func(ms []wireMsg) bool {
		n := 0
		for _, m := range ms {
			if m.Type == "computer.commands" && hasCommand([]wireMsg{m}, "computer.stop") {
				n++
			}
		}
		return n >= 2
	})
	mu.Lock()
	defer mu.Unlock()
	if len(reqs) <= before {
		t.Fatalf("second turn produced no model request")
	}
	for i := before; i < len(reqs); i++ {
		if reqs[i].hasImage() {
			t.Fatalf("vision was re-enabled after fallback (request %d): %s", i, reqs[i].body())
		}
	}
}

func TestOpenAITextOnlyAndFrameErrors(t *testing.T) {
	var mu sync.Mutex
	var reqs []chatReq

	mux := http.NewServeMux()
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		writeModels(w, "m1")
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var req chatReq
		_ = json.NewDecoder(r.Body).Decode(&req)
		mu.Lock()
		reqs = append(reqs, req)
		mu.Unlock()
		writeChatJSON(w, `{"label":"done","actions":[{"type":"stop"}],"done":true}`)
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	ft := &fakeTransport{frameErr: errors.New("no frame yet")}
	s := NewSession("sess-noframe", ft, Config{
		SessionOpenDelay: -1,
		OpenAIBaseURL:    srv.URL + "/v1",
		VisionMode:       VisionOn,
	})
	defer s.Close()

	ctx := context.Background()
	s.HandleOpen(ctx)
	s.HandleMessage(ctx, []byte(`{"type":"input.text.append","event_id":"evt_nf","text":"hello"}`))

	waitFor(t, ft, 5*time.Second, "stop", func(ms []wireMsg) bool {
		return hasStopCommand(ms)
	})

	mu.Lock()
	defer mu.Unlock()
	if len(reqs) != 1 {
		t.Fatalf("expected 1 request, got %d", len(reqs))
	}
	if reqs[0].hasImage() {
		t.Fatalf("frame error should yield a text-only request: %s", reqs[0].body())
	}
}

func TestOpenAIErrorSurfaces(t *testing.T) {
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		writeModels(w, "m1")
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, `{"error":"upstream exploded"}`, http.StatusInternalServerError)
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	ft := &fakeTransport{}
	s := NewSession("sess-err", ft, Config{SessionOpenDelay: -1, OpenAIBaseURL: srv.URL + "/v1", VisionMode: VisionOff})
	defer s.Close()

	ctx := context.Background()
	s.HandleOpen(ctx)
	s.HandleMessage(ctx, []byte(`{"type":"input.text.append","event_id":"evt_err","text":"hi"}`))

	msgs := waitFor(t, ft, 5*time.Second, "error event", func(ms []wireMsg) bool {
		return countType(ms, "error") == 1
	})
	for _, m := range msgs {
		if m.Type == "error" {
			if m.Error.Code != "openai_error" {
				t.Fatalf("error code = %q, want openai_error", m.Error.Code)
			}
			return
		}
	}
}

func TestCloseDuringActiveTurn(t *testing.T) {
	base := runtime.NumGoroutine()

	ft := &fakeTransport{}
	s := NewSession("sess-close", ft, Config{SessionOpenDelay: -1, MockActions: true, MaxSteps: 4})

	ctx := context.Background()
	s.HandleOpen(ctx)
	s.HandleMessage(ctx, []byte(`{"type":"input.text.append","event_id":"evt_close","text":"do something slow"}`))

	// Wait until the turn is parked waiting for command results.
	waitFor(t, ft, 2*time.Second, "move batch", func(ms []wireMsg) bool {
		return hasCommand(ms, "computer.move")
	})

	closed := make(chan struct{})
	go func() {
		s.Close()
		close(closed)
	}()

	select {
	case <-closed:
	case <-time.After(3 * time.Second):
		t.Fatal("Close blocked on an active turn")
	}

	if count := countType(ft.snapshot(), "computer.commands"); count != 1 {
		t.Fatalf("Close should not emit more command batches; got %d: %s", count, dump(ft.snapshot()))
	}

	// Post-close traffic is ignored without panicking.
	s.HandleMessage(ctx, []byte(`{"type":"input.text.append","event_id":"evt_after","text":"ignored"}`))
	s.HandleMessage(ctx, []byte(`{"type":"computer.command.results","batch_seq":1,"results":[]}`))
	s.Close() // idempotent

	deadline := time.Now().Add(2 * time.Second)
	for {
		if n := runtime.NumGoroutine(); n <= base+1 {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("goroutine leak: %d now vs %d before", runtime.NumGoroutine(), base)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func TestCloseDuringOpenAITurn(t *testing.T) {
	block := make(chan struct{})
	var once sync.Once
	defer once.Do(func() { close(block) })

	mux := http.NewServeMux()
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		writeModels(w, "m1")
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		<-block // hang until the test closes the session
		writeChatJSON(w, `{"label":"late","actions":[],"done":true}`)
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	ft := &fakeTransport{}
	s := NewSession("sess-close-ai", ft, Config{SessionOpenDelay: -1, OpenAIBaseURL: srv.URL + "/v1", VisionMode: VisionOff})

	s.HandleOpen(context.Background())
	s.HandleMessage(context.Background(), []byte(`{"type":"input.text.append","event_id":"evt_hang","text":"hang"}`))

	waitFor(t, ft, 2*time.Second, "accepted before close", func(ms []wireMsg) bool {
		return countType(ms, "input.accepted") == 1
	})
	time.Sleep(50 * time.Millisecond) // let the HTTP request start

	done := make(chan struct{})
	go func() {
		s.Close()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("Close blocked while a chat completion was in flight")
	}
	once.Do(func() { close(block) })
}

func TestIgnoreNonActionableEvents(t *testing.T) {
	ft := &fakeTransport{}
	s := NewSession("sess-ignore", ft, Config{SessionOpenDelay: -1, MockActions: true})
	defer s.Close()

	s.HandleOpen(context.Background())
	for _, raw := range []string{
		`{"type":"telemetry.report","name":"fps","value":30}`,
		`{"type":"audio_clear"}`,
		`{"type":"memory.write","key":"k","value":"v"}`,
		`{"type":"memory.read","key":"k"}`,
		`{"type":"tool.result.submit","tool":"x"}`,
	} {
		s.HandleMessage(context.Background(), []byte(raw))
	}

	// Only the session.created message should have been sent.
	msgs := ft.snapshot()
	if len(msgs) != 1 || msgs[0].Type != "session.created" {
		t.Fatalf("unexpected replies to ignorable events: %s", dump(msgs))
	}

	// Malformed JSON produces a protocol error, not a panic.
	s.HandleMessage(context.Background(), []byte(`{not json`))
	msgs = waitFor(t, ft, 2*time.Second, "bad_event error", func(ms []wireMsg) bool {
		return countType(ms, "error") == 1
	})
	if msgs[len(msgs)-1].Type != "error" {
		t.Fatalf("expected error reply: %s", dump(msgs))
	}
}

// jsonString renders a value with sorted keys so table-driven comparisons of
// map[string]any stay stable.
func jsonString(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	return string(b)
}

// TestNormalizeActionsMatchesSkydiveWireSchemas locks the exact command shapes
// Skydive.app decodes (0x100b9b304 / 0x100b96fa8): every type carries the
// "computer." prefix and every coordinate is a nested {absolute|relative}.
func TestNormalizeActionsMatchesSkydiveWireSchemas(t *testing.T) {
	move := func(x, y any) map[string]any {
		return map[string]any{"type": "computer.move", "x": x, "y": y}
	}
	abs := func(n int) map[string]any { return map[string]any{"absolute": n} }

	cases := []struct {
		name string
		in   map[string]any
		want []map[string]any
	}{
		{
			name: "move keeps nested absolute/relative",
			in:   map[string]any{"type": "computer.move", "x": abs(300), "y": map[string]any{"relative": -20}},
			want: []map[string]any{move(abs(300), map[string]any{"relative": -20})},
		},
		{
			name: "move rounds numeric axes and clamps negatives",
			in:   map[string]any{"type": "Move", "x": 12.6, "y": -5},
			want: []map[string]any{move(abs(13), abs(0))},
		},
		{
			name: "click with coordinates expands into move then click",
			in:   map[string]any{"type": "click", "x": 864, "y": 279},
			want: []map[string]any{
				move(abs(864), abs(279)),
				{"type": "computer.click", "button": "left"},
			},
		},
		{
			name: "click without coordinates only clicks at the cursor",
			in:   map[string]any{"type": "click", "button": "right"},
			want: []map[string]any{{"type": "computer.click", "button": "right"}},
		},
		{
			name: "drag with coordinates expands into move then drag",
			in:   map[string]any{"type": "drag", "x": 10, "y": 20, "button": "middle"},
			want: []map[string]any{
				move(abs(10), abs(20)),
				{"type": "computer.drag", "button": "middle"},
			},
		},
		{
			name: "scroll always carries both dx and dy",
			in:   map[string]any{"type": "scroll", "dy": -3},
			want: []map[string]any{{"type": "computer.scroll", "dx": 0, "dy": -3}},
		},
		{
			name: "type alias maps to computer.text",
			in:   map[string]any{"type": "type", "text": "hello"},
			want: []map[string]any{{"type": "computer.text", "text": "hello"}},
		},
		{
			name: "empty text is dropped",
			in:   map[string]any{"type": "text", "text": "   "},
			want: nil,
		},
		{
			name: "press with key",
			in:   map[string]any{"type": "press", "key": "return"},
			want: []map[string]any{{"type": "computer.press", "key": "return"}},
		},
		{
			name: "press with character",
			in:   map[string]any{"type": "press", "character": "a"},
			want: []map[string]any{{"type": "computer.press", "character": "a"}},
		},
		{
			name: "hold with key",
			in:   map[string]any{"type": "hold", "key": "shift"},
			want: []map[string]any{{"type": "computer.hold", "key": "shift"}},
		},
		{
			name: "hotkey chord from name expands to hold press release",
			in:   map[string]any{"type": "hotkey", "name": "cmd+c"},
			want: []map[string]any{
				{"type": "computer.hold", "key": "cmd"},
				{"type": "computer.press", "character": "c"},
				{"type": "computer.release"},
			},
		},
		{
			name: "hotkey chord with named key expands to hold press key release",
			in:   map[string]any{"type": "hotkey", "name": "cmd+space"},
			want: []map[string]any{
				{"type": "computer.hold", "key": "cmd"},
				{"type": "computer.press", "key": "space"},
				{"type": "computer.release"},
			},
		},
		{
			name: "hotkey from keys list expands to hold press release",
			in:   map[string]any{"type": "hotkey", "keys": []any{"cmd", "c"}},
			want: []map[string]any{
				{"type": "computer.hold", "key": "cmd"},
				{"type": "computer.press", "character": "c"},
				{"type": "computer.release"},
			},
		},
		{
			name: "hotkey chord from key field expands to hold press key release",
			in:   map[string]any{"type": "hotkey", "key": "cmd+space"},
			want: []map[string]any{
				{"type": "computer.hold", "key": "cmd"},
				{"type": "computer.press", "key": "space"},
				{"type": "computer.release"},
			},
		},
		{
			name: "symbolic hotkey stays computer.hotkey",
			in:   map[string]any{"type": "hotkey", "name": "space_left"},
			want: []map[string]any{{"type": "computer.hotkey", "name": "space_left"}},
		},
		{
			name: "sleep defaults to 200ms",
			in:   map[string]any{"type": "sleep"},
			want: []map[string]any{{"type": "computer.sleep", "ms": 200}},
		},
		{
			name: "wait with timestamp stays a wait",
			in:   map[string]any{"type": "wait", "timestamp": 1234.5},
			want: []map[string]any{{"type": "computer.wait", "timestamp": 1234.5}},
		},
		{
			name: "wait with ms becomes a sleep",
			in:   map[string]any{"type": "wait", "ms": 50},
			want: []map[string]any{{"type": "computer.sleep", "ms": 50}},
		},
		{
			name: "stop",
			in:   map[string]any{"type": "stop"},
			want: []map[string]any{{"type": "computer.stop"}},
		},
		{
			name: "hangup",
			in:   map[string]any{"type": "hangup"},
			want: []map[string]any{{"type": "computer.hangup"}},
		},
		{
			name: "release",
			in:   map[string]any{"type": "release"},
			want: []map[string]any{{"type": "computer.release"}},
		},
		{
			name: "already prefixed unknown command passes through",
			in:   map[string]any{"type": "computer.label", "title": "x"},
			want: []map[string]any{{"type": "computer.label", "title": "x"}},
		},
		{
			name: "unknown unprefixed action is dropped",
			in:   map[string]any{"type": "inspect"},
			want: nil,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := normalizeActions([]map[string]any{tc.in})
			if jsonString(t, got) != jsonString(t, tc.want) {
				t.Fatalf("got %s want %s", jsonString(t, got), jsonString(t, tc.want))
			}
		})
	}
}

// TestEveryCommandCarriesComputerPrefix guards the single invariant Skydive
// enforces before it decodes anything else.
func TestEveryCommandCarriesComputerPrefix(t *testing.T) {
	raw := []map[string]any{
		{"type": "move", "x": 1, "y": 2},
		{"type": "click", "x": 1, "y": 2},
		{"type": "scroll", "dx": 1, "dy": 2},
		{"type": "text", "text": "hi"},
		{"type": "press", "key": "return"},
		{"type": "hotkey", "name": "cmd+c"},
		{"type": "sleep", "ms": 10},
		{"type": "wait", "timestamp": 5},
		{"type": "stop"},
	}
	out := normalizeActions(raw)
	if len(out) == 0 {
		t.Fatal("normalizeActions dropped every command")
	}
	for _, cmd := range out {
		typ, _ := cmd["type"].(string)
		if !strings.HasPrefix(typ, "computer.") {
			t.Fatalf("command type %q is missing the computer. prefix", typ)
		}
	}
}

// freshTransport adds the optional video-freshness half of rtc.Peer to the
// plain fake transport.
type freshTransport struct {
	*fakeTransport
	mu      sync.Mutex
	ntpMs   int64
	frames  int
	waits   int
	timeout time.Duration
}

func (f *freshTransport) LatestVideoCaptureNTPMs() (int64, bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.ntpMs, f.ntpMs > 0
}

func (f *freshTransport) WaitForVideoFrame(ctx context.Context, timeout time.Duration) bool {
	f.mu.Lock()
	f.waits++
	f.timeout = timeout
	frames := f.frames
	f.mu.Unlock()
	return frames > 0
}

func (f *freshTransport) stats() (waits int, timeout time.Duration) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.waits, f.timeout
}

// TestEveryCommandUpdateCarriesVideoCaptureNTPMs is the regression guard for
// Skydive's isActionFresh: one update without the key gets the WHOLE batch
// (including computer.stop) skipped as "stale_context".
func TestEveryCommandUpdateCarriesVideoCaptureNTPMs(t *testing.T) {
	ft := &fakeTransport{}
	s := NewSession("sess-fresh-fallback", ft, Config{SessionOpenDelay: -1, MockActions: true})
	defer s.Close()

	ctx := context.Background()
	s.HandleOpen(ctx)
	s.HandleMessage(ctx, []byte(`{"type":"input.text.append","event_id":"evt_1","text":"go"}`))

	msgs := waitFor(t, ft, 2*time.Second, "move batch", func(ms []wireMsg) bool {
		return hasCommand(ms, "computer.move")
	})

	var batches int
	for _, m := range msgs {
		if m.Type != "computer.commands" {
			continue
		}
		batches++
		for _, u := range m.Updates {
			// No freshness-capable transport here: the wall clock must be used,
			// and it must be NTP-epoch milliseconds, not Unix ones.
			if u.InputVideoCaptureNTPMs <= 4_000_000_000_000 {
				t.Fatalf("update %s input_video_capture_ntp_ms = %d, want NTP-epoch ms > 4000000000000 (%s)",
					u.ID, u.InputVideoCaptureNTPMs, dump(msgs))
			}
		}
	}
	if batches == 0 {
		t.Fatalf("no computer.commands batch: %s", dump(msgs))
	}
}

// TestSendActionsPrefersTransportCaptureTime proves the stamp tracks the frame
// Skydive actually captured, and that the turn waits for that frame first.
func TestSendActionsPrefersTransportCaptureTime(t *testing.T) {
	const frameNTP int64 = 4_006_362_705_174
	ft := &freshTransport{fakeTransport: &fakeTransport{}, ntpMs: frameNTP, frames: 1}
	s := NewSession("sess-fresh-peer", ft, Config{
		SessionOpenDelay: 10 * time.Millisecond,
		MockActions:      true,
	})
	defer s.Close()

	ctx := context.Background()
	s.HandleOpen(ctx)
	s.HandleMessage(ctx, []byte(`{"type":"input.text.append","event_id":"evt_f","text":"go"}`))

	msgs := waitFor(t, ft.fakeTransport, 2*time.Second, "move batch", func(ms []wireMsg) bool {
		return hasCommand(ms, "computer.move")
	})

	var checked int
	for _, m := range msgs {
		if m.Type != "computer.commands" {
			continue
		}
		for _, u := range m.Updates {
			if u.InputVideoCaptureNTPMs != frameNTP {
				t.Fatalf("update %s input_video_capture_ntp_ms = %d, want the frame's %d",
					u.ID, u.InputVideoCaptureNTPMs, frameNTP)
			}
			checked++
		}
	}
	if checked != 2 {
		t.Fatalf("checked %d updates, want 2 (move + sleep): %s", checked, dump(msgs))
	}

	waits, timeout := ft.stats()
	if waits == 0 {
		t.Fatal("turn did not wait for the first video frame before sending commands")
	}
	if timeout <= 0 {
		t.Fatalf("WaitForVideoFrame timeout = %v, want > 0", timeout)
	}

	// Answer both commands so the turn can reach computer.stop, which must also
	// carry a fresh stamp.
	s.HandleMessage(ctx, []byte(`{"type":"computer.command.results","batch_seq":1,"results":[{"status":"ok","command_id":"cmd_1_1"}]}`))
	s.HandleMessage(ctx, []byte(`{"type":"computer.command.results","batch_seq":1,"results":[{"status":"ok","command_id":"cmd_1_2"}]}`))

	msgs = waitFor(t, ft.fakeTransport, 2*time.Second, "stop after both results", func(ms []wireMsg) bool {
		return hasStopCommand(ms)
	})
	for _, m := range msgs {
		if m.Type != "computer.commands" || !hasCommand([]wireMsg{m}, "computer.stop") {
			continue
		}
		for _, u := range m.Updates {
			if u.InputVideoCaptureNTPMs != frameNTP {
				t.Fatalf("stop update input_video_capture_ntp_ms = %d, want %d", u.InputVideoCaptureNTPMs, frameNTP)
			}
		}
	}
}

// TestWaitForBatchResultsCollectsSplitMessages covers Skydive's real behavior:
// one computer.command.results event per command, not one per batch.
func TestWaitForBatchResultsCollectsSplitMessages(t *testing.T) {
	ch := make(chan []byte, 4)
	ch <- []byte(`{"type":"computer.command.results","batch_seq":1,"results":[{"status":"ok","command_id":"cmd_1_1"}]}`)
	go func() {
		// Arrives well inside the quiet period, so a correct collector waits.
		time.Sleep(50 * time.Millisecond)
		ch <- []byte(`{"type":"computer.command.results","batch_seq":1,"results":[{"status":"skipped","command_id":"cmd_1_2","code":"stale_context"}]}`)
	}()

	data, ok := waitForBatchResults(context.Background(), ch, 1, []string{"cmd_1_1", "cmd_1_2"}, 3*time.Second)
	if !ok {
		t.Fatalf("batch reported incomplete: %s", data)
	}
	got := string(data)
	if !strings.Contains(got, "cmd_1_1") || !strings.Contains(got, "cmd_1_2") {
		t.Fatalf("collected results missing a command: %s", got)
	}
	if !json.Valid(data) {
		t.Fatalf("collected results are not valid JSON: %s", data)
	}

	// Stale batches from a previous turn must be ignored.
	stale := make(chan []byte, 2)
	stale <- []byte(`{"type":"computer.command.results","batch_seq":9,"results":[{"command_id":"cmd_9_1"}]}`)
	stale <- []byte(`{"type":"computer.command.results","batch_seq":2,"results":[{"command_id":"cmd_2_1"}]}`)
	data, ok = waitForBatchResults(context.Background(), stale, 2, []string{"cmd_2_1"}, time.Second)
	if !ok || !strings.Contains(string(data), "cmd_2_1") {
		t.Fatalf("stale batch handling failed: ok=%v data=%s", ok, data)
	}
	if strings.Contains(string(data), "cmd_9_1") {
		t.Fatalf("collected a stale batch: %s", data)
	}

	// A client that answers only the first command must not stall the turn
	// forever: the quiet period returns what it has.
	partial := make(chan []byte, 1)
	partial <- []byte(`{"type":"computer.command.results","batch_seq":3,"results":[{"command_id":"cmd_3_1"}]}`)
	start := time.Now()
	data, ok = waitForBatchResults(context.Background(), partial, 3, []string{"cmd_3_1", "cmd_3_2"}, 5*time.Second)
	if !ok {
		// Incomplete, but the payload must still be returned for the VLM.
		if !strings.Contains(string(data), "cmd_3_1") {
			t.Fatalf("partial batch lost its results: %s", data)
		}
	}
	if elapsed := time.Since(start); elapsed > 2*time.Second {
		t.Fatalf("partial batch blocked for %v, want ~%v", elapsed, resultsQuietPeriod)
	}
}

func TestParseModelReplyStripsThinkBlocks(t *testing.T) {
	raw := `<think>Let's consider {"actions":[{"type":"click","x":1,"y":2}]} first, actually better to move.</think>
{"label":"Moving to center","actions":[{"type":"move","x":864,"y":558}],"done":false}`
	reply := parseModelReply(raw)
	if reply.Label != "Moving to center" {
		t.Fatalf("label = %q, want %q", reply.Label, "Moving to center")
	}
	if len(reply.Actions) != 1 || reply.Actions[0]["type"] != "move" {
		t.Fatalf("actions = %#v, want single move action", reply.Actions)
	}
	if reply.Done {
		t.Fatalf("done = true, want false")
	}
}

func TestRunOpenAITurnIncludesBootstrapContext(t *testing.T) {
	var capturedSystem string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			_, _ = w.Write([]byte(`{"data":[{"id":"test-model"}]}`))
		case "/v1/chat/completions":
			var req struct {
				Messages []struct {
					Role    string `json:"role"`
					Content string `json:"content"`
				} `json:"messages"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			if len(req.Messages) > 0 {
				capturedSystem = req.Messages[0].Content
			}
			_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"{\"label\":\"OK\",\"actions\":[{\"type\":\"stop\"}],\"done\":true}"}}]}`))
		}
	}))
	defer srv.Close()

	ft := &fakeTransport{}
	s := NewSession("sess_ctx", ft, Config{
		OpenAIBaseURL:    srv.URL + "/v1",
		VisionMode:       VisionOff,
		SessionOpenDelay: -1,
		Bootstrap: protocol.SessionBootstrap{
			Context: "1=(0,0,1728,1117) SIZE=10.9",
		},
	})
	ctx := context.Background()
	s.HandleOpen(ctx)
	s.HandleMessage(ctx, []byte(`{"type":"input.text.append","event_id":"ev_1","submission_id":"sub_1","text":"hi"}`))

	waitFor(t, ft, 2*time.Second, "stop command", func(ms []wireMsg) bool {
		return hasStopCommand(ms)
	})
	s.Close()

	if !strings.Contains(capturedSystem, "1=(0,0,1728,1117) SIZE=10.9") {
		t.Fatalf("system prompt missing Bootstrap.Context: %q", capturedSystem)
	}
}

func TestPictureGeometryNote(t *testing.T) {
	var buf bytes.Buffer
	img := image.NewRGBA(image.Rect(0, 0, 1056, 608))
	if err := jpeg.Encode(&buf, img, nil); err != nil {
		t.Fatalf("jpeg.Encode: %v", err)
	}

	multiCtx := "Display IDs in thumbnail order (left,top,right,bottom in desktop points):\n" +
		"1=(0,0,1728,1117) SIZE=10.9\n" +
		"2=(-1640,-1440,920,0) SIZE=8.4\n" +
		"3=(924,-1440,3484,0) SIZE=8.4"
	note, w, h := pictureGeometryNote(buf.Bytes(), multiCtx)
	if w != 1056 || h != 608 {
		t.Fatalf("got %dx%d, want 1056x608", w, h)
	}
	if !strings.Contains(note, "1056x608") || !strings.Contains(note, "0..940") || !strings.Contains(note, "0..607") {
		t.Fatalf("unexpected multi-display note:\n%s", note)
	}

	singleNote, _, _ := pictureGeometryNote(buf.Bytes(), "1=(0,0,1728,1117) SIZE=10.9")
	if !strings.Contains(singleNote, "1056x608") || !strings.Contains(singleNote, "0..1055") {
		t.Fatalf("unexpected single-display note:\n%s", singleNote)
	}
}
