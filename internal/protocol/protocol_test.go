package protocol

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"strings"
	"testing"
	"time"
)

func TestMarshalSessionCreated(t *testing.T) {
	b, err := MarshalSessionCreated("sess_123")
	if err != nil {
		t.Fatalf("MarshalSessionCreated: %v", err)
	}
	want := `{"type":"session.created","session":{"id":"sess_123"}}`
	if string(b) != want {
		t.Fatalf("got %s want %s", b, want)
	}
}

func TestMarshalSessionCreatedWithBootstrap(t *testing.T) {
	// Empty bootstrap must stay byte-identical to the legacy message.
	b, err := MarshalSessionCreatedWithBootstrap("sess_123", SessionBootstrap{})
	if err != nil {
		t.Fatalf("MarshalSessionCreatedWithBootstrap: %v", err)
	}
	want := `{"type":"session.created","session":{"id":"sess_123"}}`
	if string(b) != want {
		t.Fatalf("got %s want %s", b, want)
	}

	rev := 7
	boot := SessionBootstrap{
		StateRevision: &rev,
		History:       json.RawMessage(`{"id":"hist_1","number":1,"resume":true}`),
	}
	b, err = MarshalSessionCreatedWithBootstrap("sess_9", boot)
	if err != nil {
		t.Fatalf("MarshalSessionCreatedWithBootstrap: %v", err)
	}
	var m struct {
		Type    string `json:"type"`
		Session struct {
			ID            string          `json:"id"`
			StateRevision *int            `json:"state_revision"`
			History       json.RawMessage `json:"history"`
		} `json:"session"`
	}
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if m.Type != "session.created" || m.Session.ID != "sess_9" {
		t.Fatalf("decoded = %+v", m)
	}
	if m.Session.StateRevision == nil || *m.Session.StateRevision != 7 {
		t.Fatalf("state_revision = %v, want 7 (%s)", m.Session.StateRevision, b)
	}
	var hist struct {
		ID     string `json:"id"`
		Number int    `json:"number"`
		Resume bool   `json:"resume"`
	}
	if err := json.Unmarshal(m.Session.History, &hist); err != nil {
		t.Fatalf("history: %v (%s)", err, m.Session.History)
	}
	if hist.ID != "hist_1" || hist.Number != 1 || !hist.Resume {
		t.Fatalf("history = %+v", hist)
	}
}

func TestExtractSessionBootstrap(t *testing.T) {
	// Empty / nil offer session yields a zero bootstrap.
	for _, empty := range []json.RawMessage{nil, {}, []byte("null"), []byte("")} {
		boot := ExtractSessionBootstrap(empty)
		if boot.StateRevision != nil || boot.History != nil || boot.WindowIndex != nil {
			t.Fatalf("empty offer produced %+v", boot)
		}
		if boot.RawSummary == nil {
			t.Fatal("RawSummary must never be nil")
		}
	}

	// state_snapshot.revision.
	boot := ExtractSessionBootstrap(json.RawMessage(`{"state_snapshot":{"revision":7}}`))
	if boot.StateRevision == nil || *boot.StateRevision != 7 {
		t.Fatalf("state_snapshot revision = %v", boot.StateRevision)
	}
	if boot.RawSummary["has_state_snapshot"] != true {
		t.Fatalf("has_state_snapshot = %v", boot.RawSummary["has_state_snapshot"])
	}

	// state_snapshot wins over state_checkpoint.
	boot = ExtractSessionBootstrap(json.RawMessage(`{"state_snapshot":{"revision":7},"state_checkpoint":{"revision":3}}`))
	if boot.StateRevision == nil || *boot.StateRevision != 7 {
		t.Fatalf("snapshot precedence = %v", boot.StateRevision)
	}

	// state_checkpoint.revision alone.
	boot = ExtractSessionBootstrap(json.RawMessage(`{"state_checkpoint":{"revision":11}}`))
	if boot.StateRevision == nil || *boot.StateRevision != 11 {
		t.Fatalf("state_checkpoint revision = %v", boot.StateRevision)
	}
	if boot.RawSummary["has_state_checkpoint"] != true {
		t.Fatalf("has_state_checkpoint = %v", boot.RawSummary["has_state_checkpoint"])
	}

	// Top-level state_revision fallback.
	boot = ExtractSessionBootstrap(json.RawMessage(`{"state_revision":42}`))
	if boot.StateRevision == nil || *boot.StateRevision != 42 {
		t.Fatalf("top-level state_revision = %v", boot.StateRevision)
	}

	// history preserved verbatim, including every field.
	histJSON := `{"id":"hist_1","number":1,"resume":true,"retention_days":30,"remaining_items":4,"last_item_sequence":99}`
	boot = ExtractSessionBootstrap(json.RawMessage(`{"history":` + histJSON + `}`))
	if string(boot.History) != histJSON {
		t.Fatalf("history = %s, want %s", boot.History, histJSON)
	}
	var summaryHist map[string]any
	raw, ok := boot.RawSummary["history"].(json.RawMessage)
	if !ok {
		t.Fatalf("raw summary history type = %T", boot.RawSummary["history"])
	}
	if err := json.Unmarshal(raw, &summaryHist); err != nil {
		t.Fatalf("summary history: %v", err)
	}
	if summaryHist["id"] != "hist_1" || summaryHist["last_item_sequence"] != float64(99) {
		t.Fatalf("summary history = %v", summaryHist)
	}

	// null history is ignored.
	boot = ExtractSessionBootstrap(json.RawMessage(`{"history":null}`))
	if boot.History != nil {
		t.Fatalf("null history = %s", boot.History)
	}

	// window_index.
	boot = ExtractSessionBootstrap(json.RawMessage(`{"window_index":5}`))
	if boot.WindowIndex == nil || *boot.WindowIndex != 5 {
		t.Fatalf("window_index = %v", boot.WindowIndex)
	}

	// Full summary fields.
	boot = ExtractSessionBootstrap(json.RawMessage(`{"model":"gpt-x","reasoning_effort":"low","state_snapshot":{"revision":2},"history":{"id":"h"},"window_index":1}`))
	if boot.RawSummary["model"] != "gpt-x" {
		t.Fatalf("summary model = %v", boot.RawSummary["model"])
	}
	if boot.RawSummary["reasoning_effort"] != "low" {
		t.Fatalf("summary reasoning_effort = %v", boot.RawSummary["reasoning_effort"])
	}
	if boot.RawSummary["state_revision"] != 2 {
		t.Fatalf("summary state_revision = %v", boot.RawSummary["state_revision"])
	}
	if boot.RawSummary["window_index"] != 1 {
		t.Fatalf("summary window_index = %v", boot.RawSummary["window_index"])
	}
	if boot.RawSummary["offer_session_bytes"] != len(`{"model":"gpt-x","reasoning_effort":"low","state_snapshot":{"revision":2},"history":{"id":"h"},"window_index":1}`) {
		t.Fatalf("offer_session_bytes = %v", boot.RawSummary["offer_session_bytes"])
	}
	keys, ok := boot.RawSummary["top_level_keys"].([]string)
	if !ok || len(keys) != 5 {
		t.Fatalf("top_level_keys = %v", boot.RawSummary["top_level_keys"])
	}

	// Malformed input never panics and reports a parse_error.
	boot = ExtractSessionBootstrap(json.RawMessage(`{not json`))
	if _, ok := boot.RawSummary["parse_error"]; !ok {
		t.Fatalf("expected parse_error, got %v", boot.RawSummary)
	}
	if boot.StateRevision != nil || boot.History != nil {
		t.Fatalf("malformed offer produced %+v", boot)
	}
}

func TestMarshalSessionCreatedWindowIndexWithHistory(t *testing.T) {
	hist := json.RawMessage(`{"id":"hist_1","number":1,"resume":true}`)
	decode := func(t *testing.T, b []byte) (int, bool, bool) {
		t.Helper()
		var m struct {
			Session struct {
				WindowIndex *int            `json:"window_index"`
				History     json.RawMessage `json:"history"`
			} `json:"session"`
		}
		if err := json.Unmarshal(b, &m); err != nil {
			t.Fatalf("unmarshal %s: %v", b, err)
		}
		hasKey := bytes.Contains(b, []byte(`"window_index"`))
		if m.Session.WindowIndex == nil {
			return 0, false, hasKey
		}
		return *m.Session.WindowIndex, true, hasKey
	}

	// history present, window_index absent -> must default to 0 (the live
	// 0x100b91f74 disconnect: Skydive rejects a missing/negative index).
	b, err := MarshalSessionCreatedWithBootstrap("sess_h", SessionBootstrap{History: hist})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	idx, present, hasKey := decode(t, b)
	if !present || idx != 0 || !hasKey {
		t.Fatalf("history without window_index: window_index=%v present=%v raw=%s", idx, present, b)
	}

	// history present, explicit window_index 3 -> preserved.
	three := 3
	b, err = MarshalSessionCreatedWithBootstrap("sess_h", SessionBootstrap{History: hist, WindowIndex: &three})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	idx, present, _ = decode(t, b)
	if !present || idx != 3 {
		t.Fatalf("explicit window_index: window_index=%v present=%v raw=%s", idx, present, b)
	}

	// history present, explicit negative window_index -> clamped to 0.
	neg := -1
	b, err = MarshalSessionCreatedWithBootstrap("sess_h", SessionBootstrap{History: hist, WindowIndex: &neg})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	idx, present, _ = decode(t, b)
	if !present || idx != 0 {
		t.Fatalf("negative window_index: window_index=%v present=%v raw=%s", idx, present, b)
	}

	// history absent, window_index absent -> field omitted entirely.
	b, err = MarshalSessionCreatedWithBootstrap("sess_h", SessionBootstrap{})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	if _, present, hasKey = decode(t, b); present || hasKey {
		t.Fatalf("empty bootstrap must omit window_index: %s", b)
	}

	// history absent, explicit window_index -> still echoed.
	b, err = MarshalSessionCreatedWithBootstrap("sess_h", SessionBootstrap{WindowIndex: &three})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	if idx, present, _ = decode(t, b); !present || idx != 3 {
		t.Fatalf("explicit window_index without history: present=%v idx=%v raw=%s", present, idx, b)
	}
}

func TestExtractSessionBootstrapLiveOfferShape(t *testing.T) {
	// Trimmed from a real Skydive.app POST /realtime/sd offer.
	offer := json.RawMessage(`{
		"client":"skydive",
		"input":[{"role":"user","type":"message","submission_id":"0C608333-1111-2222-3333-444455556666",
			"content":[{"type":"input_text","text":"hello test"}]}],
		"context":"Display IDs in thumbnail order (left,top,right,bottom in desktop points):\n1=(0,0,1728,1117) SIZE=10.9",
		"history":{"id":"hist_live","number":2,"resume":true},
		"window_index":0
	}`)
	boot := ExtractSessionBootstrap(offer)

	if boot.InitialPrompt != "hello test" {
		t.Fatalf("InitialPrompt = %q", boot.InitialPrompt)
	}
	if boot.InitialSubmissionID != "0C608333-1111-2222-3333-444455556666" {
		t.Fatalf("InitialSubmissionID = %q", boot.InitialSubmissionID)
	}
	if !strings.Contains(boot.Context, "1=(0,0,1728,1117)") {
		t.Fatalf("Context = %q", boot.Context)
	}
	if boot.RawSummary["has_context"] != true {
		t.Fatalf("has_context = %v", boot.RawSummary["has_context"])
	}
	if boot.RawSummary["initial_prompt_len"] != len("hello test") {
		t.Fatalf("initial_prompt_len = %v", boot.RawSummary["initial_prompt_len"])
	}
	if len(boot.History) == 0 {
		t.Fatalf("history missing: %+v", boot)
	}

	// Multiple messages: the LAST user message wins, text parts joined.
	multi := json.RawMessage(`{
		"input":[
			{"role":"user","type":"message","submission_id":"s1","content":[{"type":"input_text","text":"first"}]},
			{"role":"assistant","type":"message","content":[{"type":"input_text","text":"ignored"}]},
			{"role":"user","type":"message","submission_id":"s2","content":[{"type":"input_text","text":"one"},{"type":"input_text","text":"two"}]}
		]
	}`)
	boot = ExtractSessionBootstrap(multi)
	if boot.InitialPrompt != "one\ntwo" {
		t.Fatalf("multi InitialPrompt = %q", boot.InitialPrompt)
	}
	if boot.InitialSubmissionID != "s2" {
		t.Fatalf("multi InitialSubmissionID = %q", boot.InitialSubmissionID)
	}

	// No user role: fall back to any message carrying input text.
	noUser := json.RawMessage(`{"input":[{"role":"assistant","type":"message","submission_id":"s9","content":[{"type":"input_text","text":"fallback"}]}]}`)
	boot = ExtractSessionBootstrap(noUser)
	if boot.InitialPrompt != "fallback" || boot.InitialSubmissionID != "s9" {
		t.Fatalf("fallback = %q / %q", boot.InitialPrompt, boot.InitialSubmissionID)
	}

	// Absent / malformed input+context are harmless.
	for _, raw := range []string{`{}`, `{"input":null,"context":null}`, `{"input":{},"context":7}`, `{"input":[{"content":[]}]}`} {
		boot = ExtractSessionBootstrap(json.RawMessage(raw))
		if boot.InitialPrompt != "" || boot.InitialSubmissionID != "" || boot.Context != "" {
			t.Fatalf("%s -> prompt=%q sub=%q ctx=%q", raw, boot.InitialPrompt, boot.InitialSubmissionID, boot.Context)
		}
		if boot.RawSummary["has_context"] != false || boot.RawSummary["initial_prompt_len"] != 0 {
			t.Fatalf("%s summary = %v", raw, boot.RawSummary)
		}
	}
}

func TestMarshalInputAccepted(t *testing.T) {
	b, err := MarshalInputAccepted("evt_1", "sub_1")
	if err != nil {
		t.Fatalf("MarshalInputAccepted: %v", err)
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if m["type"] != "input.accepted" {
		t.Errorf("type = %v", m["type"])
	}
	if m["delivery"] != "inference_transport" {
		t.Errorf("delivery = %v", m["delivery"])
	}
	if m["client_event_id"] != "evt_1" {
		t.Errorf("client_event_id = %v", m["client_event_id"])
	}
	if m["submission_id"] != "sub_1" {
		t.Errorf("submission_id = %v", m["submission_id"])
	}
	if !strings.Contains(string(b), `"delivery":"inference_transport"`) {
		t.Errorf("literal delivery missing: %s", b)
	}
}

func TestMarshalInputAcceptedOmitsEmptySubmission(t *testing.T) {
	b, err := MarshalInputAccepted("evt_2", "")
	if err != nil {
		t.Fatalf("MarshalInputAccepted: %v", err)
	}
	if strings.Contains(string(b), "submission_id") {
		t.Fatalf("submission_id should be omitted when empty: %s", b)
	}
	want := `{"type":"input.accepted","delivery":"inference_transport","client_event_id":"evt_2"}`
	if string(b) != want {
		t.Fatalf("got %s want %s", b, want)
	}
}

func TestMarshalLabelUpdated(t *testing.T) {
	b, err := MarshalLabelUpdated("lbl_1", "Thinking…")
	if err != nil {
		t.Fatalf("MarshalLabelUpdated: %v", err)
	}
	want := `{"type":"computer.label.updated","label_id":"lbl_1","title":"Thinking…"}`
	if string(b) != want {
		t.Fatalf("got %s want %s", b, want)
	}
}

func TestMarshalComputerCommands(t *testing.T) {
	updates := []CommandUpdate{{
		Op:      "ready",
		ID:      "cmd_1",
		Command: map[string]any{"type": "computer.move", "x": map[string]any{"absolute": 300}, "y": map[string]any{"absolute": 300}},
	}}
	b, err := MarshalComputerCommands(1, updates)
	if err != nil {
		t.Fatalf("MarshalComputerCommands: %v", err)
	}
	// Skydive.app's Update.CodingKeys carries "command_id"; a bare "id" key
	// makes the app fail to decode the batch and close the DataChannel.
	if !strings.Contains(string(b), `"command_id":"cmd_1"`) {
		t.Fatalf("update id must be encoded as command_id: %s", b)
	}
	var probe struct {
		Updates []map[string]json.RawMessage `json:"updates"`
	}
	if err := json.Unmarshal(b, &probe); err != nil {
		t.Fatalf("unmarshal updates: %v", err)
	}
	if len(probe.Updates) != 1 {
		t.Fatalf("updates = %d, want 1", len(probe.Updates))
	}
	if _, ok := probe.Updates[0]["id"]; ok {
		t.Fatalf(`update carries a bare "id" key Skydive rejects: %s`, b)
	}
	if got := string(probe.Updates[0]["command_id"]); got != `"cmd_1"` {
		t.Fatalf("command_id = %s, want \"cmd_1\"", got)
	}
	var m struct {
		Type     string          `json:"type"`
		BatchSeq int             `json:"batch_seq"`
		Updates  []CommandUpdate `json:"updates"`
	}
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if m.Type != "computer.commands" {
		t.Errorf("type = %q", m.Type)
	}
	if m.BatchSeq != 1 {
		t.Errorf("batch_seq = %d", m.BatchSeq)
	}
	if len(m.Updates) != 1 || m.Updates[0].Op != "ready" || m.Updates[0].ID != "cmd_1" {
		t.Fatalf("updates = %+v", m.Updates)
	}
	if !strings.HasPrefix(string(b), `{"type":"computer.commands","batch_seq":1,"updates":[`) {
		t.Fatalf("prefix mismatch: %s", b)
	}
}

func TestMarshalComputerCommandsNilUpdates(t *testing.T) {
	b, err := MarshalComputerCommands(0, nil)
	if err != nil {
		t.Fatalf("MarshalComputerCommands nil: %v", err)
	}
	want := `{"type":"computer.commands","batch_seq":0,"updates":[]}`
	if string(b) != want {
		t.Fatalf("got %s want %s", b, want)
	}
}

func TestMarshalErrorAndClosed(t *testing.T) {
	b, err := MarshalError("bad_request", "nope")
	if err != nil {
		t.Fatalf("MarshalError: %v", err)
	}
	// Skydive decodes the code/message from a NESTED "error" object.
	want := `{"type":"error","error":{"code":"bad_request","message":"nope"}}`
	if string(b) != want {
		t.Fatalf("got %s want %s", b, want)
	}

	b, err = MarshalSessionClosed("serverClosed")
	if err != nil {
		t.Fatalf("MarshalSessionClosed: %v", err)
	}
	want = `{"type":"session.closed","reason":"serverClosed"}`
	if string(b) != want {
		t.Fatalf("got %s want %s", b, want)
	}
}

func TestMarshalRespectsMaxEventBytes(t *testing.T) {
	huge := strings.Repeat("x", MaxEventBytes+10)
	cases := map[string]func() ([]byte, error){
		"session.created": func() ([]byte, error) { return MarshalSessionCreated(huge) },
		"input.accepted":  func() ([]byte, error) { return MarshalInputAccepted(huge, "") },
		"label.updated":   func() ([]byte, error) { return MarshalLabelUpdated("l", huge) },
		"error":           func() ([]byte, error) { return MarshalError("c", huge) },
		"session.closed":  func() ([]byte, error) { return MarshalSessionClosed(huge) },
		"commands": func() ([]byte, error) {
			return MarshalComputerCommands(1, []CommandUpdate{{Op: "ready", ID: "x", Command: map[string]any{"type": huge}}})
		},
	}
	for name, fn := range cases {
		if _, err := fn(); err == nil {
			t.Errorf("%s: expected error for oversized event", name)
		}
	}

	// Just under the cap must succeed.
	ok := strings.Repeat("y", MaxEventBytes-100)
	if _, err := MarshalLabelUpdated("l", ok); err != nil {
		t.Fatalf("under-cap label: %v", err)
	}
}

func TestParseInboundEvent(t *testing.T) {
	raw := []byte(`{"type":"input.text.append","event_id":"e1","text":"hello","submission_id":"s1"}`)
	ev, err := ParseInboundEvent(raw)
	if err != nil {
		t.Fatalf("ParseInboundEvent: %v", err)
	}
	if ev.Type != "input.text.append" || ev.EventID != "e1" || ev.Text != "hello" || ev.SubmissionID != "s1" {
		t.Fatalf("decoded = %+v", ev)
	}
	if string(ev.Raw) != string(raw) {
		t.Fatalf("raw not preserved")
	}

	if _, err := ParseInboundEvent([]byte(`not json`)); err == nil {
		t.Fatal("expected error on invalid json")
	}
	if _, err := ParseInboundEvent(nil); err == nil {
		t.Fatal("expected error on empty payload")
	}
}

func TestBuildTBOPrimaryResponse(t *testing.T) {
	want := `{"selection":{"available":false,"aeon_id":null}}`
	if got := string(BuildTBOPrimaryResponse()); got != want {
		t.Fatalf("got %s want %s", got, want)
	}
}

func TestExtractIdentityFromHeaders(t *testing.T) {
	// Fallbacks.
	u, a := ExtractIdentityFromHeaders("", "")
	if u != "local-user" || a != "local-account" {
		t.Fatalf("fallback = %q,%q", u, a)
	}

	// Malformed token falls back cleanly.
	u, a = ExtractIdentityFromHeaders("Bearer not-a-jwt", "")
	if u != "local-user" || a != "local-account" {
		t.Fatalf("malformed = %q,%q", u, a)
	}

	// Explicit account header wins.
	u, a = ExtractIdentityFromHeaders("", "acct_explicit")
	if u != "local-user" || a != "acct_explicit" {
		t.Fatalf("explicit account = %q,%q", u, a)
	}

	// JWT with OpenAI auth claims.
	payload := `{"https://api.openai.com/auth":{"chatgpt_user_id":"user-abc","chatgpt_account_id":"acct-xyz"},"sub":"sub-1"}`
	tok := makeJWT(payload)
	u, a = ExtractIdentityFromHeaders("Bearer "+tok, "")
	if u != "user-abc" || a != "acct-xyz" {
		t.Fatalf("jwt identity = %q,%q", u, a)
	}

	// Explicit header overrides JWT account.
	u, a = ExtractIdentityFromHeaders("Bearer "+tok, "acct-override")
	if u != "user-abc" || a != "acct-override" {
		t.Fatalf("override = %q,%q", u, a)
	}

	// Top-level user_id / account_id fallbacks.
	tok2 := makeJWT(`{"user_id":"top-user","account_id":"top-acct"}`)
	u, a = ExtractIdentityFromHeaders("Bearer "+tok2, "")
	if u != "top-user" || a != "top-acct" {
		t.Fatalf("top-level = %q,%q", u, a)
	}

	// sub fallback for user id.
	tok3 := makeJWT(`{"sub":"only-sub"}`)
	u, _ = ExtractIdentityFromHeaders("Bearer "+tok3, "")
	if u != "only-sub" {
		t.Fatalf("sub fallback = %q", u)
	}
}

func makeJWT(payload string) string {
	hdr := base64.RawURLEncoding.EncodeToString([]byte(`{"alg":"none","typ":"JWT"}`))
	pl := base64.RawURLEncoding.EncodeToString([]byte(payload))
	sig := base64.RawURLEncoding.EncodeToString([]byte("sig"))
	return hdr + "." + pl + "." + sig
}

func TestBuildWHAMUsageResponse(t *testing.T) {
	before := time.Now().Unix()
	payload := BuildWHAMUsageResponse("", "")
	after := time.Now().Unix()

	var m struct {
		UserID       string `json:"user_id"`
		AccountID    string `json:"account_id"`
		LimitReached bool   `json:"limit_reached"`
		HasCredits   bool   `json:"has_credits"`
		RateLimit    struct {
			Allowed       bool `json:"allowed"`
			LimitReached  bool `json:"limit_reached"`
			PrimaryWindow *struct {
				UsedPercent        int   `json:"used_percent"`
				LimitWindowSeconds int64 `json:"limit_window_seconds"`
				ResetAt            int64 `json:"reset_at"`
			} `json:"primary_window"`
			SecondaryWindow *json.RawMessage `json:"secondary_window"`
		} `json:"rate_limit"`
		Credits struct {
			HasCredits bool `json:"has_credits"`
			Unlimited  bool `json:"unlimited"`
		} `json:"credits"`
	}
	if err := json.Unmarshal(payload, &m); err != nil {
		t.Fatalf("unmarshal: %v (%s)", err, payload)
	}
	if m.UserID != "local-user" || m.AccountID != "local-account" {
		t.Errorf("identity = %q,%q", m.UserID, m.AccountID)
	}
	if m.LimitReached {
		t.Error("limit_reached should be false")
	}
	if !m.HasCredits {
		t.Error("has_credits should be true")
	}
	if !m.RateLimit.Allowed || m.RateLimit.LimitReached {
		t.Errorf("rate_limit = %+v", m.RateLimit)
	}
	if m.RateLimit.PrimaryWindow == nil {
		t.Fatal("primary_window missing")
	}
	if m.RateLimit.PrimaryWindow.UsedPercent != 0 || m.RateLimit.PrimaryWindow.LimitWindowSeconds != 18000 {
		t.Errorf("primary_window = %+v", m.RateLimit.PrimaryWindow)
	}
	if m.RateLimit.PrimaryWindow.ResetAt < before+18000 || m.RateLimit.PrimaryWindow.ResetAt > after+18000 {
		t.Errorf("reset_at = %d not now+18000", m.RateLimit.PrimaryWindow.ResetAt)
	}
	if m.RateLimit.SecondaryWindow != nil {
		t.Errorf("secondary_window should be null, got %s", *m.RateLimit.SecondaryWindow)
	}
	if !strings.Contains(string(payload), `"secondary_window":null`) {
		t.Errorf("secondary_window must serialize as null: %s", payload)
	}
	if !m.Credits.HasCredits || !m.Credits.Unlimited {
		t.Errorf("credits = %+v", m.Credits)
	}
}

func TestBuildWHAMUsageEchoesJWTIdentity(t *testing.T) {
	tok := makeJWT(`{"https://api.openai.com/auth":{"chatgpt_user_id":"u-1","chatgpt_account_id":"a-1"}}`)
	payload := BuildWHAMUsageResponse("Bearer "+tok, "")
	if !strings.Contains(string(payload), `"user_id":"u-1"`) {
		t.Errorf("user_id not echoed: %s", payload)
	}
	if !strings.Contains(string(payload), `"account_id":"a-1"`) {
		t.Errorf("account_id not echoed: %s", payload)
	}
}

func TestStatsigDJB2(t *testing.T) {
	if got := StatsigDJB2(""); got != "0" {
		t.Errorf(`StatsigDJB2("") = %s want 0`, got)
	}
	if got := StatsigDJB2("abc"); got != "96354" {
		t.Errorf(`StatsigDJB2("abc") = %s want 96354`, got)
	}
	if StatsigDJB2("skydive-onboarding") == StatsigDJB2("skydive-recordings") {
		t.Error("distinct gates hashed identically")
	}
}

func TestStatsigSHA256Base64(t *testing.T) {
	// SHA-256 of the empty string, base64 std encoding.
	want := "47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU="
	if got := StatsigSHA256Base64(""); got != want {
		t.Fatalf("got %s want %s", got, want)
	}
	if StatsigSHA256Base64("a") == StatsigSHA256Base64("b") {
		t.Error("hash collision on trivial inputs")
	}
}

func TestBuildStatsigInitializeResponse(t *testing.T) {
	before := time.Now().UnixMilli()
	payload := BuildStatsigInitializeResponse([]string{"extra-gate"})
	after := time.Now().UnixMilli()

	if len(payload) > MaxEventBytes {
		t.Logf("note: statsig payload %d bytes (HTTP body, not an event)", len(payload))
	}

	var m struct {
		HasUpdates     bool                   `json:"has_updates"`
		Time           int64                  `json:"time"`
		DynamicConfigs map[string]any         `json:"dynamic_configs"`
		LayerConfigs   map[string]any         `json:"layer_configs"`
		FeatureGates   map[string]statsigGate `json:"feature_gates"`
	}
	if err := json.Unmarshal(payload, &m); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if !m.HasUpdates {
		t.Error("has_updates should be true")
	}
	if m.Time < before || m.Time > after {
		t.Errorf("time = %d not in [%d,%d]", m.Time, before, after)
	}
	if m.DynamicConfigs == nil || len(m.DynamicConfigs) != 0 {
		t.Errorf("dynamic_configs = %v", m.DynamicConfigs)
	}
	if m.LayerConfigs == nil || len(m.LayerConfigs) != 0 {
		t.Errorf("layer_configs = %v", m.LayerConfigs)
	}
	if !strings.Contains(string(payload), `"dynamic_configs":{}`) || !strings.Contains(string(payload), `"layer_configs":{}`) {
		t.Errorf("empty config objects must serialize as {}: %s", payload)
	}

	all := append(append([]string{}, defaultStatsigGates...), "extra-gate")
	for _, name := range all {
		for _, key := range []string{StatsigSHA256Base64(name), StatsigDJB2(name)} {
			g, ok := m.FeatureGates[key]
			if !ok {
				t.Errorf("missing gate key %s (%s)", key, name)
				continue
			}
			if g.Name != key || !g.Value || g.RuleID != "default" || g.IDType != "userID" {
				t.Errorf("gate %s = %+v", key, g)
			}
			if g.SecondaryExposures == nil || len(g.SecondaryExposures) != 0 {
				t.Errorf("gate %s secondary_exposures = %v", key, g.SecondaryExposures)
			}
		}
	}
	// 6 default + 1 extra = 7 gates, each with two keys.
	if len(m.FeatureGates) != len(all)*2 {
		t.Errorf("feature_gates count = %d want %d", len(m.FeatureGates), len(all)*2)
	}
	if !strings.Contains(string(payload), `"secondary_exposures":[]`) {
		t.Errorf("secondary_exposures must serialize as []: %s", payload)
	}
}

func TestDefaultsAreDistinctAndPresent(t *testing.T) {
	want := map[string]bool{
		"skydive-instant-typing":        false,
		"skydive-onboarding":            false,
		"skydive-session-end-reconnect": false,
		"skydive-recordings":            false,
		"macos-mac-parity-spinner":      false,
	}
	for _, g := range defaultStatsigGates {
		if _, ok := want[g]; !ok {
			t.Errorf("unexpected default gate %q", g)
			continue
		}
		want[g] = true
	}
	for g, seen := range want {
		if !seen {
			t.Errorf("missing default gate %q", g)
		}
	}
}

func TestTransportTypeConstant(t *testing.T) {
	if TransportWebRTC != "webrtc" {
		t.Fatalf("TransportWebRTC = %q", TransportWebRTC)
	}
	// Guard against the historically wrong "answer" value.
	if TransportWebRTC == "answer" {
		t.Fatal("transport type must never be \"answer\"")
	}
}

// TestCommandUpdateCarriesInputVideoCaptureNTPMs locks the JSON key Skydive's
// isActionFresh reads. Without a positive value on EVERY update the whole batch
// is skipped with code "stale_context", including computer.stop.
func TestCommandUpdateCarriesInputVideoCaptureNTPMs(t *testing.T) {
	const stamp int64 = 4006362705174
	updates := []CommandUpdate{
		{Op: "ready", ID: "cmd_1_1", Command: map[string]any{"type": "computer.stop"}, InputVideoCaptureNTPMs: stamp},
	}
	raw, err := MarshalComputerCommands(1, updates)
	if err != nil {
		t.Fatalf("MarshalComputerCommands: %v", err)
	}
	var decoded struct {
		Type    string `json:"type"`
		Updates []struct {
			Op                     string         `json:"op"`
			CommandID              string         `json:"command_id"`
			InputVideoCaptureNTPMs int64          `json:"input_video_capture_ntp_ms"`
			Command                map[string]any `json:"command"`
		} `json:"updates"`
	}
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("decode: %v (%s)", err, raw)
	}
	if len(decoded.Updates) != 1 {
		t.Fatalf("updates = %d, want 1", len(decoded.Updates))
	}
	got := decoded.Updates[0]
	if got.InputVideoCaptureNTPMs != stamp {
		t.Fatalf("input_video_capture_ntp_ms = %d, want %d (%s)", got.InputVideoCaptureNTPMs, stamp, raw)
	}
	if got.Op != "ready" || got.CommandID != "cmd_1_1" {
		t.Fatalf("update identity changed: %+v", got)
	}
	if !strings.Contains(string(raw), `"input_video_capture_ntp_ms":4006362705174`) {
		t.Fatalf("wire bytes missing the freshness key: %s", raw)
	}
}

// TestNowNTPMsIsNTPEpoch guards the epoch offset: Skydive compares this value
// against observed_at_ntp_ms in its own telemetry.report, so a Unix-epoch value
// (~1.7e12) is always ~2.2e12 too small.
func TestNowNTPMsIsNTPEpoch(t *testing.T) {
	if NTPEpochOffsetMs != 2208988800000 {
		t.Fatalf("NTPEpochOffsetMs = %d", NTPEpochOffsetMs)
	}
	now := NowNTPMs()
	if now <= 4_000_000_000_000 {
		t.Fatalf("NowNTPMs() = %d, want > 4000000000000 (NTP epoch, not Unix)", now)
	}
	want := time.Now().UnixMilli() + NTPEpochOffsetMs
	if diff := want - now; diff < -5000 || diff > 5000 {
		t.Fatalf("NowNTPMs() = %d, want ~%d", now, want)
	}
	// The optional key must be omitted when unset so older clients keep working.
	b, err := json.Marshal(CommandUpdate{Op: "ready", ID: "cmd_1_1", Command: map[string]any{"type": "computer.stop"}})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	if strings.Contains(string(b), "input_video_capture_ntp_ms") {
		t.Fatalf("zero stamp must be omitted: %s", b)
	}
}
