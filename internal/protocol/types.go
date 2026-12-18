// Package protocol implements the SkydiveEvents/1 wire protocol for the
// local Skydive emulator: JSON message codecs, HTTP companion payload
// builders, and identity extraction helpers.
package protocol

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"strings"
	"time"
)

// OfferRequest is the client -> server SDP offer for POST /realtime/sd.
type OfferRequest struct {
	Session   json.RawMessage `json:"session,omitempty"`
	Transport TransportSDP    `json:"transport"`
}

// AnswerResponse is the server -> client SDP answer. Transport.Type MUST be
// TransportWebRTC ("webrtc").
type AnswerResponse struct {
	Session   SessionInfo  `json:"session"`
	Transport TransportSDP `json:"transport"`
}

// SessionInfo identifies the emulated realtime session.
type SessionInfo struct {
	ID string `json:"id"`
}

// TransportSDP carries the SDP type ("webrtc") and SDP payload.
type TransportSDP struct {
	Type string `json:"type"`
	SDP  string `json:"sdp"`
}

// InboundEvent is a decoded client -> server SkydiveEvents/1 message.
type InboundEvent struct {
	Type          string          `json:"type"`
	EventID       string          `json:"event_id,omitempty"`
	ClientEventID string          `json:"client_event_id,omitempty"`
	ID            string          `json:"id,omitempty"`
	SubmissionID  string          `json:"submission_id,omitempty"`
	Text          string          `json:"text,omitempty"`
	Message       string          `json:"message,omitempty"`
	BatchSeq      int             `json:"batch_seq,omitempty"`
	Raw           json.RawMessage `json:"-"`
}

// CommandUpdate is a single entry in a computer.commands batch.
//
// Skydive.app encodes Update.CommandCodingKeys as
// ['op','command','preview','append','field','command_type','command_id',
// 'input_video_capture_ntp_ms'] (0x100b99c90), so the identifier MUST travel
// as "command_id" — a plain "id" key makes the app throw and close the channel.
type CommandUpdate struct {
	Op      string         `json:"op"` // "ready"
	ID      string         `json:"command_id"`
	Command map[string]any `json:"command"`

	// InputVideoCaptureNTPMs is the NTP-epoch (RFC 5905) millisecond timestamp
	// of the video frame this command acts on. Skydive's isActionFresh
	// (0x1004602a8) skips EVERY command with code "stale_context" when the
	// field is missing or < 1 while client_action_freshness is true, and
	// requires it to sit within ±50ms of the captured frame's own
	// abs-capture-time once video frames are flowing.
	InputVideoCaptureNTPMs int64 `json:"input_video_capture_ntp_ms,omitempty"`
}

// NTPEpochOffsetMs is the number of milliseconds between the Unix epoch
// (1970-01-01) and the NTP epoch (1900-01-01).
const NTPEpochOffsetMs int64 = 2208988800000

// NowNTPMs returns the current time as NTP-epoch milliseconds, the unit
// Skydive uses for input_video_capture_ntp_ms (its own telemetry.report
// observed_at_ntp_ms uses the same clock).
func NowNTPMs() int64 { return time.Now().UnixMilli() + NTPEpochOffsetMs }

const (
	MaxOfferBytes = 10 * 1024 * 1024 // 10 MiB
	MaxEventBytes = 65536            // 64 KiB

	// DeliveryInferenceTransport is the only valid input.accepted delivery value.
	DeliveryInferenceTransport = "inference_transport"

	// TransportWebRTC is the required AnswerResponse.Transport.Type value.
	TransportWebRTC = "webrtc"

	// Identity fallbacks.
	defaultUserID    = "local-user"
	defaultAccountID = "local-account"
)

// ParseInboundEvent decodes a raw client event, retaining the original bytes in Raw.
func ParseInboundEvent(data []byte) (*InboundEvent, error) {
	if len(data) == 0 {
		return nil, errors.New("protocol: empty inbound event")
	}
	if len(data) > MaxEventBytes {
		return nil, fmt.Errorf("protocol: inbound event %d bytes exceeds max %d", len(data), MaxEventBytes)
	}
	var ev InboundEvent
	if err := json.Unmarshal(data, &ev); err != nil {
		return nil, fmt.Errorf("protocol: decode inbound event: %w", err)
	}
	ev.Raw = append(json.RawMessage(nil), data...)
	return &ev, nil
}

func marshalChecked(v any) ([]byte, error) {
	b, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	if len(b) > MaxEventBytes {
		return nil, fmt.Errorf("protocol: event %d bytes exceeds max %d", len(b), MaxEventBytes)
	}
	return b, nil
}

// SessionBootstrap captures the session-restore hints Skydive.app sends inside
// the "session" object of its POST /realtime/sd offer.
//
// Skydive.app verifies that session.created echoes them back:
//   - session.state_snapshot.revision / session.state_checkpoint.revision
//     must equal session.created.session.state_revision,
//   - session.history must equal session.created.session.history.
//
// A mismatch (or an omission) makes the app close the DataChannel ~1ms after
// session.created, so every field present on the offer must round-trip.
//
// It also carries the live prompt and multi-display layout Skydive puts in the
// same object (session.input / session.context). Those are never echoed on the
// wire; they drive the first agent turn and the model's system prompt.
type SessionBootstrap struct {
	StateRevision *int            `json:"state_revision,omitempty"`
	History       json.RawMessage `json:"history,omitempty"`
	WindowIndex   *int            `json:"window_index,omitempty"`

	// InitialPrompt is the user text supplied in session.input when Skydive
	// opens a session with a prompt already submitted.
	InitialPrompt string `json:"-"`
	// InitialSubmissionID is the submission_id of that session.input message.
	InitialSubmissionID string `json:"-"`
	// Context is Skydive's desktop layout description (display bounds in
	// desktop points) from session.context.
	Context string `json:"-"`

	RawSummary map[string]any `json:"-"`
}

// maxHistorySummaryBytes bounds how much of the history object is copied into
// RawSummary for trace logging.
const maxHistorySummaryBytes = 1024

// ExtractSessionBootstrap parses the offer's "session" object and returns the
// restore hints it carries. It never fails: malformed input yields a zero
// SessionBootstrap with a populated RawSummary.
func ExtractSessionBootstrap(offerSession json.RawMessage) SessionBootstrap {
	boot := SessionBootstrap{RawSummary: map[string]any{}}

	trimmed := bytes.TrimSpace(offerSession)
	boot.RawSummary["offer_session_bytes"] = len(trimmed)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return boot
	}

	var top map[string]json.RawMessage
	if err := json.Unmarshal(trimmed, &top); err != nil {
		boot.RawSummary["parse_error"] = err.Error()
		return boot
	}

	keys := make([]string, 0, len(top))
	for k := range top {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	boot.RawSummary["top_level_keys"] = keys

	// state_snapshot.revision / state_checkpoint.revision / state_revision.
	revisionFrom := func(key string) *int {
		raw, ok := top[key]
		if !ok {
			return nil
		}
		var obj map[string]json.RawMessage
		if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
			return nil
		}
		if n, ok := rawInt(obj["revision"]); ok {
			return n
		}
		return nil
	}
	if n := revisionFrom("state_snapshot"); n != nil {
		boot.StateRevision = n
	}
	if boot.StateRevision == nil {
		if n := revisionFrom("state_checkpoint"); n != nil {
			boot.StateRevision = n
		}
	}
	if boot.StateRevision == nil {
		if n, ok := rawInt(top["state_revision"]); ok {
			boot.StateRevision = n
		}
	}
	_, boot.RawSummary["has_state_snapshot"] = top["state_snapshot"]
	_, boot.RawSummary["has_state_checkpoint"] = top["state_checkpoint"]

	// history: preserved verbatim so every field echoes back identically.
	if raw, ok := top["history"]; ok {
		body := bytes.TrimSpace(raw)
		if len(body) > 0 && !bytes.Equal(body, []byte("null")) && json.Valid(body) && body[0] == '{' {
			boot.History = append(json.RawMessage(nil), body...)
		}
	}

	if n, ok := rawInt(top["window_index"]); ok {
		boot.WindowIndex = n
	}

	// context: Skydive's desktop layout (display ids + point bounds), a plain
	// JSON string in the offer.
	if raw, ok := top["context"]; ok {
		var layout string
		if json.Unmarshal(raw, &layout) == nil {
			boot.Context = strings.TrimSpace(layout)
		}
	}
	boot.RawSummary["has_context"] = boot.Context != ""

	// input: the prompt Skydive already submitted when it opened the session,
	// shaped as [{role, type, submission_id, content:[{type, text}]}].
	boot.InitialPrompt, boot.InitialSubmissionID = extractOfferInput(top["input"])
	boot.RawSummary["initial_prompt_len"] = len(boot.InitialPrompt)

	// Compact, trace-safe summary (never the whole offer).
	if raw, ok := top["model"]; ok {
		var model string
		if json.Unmarshal(raw, &model) == nil && model != "" {
			boot.RawSummary["model"] = model
		}
	}
	if raw, ok := top["reasoning_effort"]; ok {
		var effort string
		if json.Unmarshal(raw, &effort) == nil && effort != "" {
			boot.RawSummary["reasoning_effort"] = effort
		}
	}
	if boot.StateRevision != nil {
		boot.RawSummary["state_revision"] = *boot.StateRevision
	} else {
		boot.RawSummary["state_revision"] = nil
	}
	if len(boot.History) > 0 {
		if len(boot.History) <= maxHistorySummaryBytes {
			boot.RawSummary["history"] = append(json.RawMessage(nil), boot.History...)
		} else {
			boot.RawSummary["history"] = truncateString(string(boot.History), maxHistorySummaryBytes)
		}
	}
	if boot.WindowIndex != nil {
		boot.RawSummary["window_index"] = *boot.WindowIndex
	}
	return boot
}

// offerInputMessage is one entry of the offer's session.input array.
type offerInputMessage struct {
	Role         string `json:"role"`
	Type         string `json:"type"`
	SubmissionID string `json:"submission_id"`
	Content      []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	} `json:"content"`
}

// text joins the non-empty text parts of one input message with newlines.
func (m offerInputMessage) text() string {
	parts := make([]string, 0, len(m.Content))
	for _, c := range m.Content {
		if strings.TrimSpace(c.Text) == "" {
			continue
		}
		parts = append(parts, c.Text)
	}
	return strings.Join(parts, "\n")
}

// extractOfferInput returns the prompt (and its submission_id) from the offer's
// session.input array, preferring the last user-role message and falling back
// to the last message that carries any input text.
func extractOfferInput(raw json.RawMessage) (prompt, submissionID string) {
	if len(bytes.TrimSpace(raw)) == 0 || bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
		return "", ""
	}
	var msgs []offerInputMessage
	if err := json.Unmarshal(raw, &msgs); err != nil {
		return "", ""
	}

	choice := -1
	var fallback = -1
	for i, m := range msgs {
		if strings.TrimSpace(m.text()) == "" {
			continue
		}
		fallback = i
		if strings.EqualFold(strings.TrimSpace(m.Role), "user") {
			choice = i
		}
	}
	if choice < 0 {
		choice = fallback
	}
	if choice < 0 {
		return "", ""
	}
	return msgs[choice].text(), strings.TrimSpace(msgs[choice].SubmissionID)
}

// rawInt decodes a JSON integer, reporting false for absent/null/non-integer
// values.
func rawInt(raw json.RawMessage) (*int, bool) {
	if len(bytes.TrimSpace(raw)) == 0 {
		return nil, false
	}
	var n int
	if err := json.Unmarshal(raw, &n); err != nil {
		return nil, false
	}
	return &n, true
}

func truncateString(s string, max int) string {
	if max <= 0 || len(s) <= max {
		return s
	}
	return s[:max]
}

// sessionCreatedSession is the nested "session" object of session.created.
// Field order matters for the wire bytes: id, then the echoed restore hints.
type sessionCreatedSession struct {
	ID            string          `json:"id"`
	StateRevision *int            `json:"state_revision,omitempty"`
	History       json.RawMessage `json:"history,omitempty"`
	WindowIndex   *int            `json:"window_index,omitempty"`
}

type sessionCreatedMsg struct {
	Type    string                `json:"type"`
	Session sessionCreatedSession `json:"session"`
}

// MarshalSessionCreatedWithBootstrap emits
// {"type":"session.created","session":{"id":...,"state_revision":...,"history":...,"window_index":...}}
// omitting the optional fields that were not requested in the offer.
//
// When the offer restores a history session Skydive.app requires a
// non-negative window_index: it compares window_index with 1 and treats a
// negative index as "Skydive did not restore the requested history session."
// Skydive's own offer omits window_index, so it defaults to 0 in that case.
func MarshalSessionCreatedWithBootstrap(sessionID string, boot SessionBootstrap) ([]byte, error) {
	sess := sessionCreatedSession{ID: sessionID}
	sess.StateRevision = boot.StateRevision
	sess.WindowIndex = boot.WindowIndex
	if len(boot.History) > 0 && json.Valid(boot.History) {
		sess.History = boot.History
		if sess.WindowIndex == nil || *sess.WindowIndex < 0 {
			zero := 0
			sess.WindowIndex = &zero
		}
	}
	return marshalChecked(sessionCreatedMsg{
		Type:    "session.created",
		Session: sess,
	})
}

// MarshalSessionCreated emits {"type":"session.created","session":{"id":...}}.
func MarshalSessionCreated(sessionID string) ([]byte, error) {
	return MarshalSessionCreatedWithBootstrap(sessionID, SessionBootstrap{})
}

type inputAcceptedMsg struct {
	Type          string `json:"type"`
	Delivery      string `json:"delivery"`
	ClientEventID string `json:"client_event_id"`
	SubmissionID  string `json:"submission_id,omitempty"`
}

// MarshalInputAccepted emits the input.accepted acknowledgement with
// delivery="inference_transport". submission_id is omitted when empty.
func MarshalInputAccepted(clientEventID, submissionID string) ([]byte, error) {
	return marshalChecked(inputAcceptedMsg{
		Type:          "input.accepted",
		Delivery:      DeliveryInferenceTransport,
		ClientEventID: clientEventID,
		SubmissionID:  submissionID,
	})
}

type labelUpdatedMsg struct {
	Type    string `json:"type"`
	LabelID string `json:"label_id"`
	Title   string `json:"title"`
}

// MarshalLabelUpdated emits {"type":"computer.label.updated",...}.
func MarshalLabelUpdated(labelID, title string) ([]byte, error) {
	return marshalChecked(labelUpdatedMsg{
		Type:    "computer.label.updated",
		LabelID: labelID,
		Title:   title,
	})
}

type computerCommandsMsg struct {
	Type     string          `json:"type"`
	BatchSeq int             `json:"batch_seq"`
	Updates  []CommandUpdate `json:"updates"`
}

// MarshalComputerCommands emits a computer.commands batch.
func MarshalComputerCommands(batchSeq int, updates []CommandUpdate) ([]byte, error) {
	ups := updates
	if ups == nil {
		ups = []CommandUpdate{}
	}
	return marshalChecked(computerCommandsMsg{
		Type:     "computer.commands",
		BatchSeq: batchSeq,
		Updates:  ups,
	})
}

// errorDetail matches Skydive.app's SkydiveAppError decoder: the code and
// message live in a NESTED "error" object, not at the top level.
type errorDetail struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

type errorMsg struct {
	Type  string      `json:"type"`
	Error errorDetail `json:"error"`
}

// MarshalError emits {"type":"error","error":{"code":...,"message":...}}.
func MarshalError(code, message string) ([]byte, error) {
	return marshalChecked(errorMsg{Type: "error", Error: errorDetail{Code: code, Message: message}})
}

type sessionClosedMsg struct {
	Type   string `json:"type"`
	Reason string `json:"reason"`
}

// MarshalSessionClosed emits {"type":"session.closed","reason":...}.
func MarshalSessionClosed(reason string) ([]byte, error) {
	return marshalChecked(sessionClosedMsg{Type: "session.closed", Reason: reason})
}

// BuildTBOPrimaryResponse returns the /backend-api/tbo/primary payload.
func BuildTBOPrimaryResponse() []byte {
	return []byte(`{"selection":{"available":false,"aeon_id":null}}`)
}

type whamWindow struct {
	UsedPercent        int   `json:"used_percent"`
	LimitWindowSeconds int64 `json:"limit_window_seconds"`
	ResetAt            int64 `json:"reset_at"`
}

type whamRateLimit struct {
	Allowed         bool        `json:"allowed"`
	LimitReached    bool        `json:"limit_reached"`
	PrimaryWindow   whamWindow  `json:"primary_window"`
	SecondaryWindow *whamWindow `json:"secondary_window"`
}

type whamCredits struct {
	HasCredits bool `json:"has_credits"`
	Unlimited  bool `json:"unlimited"`
}

type whamUsage struct {
	UserID       string        `json:"user_id"`
	AccountID    string        `json:"account_id"`
	LimitReached bool          `json:"limit_reached"`
	HasCredits   bool          `json:"has_credits"`
	RateLimit    whamRateLimit `json:"rate_limit"`
	Credits      whamCredits   `json:"credits"`
}

// BuildWHAMUsageResponse returns the /backend-api/wham/usage payload, echoing
// identity derived from the request headers.
func BuildWHAMUsageResponse(authHeader, accountIDHeader string) []byte {
	userID, accountID := ExtractIdentityFromHeaders(authHeader, accountIDHeader)
	const windowSeconds int64 = 18000
	resp := whamUsage{
		UserID:       userID,
		AccountID:    accountID,
		LimitReached: false,
		HasCredits:   true,
		RateLimit: whamRateLimit{
			Allowed:      true,
			LimitReached: false,
			PrimaryWindow: whamWindow{
				UsedPercent:        0,
				LimitWindowSeconds: windowSeconds,
				ResetAt:            time.Now().Unix() + windowSeconds,
			},
			SecondaryWindow: nil,
		},
		Credits: whamCredits{HasCredits: true, Unlimited: true},
	}
	b, err := json.Marshal(resp)
	if err != nil {
		return []byte(`{"user_id":"` + defaultUserID + `","account_id":"` + defaultAccountID + `"}`)
	}
	return b
}

// ExtractIdentityFromHeaders derives (userID, accountID) from an optional
// Bearer JWT and an optional explicit ChatGPT-Account-ID header.
func ExtractIdentityFromHeaders(authHeader, accountIDHeader string) (userID, accountID string) {
	userID = ""
	accountID = ""

	if claims, ok := jwtPayloadClaims(authHeader); ok {
		if auth, ok := claims["https://api.openai.com/auth"].(map[string]any); ok {
			userID = stringClaim(auth, "chatgpt_user_id")
			if userID == "" {
				userID = stringClaim(auth, "user_id")
			}
			if accountID == "" {
				accountID = stringClaim(auth, "chatgpt_account_id")
			}
		}
		if userID == "" {
			userID = stringClaim(claims, "user_id")
		}
		if userID == "" {
			userID = stringClaim(claims, "sub")
		}
		if accountID == "" {
			accountID = stringClaim(claims, "account_id")
		}
	}

	if strings.TrimSpace(accountIDHeader) != "" {
		accountID = strings.TrimSpace(accountIDHeader)
	}

	if userID == "" {
		userID = defaultUserID
	}
	if accountID == "" {
		accountID = defaultAccountID
	}
	return userID, accountID
}

func stringClaim(m map[string]any, key string) string {
	if v, ok := m[key].(string); ok {
		return strings.TrimSpace(v)
	}
	return ""
}

// jwtPayloadClaims decodes the payload segment of a Bearer JWT, tolerating a
// missing scheme prefix and malformed input (returns ok=false).
func jwtPayloadClaims(authHeader string) (map[string]any, bool) {
	token := strings.TrimSpace(authHeader)
	if token == "" {
		return nil, false
	}
	if len(token) > 7 && strings.EqualFold(token[:7], "bearer ") {
		token = strings.TrimSpace(token[7:])
	}
	parts := strings.Split(token, ".")
	if len(parts) < 2 || parts[1] == "" {
		return nil, false
	}
	payload := parts[1]
	raw, err := base64.RawURLEncoding.DecodeString(payload)
	if err != nil {
		raw, err = base64.URLEncoding.DecodeString(payload)
		if err != nil {
			return nil, false
		}
	}
	var claims map[string]any
	if err := json.Unmarshal(raw, &claims); err != nil {
		return nil, false
	}
	return claims, true
}
