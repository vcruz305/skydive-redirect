package bridge

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/jpeg"
	"io"
	"math"
	"net/http"
	"strings"
	"time"
)

const defaultSystemPrompt = `You are a precise macOS computer-use agent driving a live desktop through Skydive.
On each turn you receive the user's request, a live screenshot, and factual results from your previous command batch.
Reply with STRICT JSON only (no markdown prose outside the JSON object):

{"label":"<short status>","actions":[...],"done":false}

Action JSON shapes (use these EXACT field names):
- Click:        {"type":"click","x":540,"y":320}
- Double click: {"type":"double_click","x":540,"y":320}
- Right click:  {"type":"right_click","x":540,"y":320}
- Move cursor:  {"type":"move","x":540,"y":320}
- Type text:    {"type":"text","text":"Spotify"}
- Press key:    {"type":"press","key":"space"}   (named keys: return, space, tab, escape, backspace, up, down, left, right, f1..f12, or single character)
- Shortcut:     {"type":"hotkey","name":"cmd+space"}   (chords: cmd+space, cmd+l, cmd+t, cmd+w, cmd+tab; symbolic: space_left, space_right)
- Sleep:        {"type":"sleep","ms":400}
- Scroll:       {"type":"scroll","dx":0,"dy":-300}
- Stop/done:    {"type":"stop"}

Coordinates are VIDEO PICTURE PIXELS (NOT macOS desktop points, NOT normalized 0..1):
- Stay strictly inside the live picture bounds reported in "Picture coordinate space" below.
- On multi-display Macs, the active display is the large main view; other displays appear as thumbnails in the side/bottom strip. Moving into black padding outside the main view or thumbnails fails with execution_failed.

Reliability rules (CRITICAL):
- VERIFY BEFORE DONE: Never set "done": true in the same step you click Play/Open/Submit unless you have already visually confirmed the goal succeeded on the AFTER screenshot (e.g., Play button changed to Pause ||, playback progress bar moved, target app/tab is visibly active).
- MACOS WINDOW FOCUS & MEDIA PLAYBACK: Clicking an unfocused macOS app window (such as Spotify or a browser) often only focuses the window without activating buttons inside it. To play media in Spotify: ensure the Spotify window is focused (click inside it or click its display thumbnail first), then either press {"type":"press","key":"space"} OR click the exact Play button (and verify the Play icon turned into Pause || on the next screenshot).
- APP LAUNCHING (NO DUPLICATES): To open an app via Spotlight, emit:
  [{"type":"hotkey","name":"cmd+space"},{"type":"sleep","ms":400},{"type":"text","text":"<AppName>"},{"type":"sleep","ms":400},{"type":"press","key":"return"},{"type":"sleep","ms":1200}]
  Never re-launch an app via Spotlight if it was already opened: check the top-left macOS menu bar name AND the display thumbnails (T1, T2, ...) — apps frequently open on a secondary display! Click that thumbnail's exact center to switch it into the large view.
- NEVER REPEAT AN INEFFECTIVE CLICK: If the visual observation says the screen barely changed after a click, do NOT click the exact same spot again — choose a corrected button target, use a keyboard shortcut (e.g. {"type":"press","key":"space"}), or switch displays.`

const defaultSystemPromptNormalized1000 = `You are a fast, precise macOS computer-use agent driving a live desktop via Skydive.
Reply with STRICT JSON only (no prose/markdown outside JSON):
{"label":"<short status>","actions":[...],"done":false}

Action shapes (EXACT keys):
- Click / double / right: {"type":"click","x":500,"y":500} | "double_click" | "right_click"
- Move / zoom 2x crop:    {"type":"move","x":500,"y":500} | {"type":"zoom","x":500,"y":500}
- Text / key / shortcut:  {"type":"text","text":"Spotify"} | {"type":"press","key":"space"} | {"type":"hotkey","name":"cmd+space"}
- Sleep / scroll / stop:  {"type":"sleep","ms":200} | {"type":"scroll","dx":0,"dy":-300} | {"type":"stop"}
Named keys: return, space, tab, escape, backspace, up, down, left, right, f1..f12, or single character.

Coordinates are STRICT NORMALIZED 0..1000 relative to the image shown (0=left/top, 1000=right/bottom; bridge converts to pixels).
- Never click black strip padding outside the main view or thumbnails.
- Never click the top macOS menu bar (y < 30) to focus an app (that opens a dropdown menu); click inside the app window or switch to its display thumbnail (T1/T2/T3).
- For tiny buttons (e.g. Play icon, browser tab), use {"type":"zoom","x":...,"y":...} if unsure — you will get a 2x crop where 0..1000 maps cleanly back to full screen.

Rules:
- ALWAYS check "Live macOS windows by display" first! If the requested app (e.g. Spotify, Notes, Chrome) is ALREADY open on another display, click that display's thumbnail center directly instead of opening Spotlight.
- Open app via Spotlight (only if NOT already listed on any display, or to focus a hidden app): [{"type":"hotkey","name":"cmd+space"},{"type":"sleep","ms":150},{"type":"text","text":"<App>"},{"type":"sleep","ms":200},{"type":"press","key":"return"},{"type":"sleep","ms":700}]. After launching, check "Live macOS windows by display" to see which display it opened on and switch there immediately if needed.
- Notes / text dictation: before pressing cmd+n or typing in Apple Notes, ensure Notes is the frontmost focused app (click inside the Notes window after switching to its display, or focus via Spotlight). Then emit [{"type":"hotkey","name":"cmd+n"},{"type":"sleep","ms":250},{"type":"text","text":"<dictated text>"}] — newlines (\n) in text are automatically sent as Return keys. If a follow-up voice turn dictates more text/items while Notes is already open, type them directly into the note.
- Media Play/Pause: focus the app window if needed, then click the Play button ONCE (or press "space") with a short 300ms sleep. Check the AFTER screenshot: if Play changed to Pause || or playback started, set "done":true immediately — NEVER click Play a second time (that pauses it!).
- Always emit concrete actions for user requests (do not return empty actions unless the task is already visibly done).`

func systemPromptForCoordSpace(space CoordSpace) string {
	if space == CoordNormalized1000 {
		return defaultSystemPromptNormalized1000
	}
	return defaultSystemPrompt
}

const (
	chatCompletionTimeout  = 90 * time.Second
	maxResponseBytes       = 8 << 20
	maxErrorBodyBytes      = 4 << 10
	chatTemperature        = 0.1
	chatRetryTemperature   = 0.5
	chatMaxTokens          = 1024
	postActionSettleFast   = 150 * time.Millisecond
	postActionSettleSubmit = 400 * time.Millisecond
	maxConsecutiveZooms    = 2
)

// chatMessage is one entry in the conversation sent to /chat/completions.
// Content is either a string or a list of OpenAI content parts.
type chatMessage struct {
	Role    string `json:"role"`
	Content any    `json:"content"`
}

type openAIClient struct {
	baseURL string
	apiKey  string
	http    *http.Client
}

func newOpenAIClient(baseURL, apiKey string) *openAIClient {
	return &openAIClient{
		baseURL: strings.TrimRight(baseURL, "/"),
		apiKey:  apiKey,
		http:    &http.Client{},
	}
}

func (c *openAIClient) endpoint(path string) string {
	if path == "" {
		return c.baseURL
	}
	if !strings.HasPrefix(path, "/") {
		path = "/" + path
	}
	return c.baseURL + path
}

// httpStatusError carries a non-200 HTTP response from the OpenAI endpoint.
type httpStatusError struct {
	StatusCode int
	Body       string
}

func (e *httpStatusError) Error() string {
	if e.Body == "" {
		return fmt.Sprintf("openai: http %d", e.StatusCode)
	}
	return fmt.Sprintf("openai: http %d: %s", e.StatusCode, e.Body)
}

func isVisionUnsupported(err error) bool {
	var se *httpStatusError
	if errors.As(err, &se) {
		return se.StatusCode == http.StatusBadRequest || se.StatusCode == http.StatusUnprocessableEntity
	}
	return false
}

// systemPrompt returns the configured override or the built-in prompt.
func (s *Session) systemPrompt() string {
	if strings.TrimSpace(s.cfg.SystemPrompt) != "" {
		return s.cfg.SystemPrompt
	}
	return systemPromptForCoordSpace(s.cfg.CoordSpace)
}

// resolveModel returns the configured model or discovers the first one from
// GET /models exactly once per session.
func (s *Session) resolveModel(ctx context.Context) (string, error) {
	s.mu.Lock()
	if s.model != "" {
		m := s.model
		s.mu.Unlock()
		return m, nil
	}
	configured := s.cfg.Model
	s.mu.Unlock()

	if strings.TrimSpace(configured) != "" {
		s.mu.Lock()
		if s.model == "" {
			s.model = configured
		}
		m := s.model
		s.mu.Unlock()
		return m, nil
	}

	reqCtx, cancel := context.WithTimeout(ctx, chatCompletionTimeout)
	defer cancel()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, s.client.endpoint("/models"), nil)
	if err != nil {
		return "", err
	}
	req.Header.Set("Authorization", "Bearer "+s.client.apiKey)
	req.Header.Set("Accept", "application/json")

	resp, err := s.client.http.Do(req)
	if err != nil {
		return "", fmt.Errorf("openai: list models: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes))
	if err != nil {
		return "", fmt.Errorf("openai: read models: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return "", &httpStatusError{StatusCode: resp.StatusCode, Body: truncate(strings.TrimSpace(string(body)), maxErrorBodyBytes)}
	}

	var payload struct {
		Data []struct {
			ID      string `json:"id"`
			OwnedBy string `json:"owned_by"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body, &payload); err != nil {
		return "", fmt.Errorf("openai: decode models: %w", err)
	}
	for _, m := range payload.Data {
		if strings.TrimSpace(m.ID) != "" {
			s.mu.Lock()
			if s.model == "" {
				s.model = m.ID
			}
			if s.modelOwner == "" {
				s.modelOwner = strings.TrimSpace(m.OwnedBy)
			}
			model := s.model
			s.mu.Unlock()
			return model, nil
		}
	}
	return "", fmt.Errorf("openai: no models returned by %s", s.client.endpoint("/models"))
}

// effectiveReasoningEffort adapts the configured reasoning_effort value to the
// serving backend's exact convention: llama.cpp disables thinking on "none"
// (ignoring "off"), while other OpenAI-compatible servers expect "off".
func (s *Session) effectiveReasoningEffort() string {
	eff := strings.ToLower(strings.TrimSpace(s.cfg.ReasoningEffort))
	if eff == "" {
		return ""
	}
	s.mu.Lock()
	owner := strings.ToLower(s.modelOwner)
	s.mu.Unlock()
	if eff == "off" && strings.Contains(owner, "llama") {
		return "none"
	}
	return eff
}

// chatCompletion performs one POST /chat/completions request and returns the
// assistant message content as text.
func (s *Session) chatCompletion(ctx context.Context, model string, history []chatMessage, jpeg []byte) (string, error) {
	return s.chatCompletionWithTemp(ctx, model, history, jpeg, chatTemperature)
}

func (s *Session) chatCompletionWithTemp(ctx context.Context, model string, history []chatMessage, jpeg []byte, temp float64) (string, error) {
	messages := buildMessages(history, jpeg)
	payload := map[string]any{
		"model":       model,
		"messages":    messages,
		"temperature": temp,
		"max_tokens":  chatMaxTokens,
	}
	if eff := s.effectiveReasoningEffort(); eff != "" {
		payload["reasoning_effort"] = eff
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return "", err
	}

	reqCtx, cancel := context.WithTimeout(ctx, chatCompletionTimeout)
	defer cancel()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, s.client.endpoint("/chat/completions"), bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")
	req.Header.Set("Authorization", "Bearer "+s.client.apiKey)

	resp, err := s.client.http.Do(req)
	if err != nil {
		return "", fmt.Errorf("openai: chat: %w", err)
	}
	defer resp.Body.Close()

	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes))
	if err != nil {
		return "", fmt.Errorf("openai: read chat response: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return "", &httpStatusError{
			StatusCode: resp.StatusCode,
			Body:       truncate(strings.TrimSpace(string(raw)), maxErrorBodyBytes),
		}
	}

	var decoded struct {
		Choices []struct {
			Message struct {
				Content json.RawMessage `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(raw, &decoded); err != nil {
		return "", fmt.Errorf("openai: decode chat response: %w", err)
	}
	if len(decoded.Choices) == 0 {
		return "", fmt.Errorf("openai: chat response had no choices")
	}
	text, err := contentToText(decoded.Choices[0].Message.Content)
	if err != nil {
		return "", err
	}
	return text, nil
}

// contentToText accepts either a plain string or a parts array.
func contentToText(raw json.RawMessage) (string, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return "", nil
	}
	var text string
	if err := json.Unmarshal(raw, &text); err == nil {
		return text, nil
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if err := json.Unmarshal(raw, &parts); err != nil {
		return "", fmt.Errorf("openai: unsupported message content: %w", err)
	}
	var b strings.Builder
	for _, p := range parts {
		if p.Text != "" {
			if b.Len() > 0 {
				b.WriteString("\n")
			}
			b.WriteString(p.Text)
		}
	}
	return b.String(), nil
}

// buildMessages copies history and attaches the JPEG to the last user message
// as an image_url content part when a frame is available.
func buildMessages(history []chatMessage, jpeg []byte) []chatMessage {
	out := make([]chatMessage, len(history))
	copy(out, history)
	if len(jpeg) == 0 {
		return out
	}

	idx := -1
	for i := len(out) - 1; i >= 0; i-- {
		if out[i].Role == "user" {
			idx = i
			break
		}
	}
	if idx < 0 {
		return out
	}

	text, _ := out[idx].Content.(string)
	dataURL := "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(jpeg)
	out[idx] = chatMessage{
		Role: "user",
		Content: []any{
			map[string]any{"type": "text", "text": text},
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": dataURL}},
		},
	}
	return out
}

// modelReply is the strict JSON shape requested from the model.
type modelReply struct {
	Label   string           `json:"label"`
	Actions []map[string]any `json:"actions"`
	Done    bool             `json:"done"`
}

// parseModelReply tolerates raw JSON, <think>...</think> reasoning prefixes,
// ```json fenced blocks, leading/trailing prose around a JSON object, and a
// plain-text conversational fallback.
func parseModelReply(text string) modelReply {
	reply, _ := parseModelReplyWithStatus(text)
	return reply
}

// parseModelReplyWithStatus returns the decoded reply and fallback=true when
// no structured JSON object could be parsed from text.
func parseModelReplyWithStatus(text string) (modelReply, bool) {
	trimmed := strings.TrimSpace(stripThinkBlocks(text))

	candidates := make([]string, 0, 3)
	if trimmed != "" {
		candidates = append(candidates, trimmed)
	}
	if unfenced, ok := stripJSONFence(trimmed); ok {
		candidates = append(candidates, unfenced)
	}
	if start := strings.Index(trimmed, "{"); start >= 0 {
		if end := strings.LastIndex(trimmed, "}"); end > start {
			candidates = append(candidates, trimmed[start:end+1])
		}
	}

	for _, candidate := range candidates {
		var reply modelReply
		if err := json.Unmarshal([]byte(candidate), &reply); err != nil {
			continue
		}
		if reply.Label == "" && len(reply.Actions) == 0 && !reply.Done {
			continue
		}
		return normalizeReply(reply), false
	}

	// Plain conversational text: surface it as a label and finish.
	label := trimmed
	if label == "" {
		label = "done"
	}
	return modelReply{
		Label:   truncate(label, maxLabelBytes),
		Actions: []map[string]any{{"type": "stop"}},
		Done:    true,
	}, true
}

// stripThinkBlocks removes <think>...</think> reasoning blocks emitted by
// reasoning models so decoy JSON inside the thought trace cannot confuse
// parseModelReply. If an opening <think> tag has no matching </think>, it
// leaves the text untouched so fallback handling still sees something.
func stripThinkBlocks(s string) string {
	for {
		openIdx := strings.Index(s, "<think>")
		if openIdx < 0 {
			return s
		}
		closeRel := strings.Index(s[openIdx+len("<think>"):], "</think>")
		if closeRel < 0 {
			return s
		}
		closeEnd := openIdx + len("<think>") + closeRel + len("</think>")
		s = s[:openIdx] + s[closeEnd:]
	}
}

func normalizeReply(reply modelReply) modelReply {
	if len(reply.Actions) == 0 {
		reply.Actions = nil
	}
	if reply.Done && len(reply.Actions) == 0 {
		reply.Actions = []map[string]any{{"type": "stop"}}
	}
	return reply
}

// stripJSONFence unwraps ```json ... ``` (or bare ``` ... ```) blocks.
func stripJSONFence(s string) (string, bool) {
	if !strings.HasPrefix(s, "```") {
		return "", false
	}
	rest := s[3:]
	if nl := strings.IndexByte(rest, '\n'); nl >= 0 {
		// Drop the optional language tag ("json", "JSON", ...).
		rest = rest[nl+1:]
	}
	if end := strings.LastIndex(rest, "```"); end >= 0 {
		rest = rest[:end]
	}
	unfenced := strings.TrimSpace(rest)
	if unfenced == "" {
		return "", false
	}
	return unfenced, true
}

func endsWithStop(actions []map[string]any) bool {
	if len(actions) == 0 {
		return false
	}
	last := actions[len(actions)-1]
	t, _ := last["type"].(string)
	t = strings.ToLower(strings.TrimSpace(t))
	return t == "stop" || t == "computer.stop"
}

// pictureGeometryNote decodes the live JPEG frame and pairs it with Skydive's
// Desktop context display list so the model knows the exact picture pixel
// bounds (and detected thumbnail rects) accepted by computer.move.
func pictureGeometryNote(jpegData []byte, deskCtx string) (note string, width, height int) {
	if len(jpegData) == 0 {
		return "", 0, 0
	}
	img, err := jpeg.Decode(bytes.NewReader(jpegData))
	if err != nil {
		// Fall back to header-only dimensions if full decode fails.
		cfg, cerr := jpeg.DecodeConfig(bytes.NewReader(jpegData))
		if cerr != nil || cfg.Width <= 0 || cfg.Height <= 0 {
			return "", 0, 0
		}
		fa := FrameAnalysis{Width: cfg.Width, Height: cfg.Height, MainRect: image.Rect(0, 0, cfg.Width, cfg.Height)}
		return FormatPictureGeometryNote(fa, false), cfg.Width, cfg.Height
	}
	fa := AnalyzeFrame(img, deskCtx)
	return FormatPictureGeometryNote(fa, false), fa.Width, fa.Height
}

// extractLastClickPoint returns the pixel coordinate targeted by the last
// click/move+click in a normalized action batch, if any.
func extractLastClickPoint(actions []map[string]any) *image.Point {
	var cur *image.Point
	var clicked *image.Point
	for _, a := range actions {
		t, _ := a["type"].(string)
		switch t {
		case "computer.move":
			if xMap, ok := a["x"].(map[string]any); ok {
				if yMap, ok2 := a["y"].(map[string]any); ok2 {
					xAbs, hasX := numberOr(xMap["absolute"])
					yAbs, hasY := numberOr(yMap["absolute"])
					if hasX && hasY {
						pt := image.Pt(int(math.Round(xAbs)), int(math.Round(yAbs)))
						cur = &pt
					}
				}
			}
		case "computer.click":
			if cur != nil {
				pt := *cur
				clicked = &pt
			}
		}
	}
	return clicked
}

// extractSpotlightLaunch detects a Cmd+Space -> text -> Return launch sequence
// inside a normalized batch and returns the launched app name (empty if none).
func extractSpotlightLaunch(actions []map[string]any) string {
	sawCmd := false
	sawSpace := false
	typed := ""
	sawReturn := false
	for _, a := range actions {
		t, _ := a["type"].(string)
		switch t {
		case "computer.hold":
			k := strings.ToLower(strOr(a["key"], ""))
			if k == "cmd" || k == "command" {
				sawCmd = true
			}
		case "computer.press":
			k := strings.ToLower(strOr(a["key"], ""))
			if sawCmd && k == "space" {
				sawSpace = true
			} else if sawSpace && (k == "return" || k == "enter") {
				sawReturn = true
			}
		case "computer.text":
			if sawSpace {
				typed = strings.TrimSpace(strOr(a["text"], ""))
			}
		}
	}
	if sawSpace && typed != "" && sawReturn {
		return typed
	}
	return ""
}

// postActionSettleDuration returns how long to let macOS render UI changes
// after a command batch completes before requesting the post-action PLI frame.
// Returns 0 when the batch already ended with a sleep >= 300ms.
func postActionSettleDuration(actions []map[string]any) time.Duration {
	if len(actions) == 0 {
		return 0
	}
	last := actions[len(actions)-1]
	if t, _ := last["type"].(string); t == "computer.sleep" {
		if ms, ok := numberOr(last["ms"]); ok && ms >= 300 {
			return 0
		}
	}
	for _, a := range actions {
		t, _ := a["type"].(string)
		if t == "computer.text" {
			return postActionSettleSubmit
		}
		if t == "computer.press" {
			k := strings.ToLower(strOr(a["key"], ""))
			if k == "return" || k == "enter" {
				return postActionSettleSubmit
			}
		}
	}
	return postActionSettleFast
}

func nearPoint(a, b image.Point, tol int) bool {
	dx := a.X - b.X
	if dx < 0 {
		dx = -dx
	}
	dy := a.Y - b.Y
	if dy < 0 {
		dy = -dy
	}
	return dx <= tol && dy <= tol
}

type batchResultSummary struct {
	Succeeded       int
	Failed          []string
	SkippedStale    int
	UserInterrupted bool
}

// inspectBatchResults parses one or more concatenated computer.command.results
// JSON payloads into actionable outcome counts (failed commands, stale_context
// display switches, and manual user_input interrupts).
func inspectBatchResults(data []byte) batchResultSummary {
	var sum batchResultSummary
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 {
		return sum
	}
	type item struct {
		CommandID string `json:"command_id"`
		Status    string `json:"status"`
		Code      string `json:"code"`
	}
	type envelope struct {
		Results []item `json:"results"`
	}
	var envelopes []envelope
	if trimmed[0] == '[' {
		_ = json.Unmarshal(trimmed, &envelopes)
	} else {
		var single envelope
		if json.Unmarshal(trimmed, &single) == nil {
			envelopes = []envelope{single}
		}
	}
	for _, env := range envelopes {
		for _, r := range env.Results {
			switch strings.ToLower(strings.TrimSpace(r.Status)) {
			case "succeeded", "ok":
				sum.Succeeded++
			case "interrupted":
				if strings.EqualFold(r.Code, "user_input") {
					sum.UserInterrupted = true
				}
			case "skipped":
				if strings.EqualFold(r.Code, "stale_context") {
					sum.SkippedStale++
				}
			case "failed", "error":
				detail := r.CommandID
				if r.Code != "" {
					detail += "(" + r.Code + ")"
				}
				sum.Failed = append(sum.Failed, detail)
			}
		}
	}
	return sum
}

// extractZoomAction returns the first bridge-local zoom/crop action emitted by
// the model, if any (these are fulfilled locally by cropping & 2x-upscaling
// the screenshot without dispatching any Skydive command).
func extractZoomAction(rawActions []map[string]any) (map[string]any, bool) {
	for _, a := range rawActions {
		if a == nil {
			continue
		}
		t := strings.ToLower(strings.TrimSpace(strOr(a["type"], "")))
		t = strings.TrimPrefix(t, "computer.")
		switch t {
		case "zoom", "zoom_in", "crop", "magnify":
			return a, true
		}
	}
	return nil, false
}

// scaleActionsToPicture converts absolute computer.move coordinates from model
// space (normalized_1000 and/or an active zoomed crop) into exact clamped
// Skydive composite video picture pixels. Relative offsets are left untouched.
func scaleActionsToPicture(actions []map[string]any, fa FrameAnalysis, space CoordSpace, zoom *image.Rectangle, zoomImgW, zoomImgH int) {
	if len(actions) == 0 || fa.Width <= 0 || fa.Height <= 0 {
		return
	}
	if space != CoordNormalized1000 && zoom == nil {
		return
	}
	for _, a := range actions {
		if t, _ := a["type"].(string); t != "computer.move" {
			continue
		}
		xMap, okX := a["x"].(map[string]any)
		yMap, okY := a["y"].(map[string]any)
		if !okX || !okY {
			continue
		}
		rawX, hasAbsX := numberOr(xMap["absolute"])
		rawY, hasAbsY := numberOr(yMap["absolute"])
		if !hasAbsX || !hasAbsY {
			continue
		}
		px, py := MapModelCoordToPicture(rawX, rawY, fa.Width, fa.Height, space, zoom, zoomImgW, zoomImgH)
		xMap["absolute"] = float64(px)
		yMap["absolute"] = float64(py)
	}
}

// runOpenAITurn drives the bounded agent loop against the local endpoint.
func (s *Session) runOpenAITurn(ctx context.Context, prompt string, results <-chan []byte) {
	model, err := s.resolveModel(ctx)
	if err != nil {
		if ctx.Err() == nil {
			s.emitError("openai_models_error", err.Error())
		}
		return
	}

	// NewSession already folds Bootstrap.Context into cfg.SystemPrompt; never
	// append it a second time.
	baseSysPrompt := s.systemPrompt()
	memNote, recentApps := s.recentTurnsNote()
	if memNote != "" {
		baseSysPrompt = baseSysPrompt + "\n\n" + memNote
	}

	history := []chatMessage{{Role: "system", Content: baseSysPrompt}}
	if strings.TrimSpace(prompt) != "" {
		history = append(history, chatMessage{Role: "user", Content: prompt})
	}

	var turnLabels []string
	var turnLaunchedApps []string
	launchedSet := make(map[string]bool, len(recentApps))
	for app := range recentApps {
		launchedSet[app] = true
	}
	turnCompleted := false
	defer func() {
		s.recordTurnMemory(turnRecord{
			At:           time.Now(),
			Prompt:       prompt,
			Labels:       turnLabels,
			LaunchedApps: turnLaunchedApps,
			Completed:    turnCompleted,
		})
	}()

	var prevImg image.Image
	var lastClickPt *image.Point
	var recentClicks []image.Point
	var activeZoom *image.Rectangle
	zoomImgW, zoomImgH := 0, 0
	consecutiveZooms := 0
	lastGeomW, lastGeomH := 0, 0
	jsonRepairUsed := false
	nextStepTemp := chatTemperature

	stopSent := false
	for step := 0; step < s.cfg.MaxSteps; step++ {
		if ctx.Err() != nil {
			return
		}

		if step == 0 {
			// Skydive only accepts commands whose input_video_capture_ntp_ms
			// matches a real captured frame, so never fire the first batch
			// before the first frame has landed.
			s.waitForFirstVideoFrame(ctx)
			if ctx.Err() != nil {
				return
			}
		}

		var rawJPEG []byte
		if s.useVision() || step == 0 {
			if frame, ferr := s.transport.LatestFrameJPEG(ctx); ferr == nil && len(frame) > 0 {
				rawJPEG = frame
			}
		}

		var currImg image.Image
		var fa FrameAnalysis
		gridEnabled := s.useVision() && s.cfg.VisionGrid
		if len(rawJPEG) > 0 {
			if decoded, derr := jpeg.Decode(bytes.NewReader(rawJPEG)); derr == nil {
				currImg = decoded
				fa = AnalyzeFrame(currImg, s.cfg.Bootstrap.Context)
			} else if cfg, cerr := jpeg.DecodeConfig(bytes.NewReader(rawJPEG)); cerr == nil && cfg.Width > 0 && cfg.Height > 0 {
				fa = FrameAnalysis{Width: cfg.Width, Height: cfg.Height, MainRect: image.Rect(0, 0, cfg.Width, cfg.Height)}
			}
		}

		// Update picture geometry AND live macOS window-to-display map on
		// every step so the model always knows exactly which screen every open
		// app (e.g. Spotify, Notes, Chrome) is on.
		frontmostApp := ""
		var liveWinNote string
		if s.cfg.WindowLister != nil {
			if wins := s.cfg.WindowLister(); len(wins) > 0 {
				liveWinNote, frontmostApp = FormatDisplayWindowsNote(wins, s.cfg.Bootstrap.Context, fa, s.cfg.CoordSpace)
			}
		}
		if fa.Width > 0 && fa.Height > 0 {
			note := FormatPictureGeometryNoteForSpace(fa, gridEnabled, s.cfg.CoordSpace)
			sysContent := baseSysPrompt
			if note != "" {
				sysContent += "\n\n" + note
			}
			if liveWinNote != "" {
				sysContent += "\n\n" + liveWinNote
			}
			history[0].Content = sysContent
			if fa.Width != lastGeomW || fa.Height != lastGeomH {
				lastGeomW, lastGeomH = fa.Width, fa.Height
				// Clear any active zoom if the underlying display resolution changed.
				activeZoom = nil
				zoomImgW, zoomImgH = 0, 0
				consecutiveZooms = 0
				thumbAudit := make([]map[string]any, 0, len(fa.Thumbnails))
				for _, tb := range fa.Thumbnails {
					thumbAudit = append(thumbAudit, map[string]any{
						"idx":        tb.Index,
						"display_id": tb.DisplayID,
						"active":     tb.IsActive,
						"x_px":       tb.Center.X,
						"y_px":       tb.Center.Y,
						"x_norm":     int(math.Round(float64(tb.Center.X) * 1000.0 / float64(fa.Width))),
						"y_norm":     int(math.Round(float64(tb.Center.Y) * 1000.0 / float64(fa.Height))),
					})
				}
				if b, merr := json.Marshal(map[string]any{
					"type":           "picture_geometry",
					"width":          fa.Width,
					"height":         fa.Height,
					"active_display": fa.ActiveDisplayID,
					"main_w":         fa.MainRect.Dx(),
					"main_h":         fa.MainRect.Dy(),
					"thumbnails":     len(fa.Thumbnails),
					"thumb_centers":  thumbAudit,
					"coord_space":    string(s.cfg.CoordSpace),
				}); merr == nil {
					s.trace("meta", b)
				}
			}
		}

		// Compute perceptual visual diff vs previous step's frame (skip while
		// presenting a bridge-local zoom view since no action executed yet).
		var diffMAD, diffArea float64
		var sizeChanged bool
		stuckWarning := ""
		if step > 0 && activeZoom == nil && prevImg != nil && currImg != nil && len(history) > 0 && history[len(history)-1].Role == "user" {
			diffMAD, diffArea, sizeChanged = FrameDiff(prevImg, currImg)
			var obs strings.Builder
			if prevText, ok := history[len(history)-1].Content.(string); ok {
				obs.WriteString(prevText)
			}
			if sizeChanged {
				fmt.Fprintf(&obs, "\nVisual observation: Active display/picture size CHANGED to %dx%d (active Display %d).", fa.Width, fa.Height, fa.ActiveDisplayID)
			} else if diffArea < 1.5 && diffMAD < 0.8 {
				fmt.Fprintf(&obs, "\nVisual observation: Screen visual change after batch was NEGLIGIBLE (%.1f%% luma diff, %.1f%% area changed) — your last action likely had NO visible effect.", diffMAD, diffArea)
			} else {
				fmt.Fprintf(&obs, "\nVisual observation: Screen visibly changed after batch (%.1f%% luma diff, %.1f%% area changed).", diffMAD, diffArea)
			}

			// Detect repeated ineffective clicks at the same spot.
			if lastClickPt != nil && !sizeChanged && diffArea < 1.5 && diffMAD < 0.8 {
				sameCount := 0
				for _, prevPt := range recentClicks {
					if nearPoint(prevPt, *lastClickPt, 14) {
						sameCount++
					}
				}
				if sameCount >= 2 {
					stuckWarning = fmt.Sprintf("repeated_click_%d_%d", lastClickPt.X, lastClickPt.Y)
					fmt.Fprintf(&obs, "\nWARNING: You have already clicked near that same spot %d times with NO visual change. Do NOT click the same spot again. Use {\"type\":\"zoom\",\"x\":...,\"y\":...} to inspect the button up close, pick a different control, check other display thumbnails (T1/T2/T3), or use a keyboard shortcut (e.g. press space to play/pause).",
						sameCount)
				}
			}
			history[len(history)-1].Content = obs.String()
		}

		// Attach zoomed 2x crop if active, otherwise clean raw (or downscaled / opt-in grid) JPEG.
		var sendJPEG []byte
		zoomedStep := false
		if s.useVision() && len(rawJPEG) > 0 {
			if activeZoom != nil && currImg != nil {
				if cropJPG, zw, zh, zerr := CropAndZoomJPEG(currImg, *activeZoom); zerr == nil && len(cropJPG) > 0 {
					sendJPEG = cropJPG
					zoomImgW, zoomImgH = zw, zh
					zoomedStep = true
				} else {
					activeZoom = nil
					zoomImgW, zoomImgH = 0, 0
					sendJPEG = rawJPEG
				}
			} else if gridEnabled && currImg != nil && s.cfg.CoordSpace != CoordNormalized1000 {
				if annotated, aerr := AnnotateFrameJPEG(currImg, fa, lastClickPt); aerr == nil && len(annotated) > 0 {
					sendJPEG = annotated
				} else {
					sendJPEG = rawJPEG
				}
			} else if s.cfg.VisionMaxWidth > 0 && currImg != nil {
				if resized, rerr := ResizeImageToJPEG(currImg, s.cfg.VisionMaxWidth, 84); rerr == nil && len(resized) > 0 {
					sendJPEG = resized
				} else {
					sendJPEG = rawJPEG
				}
			} else {
				sendJPEG = rawJPEG
			}
		}

		stepTemp := nextStepTemp
		nextStepTemp = chatTemperature
		llmStart := time.Now()
		content, reqErr := s.chatCompletionWithTemp(ctx, model, history, sendJPEG, stepTemp)
		if reqErr != nil && len(sendJPEG) > 0 && s.cfg.VisionMode == VisionAuto && isVisionUnsupported(reqErr) && ctx.Err() == nil {
			s.disableVision()
			content, reqErr = s.chatCompletionWithTemp(ctx, model, history, nil, stepTemp)
		}
		llmMs := time.Since(llmStart).Milliseconds()
		if reqErr != nil {
			if ctx.Err() == nil {
				s.emitError("openai_error", reqErr.Error())
			}
			return
		}

		reply, parseFallback := parseModelReplyWithStatus(content)

		// One bounded JSON-repair retry if the model emitted broken/truncated
		// JSON (contains '{' or fenced code) or an empty reply; clean plain
		// conversational text finishes normally without an extra round-trip.
		looksLikeBrokenJSON := strings.TrimSpace(content) == "" ||
			strings.Contains(content, "{") ||
			strings.Contains(content, "```")
		if parseFallback && looksLikeBrokenJSON && !jsonRepairUsed && step < s.cfg.MaxSteps-1 && ctx.Err() == nil {
			jsonRepairUsed = true
			repairHist := append(append([]chatMessage(nil), history...),
				chatMessage{Role: "assistant", Content: content},
				chatMessage{Role: "user", Content: `Your last response was not valid JSON. Reply ONLY with a single JSON object of the form {"label":"...","actions":[...],"done":false} with no prose outside the JSON.`},
			)
			if retryContent, rerr := s.chatCompletion(ctx, model, repairHist, nil); rerr == nil {
				if retryReply, retryFallback := parseModelReplyWithStatus(retryContent); !retryFallback {
					content = retryContent
					reply = retryReply
					parseFallback = false
				}
			}
		}

		// Handle bridge-local zoom/crop action BEFORE translating to Skydive
		// wire commands (zero clicks sent to Skydive on a zoom step).
		if zoomAct, isZoom := extractZoomAction(reply.Actions); isZoom && !reply.Done && step < s.cfg.MaxSteps-1 {
			history = append(history, chatMessage{Role: "assistant", Content: content})
			if lbl := strings.TrimSpace(reply.Label); lbl != "" {
				turnLabels = append(turnLabels, lbl)
				s.sendLabel(lbl)
			}
			var nextRect image.Rectangle
			var okRect bool
			if currImg != nil && consecutiveZooms < maxConsecutiveZooms {
				if activeZoom != nil {
					// Nested zoom inside an already-zoomed crop: map through activeZoom.
					subFA := FrameAnalysis{Width: activeZoom.Dx(), Height: activeZoom.Dy()}
					if s.cfg.CoordSpace != CoordNormalized1000 && zoomImgW > 0 && zoomImgH > 0 {
						subFA = FrameAnalysis{Width: zoomImgW, Height: zoomImgH}
					}
					if subRect, ok := ComputeZoomRect(subFA, zoomAct, s.cfg.CoordSpace); ok {
						scaleX := float64(activeZoom.Dx()) / float64(subFA.Width)
						scaleY := float64(activeZoom.Dy()) / float64(subFA.Height)
						nextRect = image.Rect(
							activeZoom.Min.X+int(math.Round(float64(subRect.Min.X)*scaleX)),
							activeZoom.Min.Y+int(math.Round(float64(subRect.Min.Y)*scaleY)),
							activeZoom.Min.X+int(math.Round(float64(subRect.Max.X)*scaleX)),
							activeZoom.Min.Y+int(math.Round(float64(subRect.Max.Y)*scaleY)),
						).Intersect(image.Rect(0, 0, fa.Width, fa.Height))
						okRect = nextRect.Dx() >= 32 && nextRect.Dy() >= 32
					}
				} else {
					nextRect, okRect = ComputeZoomRect(fa, zoomAct, s.cfg.CoordSpace)
				}
			}

			if b, merr := json.Marshal(map[string]any{
				"type":          "llm_step",
				"step":          step,
				"w":             fa.Width,
				"h":             fa.Height,
				"llm_ms":        llmMs,
				"label":         truncate(reply.Label, 120),
				"raw_actions":   reply.Actions,
				"actions_count": 0,
				"zoomed_step":   zoomedStep,
				"zoom_ok":       okRect,
				"zoom_rect":     []int{nextRect.Min.X, nextRect.Min.Y, nextRect.Max.X, nextRect.Max.Y},
			}); merr == nil {
				s.trace("meta", b)
			}

			if okRect {
				rCopy := nextRect
				activeZoom = &rCopy
				consecutiveZooms++
				coordHint := "0..1000"
				if s.cfg.CoordSpace != CoordNormalized1000 {
					coordHint = "zoomed image pixel"
				}
				history = append(history, chatMessage{
					Role: "user",
					Content: fmt.Sprintf(
						"ZOOMED VIEW ACTIVE (2x magnified crop of the region you requested): give x, y in %s coordinates relative to THIS zoomed image — the bridge will map your click directly back to exact full-screen coordinates and return to the full screen afterward. Emit your click now.",
						coordHint,
					),
				})
				continue
			}

			// Zoom limit reached or invalid zoom rect: return to full screen and ask for an action.
			activeZoom = nil
			zoomImgW, zoomImgH = 0, 0
			consecutiveZooms = 0
			history = append(history, chatMessage{
				Role:    "user",
				Content: "Zoom limit reached (or invalid zoom region). Returned to full-screen view — emit a direct click, hotkey, or key press now.",
			})
			continue
		}

		// Translate the model's loose action vocabulary into exact Skydive
		// commands, then rescale model coordinates (0..1000 and/or active zoom)
		// into clamped full-screen Skydive video picture pixels.
		actions, droppedActions := normalizeActionsWithDropped(reply.Actions)
		scaleActionsToPicture(actions, fa, s.cfg.CoordSpace, activeZoom, zoomImgW, zoomImgH)
		// Once a real action executes, exit zoom mode so the post-action
		// verification screenshot shows the full desktop again.
		usedZoom := activeZoom != nil
		activeZoom = nil
		zoomImgW, zoomImgH = 0, 0
		consecutiveZooms = 0

		if reply.Done && !endsWithStop(actions) {
			actions = append(actions, map[string]any{"type": "computer.stop"})
		}

		stepTrace := map[string]any{
			"type":             "llm_step",
			"step":             step,
			"w":                fa.Width,
			"h":                fa.Height,
			"active_display":   fa.ActiveDisplayID,
			"frontmost_app":    frontmostApp,
			"thumbnails":       len(fa.Thumbnails),
			"coord_space":      string(s.cfg.CoordSpace),
			"reasoning_effort": s.effectiveReasoningEffort(),
			"zoomed_step":      zoomedStep || usedZoom,
			"llm_ms":           llmMs,
			"frame_diff_mad":   math.Round(diffMAD*10) / 10,
			"frame_diff_area":  math.Round(diffArea*10) / 10,
			"size_changed":     sizeChanged,
			"label":            truncate(reply.Label, 120),
			"raw_actions":      reply.Actions,
			"actions_count":    len(actions),
			"dropped_actions":  droppedActions,
			"done":             reply.Done,
			"parse_fallback":   parseFallback,
			"stuck_warning":    stuckWarning,
		}
		if parseFallback {
			stepTrace["raw_preview"] = truncate(strings.TrimSpace(content), 200)
		}
		if b, merr := json.Marshal(stepTrace); merr == nil {
			s.trace("meta", b)
		}

		history = append(history, chatMessage{Role: "assistant", Content: content})

		if lbl := strings.TrimSpace(reply.Label); lbl != "" {
			turnLabels = append(turnLabels, lbl)
			s.sendLabel(lbl)
		}

		// Hard-block repeating the exact same ineffective click >= 2 times in
		// a row (breaks greedy repetition loops like clicking center of main
		// view when intending to click a right-strip display thumbnail!).
		if pt := extractLastClickPoint(actions); pt != nil && !reply.Done && step < s.cfg.MaxSteps-1 && len(actions) <= 3 {
			samePrev := 0
			for _, prevPt := range recentClicks {
				if nearPoint(prevPt, *pt, 14) {
					samePrev++
				}
			}
			if samePrev >= 2 && !sizeChanged && diffArea < 1.5 && diffMAD < 0.8 {
				nextStepTemp = chatRetryTemperature
				var hint strings.Builder
				fmt.Fprintf(&hint, "BLOCKED repeated ineffective click: you already clicked that exact spot %d times with NO visual change. You MUST choose a DIFFERENT coordinate or action.", samePrev)
				// If the model was trying to switch displays, hand it the exact thumbnail center.
				lblLower := strings.ToLower(reply.Label)
				for _, tb := range fa.Thumbnails {
					if tb.DisplayID > 0 && !tb.IsActive && strings.Contains(lblLower, fmt.Sprintf("display %d", tb.DisplayID)) {
						tx, ty := tb.Center.X, tb.Center.Y
						if s.cfg.CoordSpace == CoordNormalized1000 && fa.Width > 0 && fa.Height > 0 {
							tx = int(math.Round(float64(tx) * 1000.0 / float64(fa.Width)))
							ty = int(math.Round(float64(ty) * 1000.0 / float64(fa.Height)))
						}
						fmt.Fprintf(&hint, " To switch to Display %d, click Thumbnail T%d at EXACTLY x=%d, y=%d (in the right-hand thumbnail strip, NOT the main view)!", tb.DisplayID, tb.Index, tx, ty)
						break
					}
				}
				history = append(history, chatMessage{Role: "user", Content: hint.String()})
				if currImg != nil {
					prevImg = currImg
				}
				continue
			}
		}

		// Track clicks and Spotlight app launches for next-step crosshair +
		// duplicate-launch protection.
		dupLaunchApp := ""
		blockedDupLaunch := false
		if app := extractSpotlightLaunch(actions); app != "" {
			key := strings.ToLower(app)
			if launchedSet[key] {
				dupLaunchApp = app
				// Intercept duplicate Spotlight launch instead of opening the
				// same app a second time, giving the model immediate guidance.
				if !reply.Done && step < s.cfg.MaxSteps-1 {
					blockedDupLaunch = true
				}
			} else {
				launchedSet[key] = true
				turnLaunchedApps = append(turnLaunchedApps, app)
			}
		}
		if currImg != nil {
			prevImg = currImg
		}
		if blockedDupLaunch {
			history = append(history, chatMessage{
				Role: "user",
				Content: fmt.Sprintf(
					"BLOCKED duplicate Spotlight launch for %q: %q was already launched earlier in this session. Do NOT open Spotlight for %q again. Check the top-left macOS menu bar and the display thumbnails (T1/T2) on the screenshot — click a thumbnail center to switch displays, or interact with the app directly (e.g. press space or click its control).",
					dupLaunchApp, dupLaunchApp, dupLaunchApp,
				),
			})
			continue
		}
		if pt := extractLastClickPoint(actions); pt != nil {
			cp := *pt
			lastClickPt = &cp
			recentClicks = append(recentClicks, cp)
		}

		batchSeq := 0
		var batchIDs []string
		if len(actions) > 0 {
			s.markTurnActed()
			seq, expected, sendErr := s.sendActions(actions)
			if sendErr != nil {
				return
			}
			batchSeq = seq
			batchIDs = expected
			if endsWithStop(actions) {
				stopSent = true
			}
		}

		if reply.Done {
			turnCompleted = true
			if len(batchIDs) > 0 {
				bt, bq := batchResultTiming(actions)
				_, _ = waitForBatchResultsWithQuiet(ctx, results, batchSeq, batchIDs, bt, bq)
			}
			return
		}

		if len(actions) == 0 {
			if !stopSent {
				if _, _, err := s.sendActions([]map[string]any{{"type": "stop"}}); err == nil {
					stopSent = true
				}
			}
			turnCompleted = true
			return
		}

		if stopSent {
			turnCompleted = true
			return
		}

		bt, bq := batchResultTiming(actions)
		data, complete := waitForBatchResultsWithQuiet(ctx, results, batchSeq, batchIDs, bt, bq)
		if ctx.Err() != nil {
			return
		}

		resSummary := inspectBatchResults(data)
		if resSummary.UserInterrupted {
			// The user physically moved the mouse or pressed a key while the
			// batch was executing: yield control immediately instead of
			// fighting the user.
			s.sendLabel("Paused (user took control)")
			if !stopSent {
				_, _, _ = s.sendActions([]map[string]any{{"type": "stop"}})
				stopSent = true
			}
			return
		}

		// Give macOS a short moment to render the UI result of the click/key
		// (or display switch on stale_context) before capturing the next PLI
		// frame. Skipped in unit tests where SessionOpenDelay < 0.
		if s.cfg.SessionOpenDelay >= 0 {
			settle := postActionSettleDuration(actions)
			if resSummary.SkippedStale > 0 && settle < postActionSettleFast {
				settle = postActionSettleFast
			}
			if settle > 0 {
				timer := time.NewTimer(settle)
				select {
				case <-timer.C:
				case <-ctx.Done():
					timer.Stop()
					return
				}
			}
		}

		var nextMsg strings.Builder
		if len(data) == 0 {
			_ = complete
			nextMsg.WriteString("batch_result: timed out waiting for results; continue or stop.")
		} else if len(resSummary.Failed) == 0 && resSummary.SkippedStale == 0 && resSummary.Succeeded > 0 {
			// Compact 1-line summary keeps multi-step prompts lean and fast
			// (avoids 1,500 chars of verbose UUIDs/timestamps per step).
			fmt.Fprintf(&nextMsg, "batch_result: all %d command(s) succeeded.", resSummary.Succeeded)
		} else {
			nextMsg.WriteString("computer.command.results: ")
			nextMsg.WriteString(summarizeResults(data))
		}
		if len(resSummary.Failed) > 0 {
			fmt.Fprintf(&nextMsg, "\nFAILED command(s): %s. Ensure click/move coordinates stay inside the main view or a clickable display thumbnail (never black padding).", strings.Join(resSummary.Failed, ", "))
		}
		if resSummary.SkippedStale > 0 {
			fmt.Fprintf(&nextMsg, "\nNote: %d trailing command(s) were skipped with stale_context because the screen/active display changed — inspect the updated screenshot and geometry.", resSummary.SkippedStale)
		}
		if droppedActions > 0 {
			fmt.Fprintf(&nextMsg, "\nWARNING: %d action(s) in your last JSON had unrecognized fields and were dropped; use exact JSON action shapes from the system prompt.", droppedActions)
		}
		if dupLaunchApp != "" {
			fmt.Fprintf(&nextMsg, "\nNOTE: %q was already launched via Spotlight earlier. Do NOT launch %q via Spotlight again — check the top-left menu bar or click the display thumbnail (T1/T2) where it opened.", dupLaunchApp, dupLaunchApp)
		}
		history = append(history, chatMessage{
			Role:    "user",
			Content: nextMsg.String(),
		})
	}

	if !stopSent && ctx.Err() == nil {
		_, _, _ = s.sendActions([]map[string]any{{"type": "stop"}})
	}
}
