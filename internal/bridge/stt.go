package bridge

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"strings"
	"time"
	"unicode"
)

const (
	defaultSTTModel = "whisper-1"
	sttTimeout      = 30 * time.Second
	maxSTTBodyBytes = 1 << 20 // 1 MiB response cap
)

// sttClient calls an OpenAI-compatible POST /v1/audio/transcriptions endpoint
// (e.g. whisper.cpp, mlx-whisper, moonshine, or OpenAI Whisper).
type sttClient struct {
	baseURL string
	apiKey  string
	model   string
	http    *http.Client
}

func newSTTClient(baseURL, apiKey, model string) *sttClient {
	base := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if base == "" {
		return nil
	}
	if strings.TrimSpace(model) == "" {
		model = defaultSTTModel
	}
	return &sttClient{
		baseURL: base,
		apiKey:  strings.TrimSpace(apiKey),
		model:   strings.TrimSpace(model),
		http:    &http.Client{Timeout: sttTimeout},
	}
}

func (c *sttClient) transcriptionsURL() string {
	if strings.HasSuffix(c.baseURL, "/audio/transcriptions") {
		return c.baseURL
	}
	if strings.HasSuffix(c.baseURL, "/v1") {
		return c.baseURL + "/audio/transcriptions"
	}
	return c.baseURL + "/v1/audio/transcriptions"
}

// Transcribe uploads audioBytes (e.g. Ogg Opus) as multipart/form-data and
// returns the cleaned transcript text.
func (c *sttClient) Transcribe(ctx context.Context, audioBytes []byte, filename string) (string, error) {
	if len(audioBytes) == 0 {
		return "", errors.New("stt: empty audio payload")
	}
	if strings.TrimSpace(filename) == "" {
		filename = "utterance.ogg"
	}

	var body bytes.Buffer
	mw := multipart.NewWriter(&body)

	hdr := make(textproto.MIMEHeader)
	hdr.Set("Content-Disposition", fmt.Sprintf(`form-data; name="file"; filename=%q`, filename))
	hdr.Set("Content-Type", "audio/ogg")
	part, err := mw.CreatePart(hdr)
	if err != nil {
		return "", fmt.Errorf("stt: create multipart file part: %w", err)
	}
	if _, err := part.Write(audioBytes); err != nil {
		return "", fmt.Errorf("stt: write audio part: %w", err)
	}
	if err := mw.WriteField("model", c.model); err != nil {
		return "", fmt.Errorf("stt: write model field: %w", err)
	}
	if err := mw.WriteField("response_format", "json"); err != nil {
		return "", fmt.Errorf("stt: write response_format field: %w", err)
	}
	if err := mw.Close(); err != nil {
		return "", fmt.Errorf("stt: close multipart writer: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.transcriptionsURL(), &body)
	if err != nil {
		return "", fmt.Errorf("stt: build request: %w", err)
	}
	req.Header.Set("Content-Type", mw.FormDataContentType())
	if c.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.apiKey)
	}

	resp, err := c.http.Do(req)
	if err != nil {
		return "", fmt.Errorf("stt: request failed: %w", err)
	}
	defer resp.Body.Close()

	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxSTTBodyBytes))
	if err != nil {
		return "", fmt.Errorf("stt: read response: %w", err)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		msg := strings.TrimSpace(string(raw))
		if len(msg) > 300 {
			msg = msg[:300]
		}
		return "", fmt.Errorf("stt: HTTP %d: %s", resp.StatusCode, msg)
	}

	var parsed struct {
		Text string `json:"text"`
	}
	if err := json.Unmarshal(raw, &parsed); err == nil {
		return cleanTranscript(parsed.Text), nil
	}
	// Accept plain-text STT servers gracefully.
	return cleanTranscript(string(raw)), nil
}

// cleanTranscript trims noise/whitespace and rejects empty or punctuation-only
// artifacts so background clicks never trigger an agent turn.
func cleanTranscript(raw string) string {
	s := strings.Join(strings.Fields(strings.TrimSpace(raw)), " ")
	if s == "" {
		return ""
	}
	for _, r := range s {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			return s
		}
	}
	return ""
}
