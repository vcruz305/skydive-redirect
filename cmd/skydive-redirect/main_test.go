package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestStripManagedHostsBlocks(t *testing.T) {
	input := strings.Join([]string{
		"127.0.0.1 localhost",
		beginMarker,
		"127.0.0.1 chatgpt.com ab.chatgpt.com",
		"::1 chatgpt.com ab.chatgpt.com",
		endMarker,
		"255.255.255.255 broadcasthost",
		legacyBeginMark,
		"127.0.0.1 chatgpt.com",
		legacyEndMark,
		"",
	}, "\n")

	cleaned, err := stripManagedHostsBlocks(input)
	if err != nil {
		t.Fatalf("stripManagedHostsBlocks: %v", err)
	}
	if strings.Contains(cleaned, "chatgpt.com") || strings.Contains(cleaned, "SKYDIVE") {
		t.Fatalf("managed blocks were not fully stripped:\n%s", cleaned)
	}
	if !strings.Contains(cleaned, "127.0.0.1 localhost") || !strings.Contains(cleaned, "broadcasthost") {
		t.Fatalf("unrelated hosts entries lost:\n%s", cleaned)
	}

	// Unterminated block must error instead of corrupting /etc/hosts.
	if _, err := stripManagedHostsBlocks("127.0.0.1 localhost\n" + beginMarker + "\n127.0.0.1 chatgpt.com\n"); err == nil {
		t.Fatal("expected error for unterminated managed block")
	}
}

func TestParseCoordSpaceAndVisionMode(t *testing.T) {
	if s, err := parseCoordSpace("normalized_1000"); err != nil || s != "normalized_1000" {
		t.Fatalf("parseCoordSpace normalized_1000: %q %v", s, err)
	}
	if s, err := parseCoordSpace("pixels"); err != nil || s != "pixels" {
		t.Fatalf("parseCoordSpace pixels: %q %v", s, err)
	}
	if _, err := parseCoordSpace("bogus"); err == nil {
		t.Fatal("expected error for invalid coord space")
	}
	if m, err := parseVisionMode("auto"); err != nil || m != "auto" {
		t.Fatalf("parseVisionMode auto: %q %v", m, err)
	}
	if _, err := parseVisionMode("bogus"); err == nil {
		t.Fatal("expected error for invalid vision mode")
	}
}

func TestRunAuditReadsSampleTrace(t *testing.T) {
	dir := t.TempDir()
	traceFile := filepath.Join(dir, "trace.jsonl")
	sample := strings.Join([]string{
		`{"ts":"2026-12-16T12:00:00.123Z","dir":"meta","event":{"type":"voice_transcript","stt_ms":95,"text":"Open Spotify and press play."}}`,
		`{"ts":"2026-12-16T12:00:01.000Z","dir":"meta","event":{"type":"llm_step","step":0,"llm_ms":720,"active_display":1,"frontmost_app":"Spotify","frame_diff_area":0,"done":false,"parse_fallback":false,"label":"Pressing play","raw_actions":[{"type":"press","key":"space"}]}}`,
		`{"ts":"2026-12-16T12:00:01.050Z","dir":"out","event":{"type":"computer.commands","batch_seq":1,"updates":[{"command":{"type":"computer.press","key":"space"}}]}}`,
	}, "\n") + "\n"
	if err := os.WriteFile(traceFile, []byte(sample), 0o644); err != nil {
		t.Fatalf("write trace: %v", err)
	}
	if err := runAudit([]string{traceFile}); err != nil {
		t.Fatalf("runAudit: %v", err)
	}
}
