package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/vcruz305/skydive-redirect/internal/bridge"
	"github.com/vcruz305/skydive-redirect/internal/rtc"
)

func runDoctor(args []string) error {
	fs := flag.NewFlagSet("skydive-redirect doctor", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	certDir := fs.String("cert-dir", defaultCertDir, "local CA cert directory")
	openaiBaseURL := fs.String("openai-base-url", envOr("OPENAI_BASE_URL", defaultOpenAIBaseURL), "OpenAI-compatible base URL")
	sttBaseURL := fs.String("stt-base-url", envOr("STT_BASE_URL", ""), "optional STT base URL")
	ffmpegPath := fs.String("ffmpeg", "", "ffmpeg path override")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}

	fmt.Printf("skydive-redirect doctor (%s/%s)\n\n", runtime.GOOS, runtime.GOARCH)
	issues := 0

	ok := func(label, detail string) { fmt.Printf("  [OK]   %-18s %s\n", label, detail) }
	warn := func(label, detail string) { fmt.Printf("  [WARN] %-18s %s\n", label, detail) }
	fail := func(label, detail string) {
		issues++
		fmt.Printf("  [FAIL] %-18s %s\n", label, detail)
	}

	// 1. macOS + CoreGraphics window awareness
	if runtime.GOOS != "darwin" {
		warn("platform", "Skydive.app is macOS-only; running on "+runtime.GOOS)
	} else {
		wins := bridge.ListOSWindows()
		if len(wins) > 0 {
			ok("macOS windows", fmt.Sprintf("%d visible app windows (frontmost: %s)", len(wins), wins[0].Owner))
		} else {
			warn("macOS windows", "0 visible windows returned (OK in headless/SSH shells)")
		}
	}

	// 2. ffmpeg
	if ff := rtc.ResolveFFmpegPath(strings.TrimSpace(*ffmpegPath)); ff != "" {
		ver := ""
		if out, err := exec.Command(ff, "-version").Output(); err == nil {
			if nl := strings.IndexByte(string(out), '\n'); nl > 0 {
				ver = " (" + strings.TrimSpace(string(out[:nl])) + ")"
			}
		}
		ok("ffmpeg", ff+ver)
	} else {
		fail("ffmpeg", "not found in PATH or Homebrew — install via: brew install ffmpeg")
	}

	// 3. Local CA cert & System trust
	resolvedDir, err := expandUserHome(*certDir)
	if err == nil {
		caPath := filepath.Join(resolvedDir, "ca.crt")
		if _, err := os.Stat(caPath); err == nil {
			if runtime.GOOS == "darwin" {
				if err := exec.Command("security", "verify-cert", "-c", caPath).Run(); err == nil {
					ok("local CA", caPath+" (trusted)")
				} else {
					warn("local CA", caPath+" exists but may not be trusted yet — run: sudo skydive-redirect enable")
				}
			} else {
				ok("local CA", caPath)
			}
		} else {
			warn("local CA", "not generated yet — run: sudo skydive-redirect enable")
		}
	}

	// 4. /etc/hosts routing block
	if raw, err := os.ReadFile(hostsFilePath); err == nil {
		s := string(raw)
		switch {
		case strings.Contains(s, beginMarker):
			ok("local routing", "/etc/hosts has SKYDIVE-REDIRECT block")
		case strings.Contains(s, legacyBeginMark):
			warn("local routing", "/etc/hosts has legacy SKYDIVE-LOCAL-EMULATOR block — re-run: sudo skydive-redirect enable")
		default:
			warn("local routing", "not enabled — run: sudo skydive-redirect enable")
		}
	}

	// 5. LLM endpoint /models
	base := strings.TrimRight(strings.TrimSpace(*openaiBaseURL), "/")
	if base != "" {
		modelsURL := base + "/models"
		client := &http.Client{Timeout: 5 * time.Second}
		resp, err := client.Get(modelsURL)
		if err != nil {
			fail("LLM endpoint", fmt.Sprintf("%s unreachable (%v)", modelsURL, err))
		} else {
			var parsed struct {
				Data []struct {
					ID      string `json:"id"`
					OwnedBy string `json:"owned_by"`
				} `json:"data"`
			}
			_ = json.NewDecoder(resp.Body).Decode(&parsed)
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK && len(parsed.Data) > 0 {
				m := parsed.Data[0]
				note := fmt.Sprintf("%s -> model=%s", base, m.ID)
				if m.OwnedBy != "" {
					note += fmt.Sprintf(" (owned_by=%s)", m.OwnedBy)
				}
				ok("LLM endpoint", note)
			} else {
				fail("LLM endpoint", fmt.Sprintf("%s returned HTTP %d with %d models", modelsURL, resp.StatusCode, len(parsed.Data)))
			}
		}
	}

	// 6. Optional STT endpoint
	stt := strings.TrimRight(strings.TrimSpace(*sttBaseURL), "/")
	if stt == "" {
		ok("voice STT", "not configured (optional; pass --stt-base-url to enable mic voice commands)")
	} else {
		client := &http.Client{Timeout: 4 * time.Second}
		resp, err := client.Get(stt + "/models")
		if err != nil {
			warn("voice STT", fmt.Sprintf("%s unreachable (%v)", stt, err))
		} else {
			_ = resp.Body.Close()
			ok("voice STT", fmt.Sprintf("%s reachable (HTTP %d)", stt, resp.StatusCode))
		}
	}

	fmt.Println()
	if issues > 0 {
		return fmt.Errorf("%d check(s) failed", issues)
	}
	fmt.Println("All required checks passed.")
	return nil
}
