// Command skydive-redirect runs a local HTTPS + WebRTC backend bridge for
// Skydive.app on macOS, redirecting sessions to any OpenAI-compatible VLM/LLM
// while transparently proxying browser traffic to chatgpt.com.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"

	"github.com/vcruz305/skydive-redirect/internal/bridge"
	"github.com/vcruz305/skydive-redirect/internal/certs"
	"github.com/vcruz305/skydive-redirect/internal/rtc"
	"github.com/vcruz305/skydive-redirect/internal/server"
)

// Overridden at build time via -ldflags.
var (
	version   = "dev"
	commit    = "none"
	buildDate = "unknown"
)

const (
	defaultListenAddr     = "127.0.0.1:443"
	defaultCertDir        = "~/.skydive-redirect/certs"
	defaultOpenAIBaseURL  = "http://127.0.0.1:8890/v1"
	defaultOpenAIAPIKey   = "skydive-redirect"
	defaultSTTModel       = "whisper-1"
	defaultMaxSteps       = 12
	defaultVisionModeName = "auto"
	defaultTracePath      = "/tmp/skydive-redirect.jsonl"
)

type multiStringFlag []string

func (m *multiStringFlag) String() string { return strings.Join(*m, ",") }

func (m *multiStringFlag) Set(val string) error {
	for _, part := range strings.Split(val, ",") {
		if trimmed := strings.TrimSpace(part); trimmed != "" {
			*m = append(*m, trimmed)
		}
	}
	return nil
}

func main() {
	log.SetFlags(log.LstdFlags | log.Lmicroseconds)
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintf(os.Stderr, "skydive-redirect: %v\n", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	if len(args) > 0 {
		switch args[0] {
		case "run", "serve":
			return runServer(args[1:])
		case "enable":
			return runEnable(args[1:])
		case "disable":
			return runDisable(args[1:])
		case "doctor":
			return runDoctor(args[1:])
		case "audit":
			return runAudit(args[1:])
		case "version", "-v", "--version":
			fmt.Printf("skydive-redirect %s (commit %s, built %s, %s/%s)\n",
				version, commit, buildDate, runtime.GOOS, runtime.GOARCH)
			return nil
		case "help", "-h", "--help":
			printTopUsage()
			return nil
		}
		if !strings.HasPrefix(args[0], "-") {
			printTopUsage()
			return fmt.Errorf("unknown subcommand %q", args[0])
		}
	}
	// Backwards-compatible default: invoking with flags runs the server.
	return runServer(args)
}

func printTopUsage() {
	fmt.Fprintf(os.Stderr, `skydive-redirect %s — point Skydive.app at any local/custom OpenAI-compatible VLM

Usage:
  skydive-redirect <command> [flags]

Commands:
  enable     Trust local Root CA and route chatgpt.com/ab.chatgpt.com to loopback (needs sudo)
  disable    Restore /etc/hosts, remove CA trust, and flush macOS DNS cache (needs sudo)
  run        Start the HTTPS + WebRTC bridge server (default when invoked with flags)
  doctor     Verify ffmpeg, CA trust, routing, LLM endpoint, and optional STT server
  audit      Pretty-print a JSONL trace file (default: %s)
  version    Print version and build metadata

Quickstart:
  1. sudo skydive-redirect enable
  2. sudo skydive-redirect run --openai-base-url http://127.0.0.1:8890/v1
  3. Launch Skydive.app (chatgpt.com continues working in your browser at the same time)
  4. sudo skydive-redirect disable   # revert everything cleanly

Run 'skydive-redirect <command> --help' for command flags.
`, version, defaultTracePath)
}

func runServer(args []string) error {
	fs := flag.NewFlagSet("skydive-redirect run", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)

	listenAddr := fs.String("listen", defaultListenAddr, "HTTPS listen address")
	certDir := fs.String("cert-dir", defaultCertDir, "directory holding the local Root CA + leaf cert (~ expanded)")
	openaiBaseURL := fs.String("openai-base-url", envOr("OPENAI_BASE_URL", defaultOpenAIBaseURL), "OpenAI-compatible base URL ending in /v1 (env OPENAI_BASE_URL)")
	openaiAPIKey := fs.String("openai-api-key", envOr("OPENAI_API_KEY", defaultOpenAIAPIKey), "API key sent to your model endpoint (env OPENAI_API_KEY)")
	sttBaseURL := fs.String("stt-base-url", envOr("STT_BASE_URL", ""), "optional OpenAI-compatible STT base URL for voice input (env STT_BASE_URL)")
	sttAPIKey := fs.String("stt-api-key", envOr("STT_API_KEY", ""), "API key sent to the STT endpoint (env STT_API_KEY)")
	sttModel := fs.String("stt-model", envOr("STT_MODEL", defaultSTTModel), "model name sent to /v1/audio/transcriptions (env STT_MODEL)")
	vadThreshold := fs.Int("vad-threshold", 42, "voice speech-onset threshold in -dBov (lower = louder required, e.g. 38-46)")
	model := fs.String("model", envOr("OPENAI_MODEL", ""), "model id; empty auto-detects the first model from GET /models (env OPENAI_MODEL)")
	visionMode := fs.String("vision-mode", defaultVisionModeName, "vision mode: auto|on|off")
	visionGrid := fs.Bool("vision-grid", false, "opt-in: overlay 100px pixel coordinate grid on frames sent to VLM")
	visionMaxWidth := fs.Int("vision-max-width", 832, "max width in px for full-screen vision JPEGs (0 = native; 832 speeds up local ViTs ~2.4x while zoom stays full-res)")
	reasoningEffort := fs.String("reasoning-effort", "off", "reasoning_effort sent to LLM endpoint (off|none|low|high; empty omits field; auto-maps off->none for llama.cpp)")
	coordSpace := fs.String("coord-space", string(bridge.CoordNormalized1000), "model coordinate space: normalized_1000|pixels")
	mockActions := fs.Bool("mock-actions", false, "deterministic test mode: emit canned actions without calling the LLM")
	maxSteps := fs.Int("max-steps", defaultMaxSteps, "max agent turns per user prompt")
	ffmpegPath := fs.String("ffmpeg", "", "ffmpeg binary for H.264 -> JPEG decoding (default: auto-detect)")
	traceJSONL := fs.String("trace-jsonl", "", "append wire + audit trace events to this JSONL file")
	proxyUpstream := fs.Bool("proxy-upstream", true, "proxy non-Skydive browser traffic for chatgpt.com/ab.chatgpt.com to real upstream")
	printCertPath := fs.Bool("print-cert-path", false, "ensure the local CA, print its certificate path, and exit")

	var extraGates multiStringFlag
	fs.Var(&extraGates, "extra-gate", "additional Statsig feature gate to force true (repeatable or comma-separated)")

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() > 0 {
		return fmt.Errorf("unexpected positional arguments: %s", strings.Join(fs.Args(), " "))
	}

	resolvedCertDir, err := expandUserHome(*certDir)
	if err != nil {
		return fmt.Errorf("resolve --cert-dir: %w", err)
	}
	bundle, err := certs.Ensure(resolvedCertDir, nil)
	if err != nil {
		return fmt.Errorf("ensure local certificates: %w", err)
	}
	chownDirForSudoUser(resolvedCertDir)
	if *printCertPath {
		fmt.Println(bundle.CACertPath)
		return nil
	}

	mode, err := parseVisionMode(*visionMode)
	if err != nil {
		return err
	}
	cSpace, err := parseCoordSpace(*coordSpace)
	if err != nil {
		return err
	}

	cfg := server.Config{
		ListenAddr: *listenAddr,
		TLSConfig:  bundle.TLSConfig,
		RTCConfig: rtc.Config{
			FFmpegPath:         strings.TrimSpace(*ffmpegPath),
			IncludeLoopbackICE: true,
			AudioVAD: rtc.AudioVADConfig{
				SpeechThresholdDBov: uint8(clampInt(*vadThreshold, 10, 80)),
			},
		},
		BridgeConfig: bridge.Config{
			OpenAIBaseURL:   strings.TrimSpace(*openaiBaseURL),
			OpenAIAPIKey:    *openaiAPIKey,
			Model:           strings.TrimSpace(*model),
			VisionMode:      mode,
			VisionGrid:      *visionGrid,
			VisionMaxWidth:  *visionMaxWidth,
			ReasoningEffort: strings.TrimSpace(*reasoningEffort),
			CoordSpace:      cSpace,
			MockActions:     *mockActions,
			MaxSteps:        *maxSteps,
			STTBaseURL:      strings.TrimSpace(*sttBaseURL),
			STTAPIKey:       *sttAPIKey,
			STTModel:        strings.TrimSpace(*sttModel),
		},
		ExtraGates:    append([]string(nil), extraGates...),
		TracePath:     strings.TrimSpace(*traceJSONL),
		ProxyUpstream: *proxyUpstream,
	}

	srv, err := server.New(cfg)
	if err != nil {
		return err
	}
	defer srv.Close()

	printBanner(cfg, bundle, extraGates)

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	if err := srv.ListenAndServe(ctx); err != nil {
		if ctx.Err() != nil {
			log.Printf("skydive-redirect: shutdown complete")
			return nil
		}
		return err
	}
	log.Printf("skydive-redirect: shutdown complete")
	return nil
}

func printBanner(cfg server.Config, bundle *certs.Bundle, gates []string) {
	fmt.Printf("skydive-redirect %s\n", version)
	fmt.Printf("  listen        : https://%s\n", cfg.ListenAddr)
	fmt.Printf("  ca cert       : %s\n", bundle.CACertPath)
	fmt.Printf("  openai base   : %s\n", cfg.BridgeConfig.OpenAIBaseURL)
	model := cfg.BridgeConfig.Model
	if model == "" {
		model = "(auto-detect from /models)"
	}
	fmt.Printf("  model         : %s\n", model)
	fmt.Printf("  vision        : %s (max_w=%d, coords=%s, crop-zoom=on, reasoning=%s)\n",
		cfg.BridgeConfig.VisionMode, cfg.BridgeConfig.VisionMaxWidth, cfg.BridgeConfig.CoordSpace, cfg.BridgeConfig.ReasoningEffort)
	if stt := cfg.BridgeConfig.STTBaseURL; stt != "" {
		fmt.Printf("  voice STT     : %s (model=%s)\n", stt, cfg.BridgeConfig.STTModel)
	} else {
		fmt.Printf("  voice STT     : disabled (pass --stt-base-url to enable mic voice commands)\n")
	}
	fmt.Printf("  mock actions  : %t\n", cfg.BridgeConfig.MockActions)
	if cfg.ProxyUpstream {
		fmt.Printf("  browser proxy : enabled (chatgpt.com, ab.chatgpt.com -> real upstream)\n")
	} else {
		fmt.Printf("  browser proxy : disabled\n")
	}
	if len(gates) > 0 {
		fmt.Printf("  extra gates   : %d\n", len(gates))
	}
	if cfg.TracePath != "" {
		fmt.Printf("  audit trace   : %s\n", cfg.TracePath)
	}
	fmt.Printf("  healthz       : https://%s/healthz\n", cfg.ListenAddr)
}

func parseVisionMode(raw string) (bridge.VisionMode, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", "auto":
		return bridge.VisionAuto, nil
	case "on":
		return bridge.VisionOn, nil
	case "off":
		return bridge.VisionOff, nil
	default:
		return "", fmt.Errorf("invalid --vision-mode %q (want auto|on|off)", raw)
	}
}

func parseCoordSpace(raw string) (bridge.CoordSpace, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", "normalized_1000", "norm1000", "1000":
		return bridge.CoordNormalized1000, nil
	case "pixels", "px":
		return bridge.CoordPixels, nil
	default:
		return "", fmt.Errorf("invalid --coord-space %q (want normalized_1000|pixels)", raw)
	}
}

func expandUserHome(path string) (string, error) {
	path = strings.TrimSpace(path)
	if path == "" {
		return "", errors.New("empty path")
	}
	if path == "~" || strings.HasPrefix(path, "~/") {
		home := realUserHome()
		if home == "" {
			var err error
			home, err = os.UserHomeDir()
			if err != nil {
				return "", err
			}
		}
		if path == "~" {
			return home, nil
		}
		return filepath.Join(home, path[2:]), nil
	}
	return path, nil
}

func envOr(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
