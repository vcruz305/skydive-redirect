# skydive-redirect

Redirect **Skydive.app** (`com.openai.sky.dive`) on macOS to **any local or custom OpenAI-compatible vision-language model** — without modifying or patching `Skydive.app` — while keeping `https://chatgpt.com` working normally in your web browser at the same time.

```
Skydive.app ──HTTPS/WebRTC (loopback)──▶ skydive-redirect ──/v1/chat/completions──▶ local/custom VLM
                                                │                                  (llama.cpp, LM Studio,
Chrome / Safari ──https://chatgpt.com──────────▶│                                   Ollama, vLLM, OpenRouter...)
                                                └──direct DNS reverse proxy──────▶ real chatgpt.com
```

## Features

- **Zero binary patching** of `Skydive.app` — terminates the HTTPS companion endpoints and negotiates a local WebRTC peer (`H.264` screen video, `Opus` mic audio, and the `SkydiveEvents/1` DataChannel) cleanly over loopback.
- **Browser coexistence (`chatgpt.com` keeps working)** — built-in selective reverse proxy forwards non-Skydive browser requests for `chatgpt.com` and `ab.chatgpt.com` straight to the real upstream servers via direct UDP DNS (bypassing `/etc/hosts`), with HTTP/2, SSE streaming, WebSocket upgrades, and IPv4+IPv6 loopback binding.
- **Native `[0, 1000]` normalized coordinates + 2× crop-and-zoom** — speaks the normalized `0..1000` coordinate space native to modern desktop/GUI VLMs (Qwen3/3.5-VL, NorthCUA, UI-Venus, Duvo) and supports bridge-side `zoom` crops for tiny icons and buttons.
- **Multi-monitor awareness** — dynamically detects active display resolution & clickable thumbnail rects (`T1`/`T2`/`T3`) on every step, and reads visible macOS window-to-display placement via CoreGraphics (`CGWindowListCopyWindowInfo`, read-only) so the model knows which display each open app lives on.
- **Optional voice input (mic → STT)** — segments incoming 48 kHz stereo Opus audio with adaptive energy VAD (including loud background/music dropoff endpointing) and posts Ogg Opus to any OpenAI-compatible `/v1/audio/transcriptions` server (`whisper.cpp`, `mlx-whisper`, Moonshine, etc.).
- **Single self-contained CLI** — `enable`, `disable`, `run`, `doctor`, and `audit` subcommands in one macOS binary, with fully reversible `/etc/hosts` and System Keychain management.

## Requirements

- **macOS** (Apple Silicon or Intel) with **Skydive.app** installed.
- **`ffmpeg`** for H.264 keyframe → JPEG decoding (`brew install ffmpeg`).
- An **OpenAI-compatible multimodal VLM endpoint** (local or remote), such as `llama.cpp` (`llama-server`), LM Studio, Ollama, vLLM, or OpenRouter.
- *(To build from source)* Go 1.27+ and Xcode Command Line Tools (`cgo` links macOS `CoreGraphics`).

## Install

### Option 1: Prebuilt macOS binary (recommended)

```bash
curl -fsSL https://raw.githubusercontent.com/vcruz305/skydive-redirect/main/install.sh | bash
```

Downloads the latest `darwin/arm64` or `darwin/amd64` release archive, verifies its SHA-256 checksum, and installs `skydive-redirect` into `/usr/local/bin`.

### Option 2: Build from source

```bash
git clone https://github.com/vcruz305/skydive-redirect.git
cd skydive-redirect
make build
sudo make install   # optional: installs to /usr/local/bin/skydive-redirect
```

## Quickstart

### 1. Start a local desktop-capable VLM (example: `NorthCUA-Mini` via `llama.cpp`)

Any OpenAI-compatible vision model works. For strong local macOS computer-use accuracy on Apple Silicon, [`beipo-ai/NorthCUA-Mini`](https://huggingface.co/beipo-ai/NorthCUA-Mini) (35B total / 3B active MoE) runs natively on Metal via `llama.cpp`:

```bash
brew install llama.cpp ffmpeg

llama-server \
  -hf bartowski/beipo-ai_NorthCUA-Mini-GGUF:Q4_K_M \
  --host 127.0.0.1 --port 8890 \
  --ctx-size 32768 --flash-attn on --reasoning off
```

*(You can also point `--openai-base-url` at LM Studio `http://127.0.0.1:1234/v1`, Ollama `http://127.0.0.1:11434/v1`, vLLM, or any remote OpenAI-compatible API with `--openai-api-key`.)*

### 2. Enable local routing (one-time, reversible)

```bash
sudo skydive-redirect enable
```

This generates a local Root CA + SAN leaf cert under `~/.skydive-redirect/certs/`, trusts the Root CA in `/Library/Keychains/System.keychain`, backs up `/etc/hosts`, adds a managed `# BEGIN/END SKYDIVE-REDIRECT` block for `chatgpt.com` and `ab.chatgpt.com`, and flushes the macOS DNS cache.

### 3. Verify your environment

```bash
skydive-redirect doctor --openai-base-url http://127.0.0.1:8890/v1
```

### 4. Start `skydive-redirect`

```bash
sudo skydive-redirect run \
  --openai-base-url http://127.0.0.1:8890/v1 \
  --trace-jsonl /tmp/skydive-redirect.jsonl
```

Launch **Skydive.app** and start a session. Your web browser can keep using `https://chatgpt.com` at the same time.

### 5. Inspect the audit log (optional)

```bash
skydive-redirect audit /tmp/skydive-redirect.jsonl
```

### 6. Disable & cleanly revert everything

```bash
sudo skydive-redirect disable
```

Removes the `/etc/hosts` block, removes the local CA from the System Keychain trust store, and flushes DNS.

## Optional: Voice Input (STT)

If you run a local OpenAI-compatible speech-to-text server (for example `whisper.cpp`, `mlx-whisper`, or Moonshine on `http://127.0.0.1:8999/v1`), pass `--stt-base-url`:

```bash
sudo skydive-redirect run \
  --openai-base-url http://127.0.0.1:8890/v1 \
  --stt-base-url http://127.0.0.1:8999/v1 \
  --stt-model whisper-1 \
  --trace-jsonl /tmp/skydive-redirect.jsonl
```

## CLI Flags (`skydive-redirect run`)

| Flag | Default | Description |
|---|---|---|
| `--listen` | `127.0.0.1:443` | HTTPS listen address (also binds `[::1]:<port>` when listening on `127.0.0.1`). |
| `--cert-dir` | `~/.skydive-redirect/certs` | Directory for the generated local Root CA and leaf certificate. |
| `--openai-base-url` | `http://127.0.0.1:8890/v1` | OpenAI-compatible base URL (`$OPENAI_BASE_URL`). |
| `--openai-api-key` | `skydive-redirect` | Bearer key sent to your model endpoint (`$OPENAI_API_KEY`, never logged). |
| `--model` | `""` (auto-detect) | Model ID (`$OPENAI_MODEL`); empty selects the first entry from `GET /models`. |
| `--vision-mode` | `auto` | `auto` (attach screenshots, fall back to text on 400/422), `on`, or `off`. |
| `--vision-max-width` | `832` | Max width in px for full-screen vision frames (`0` = native; `zoom` always crops full-res). |
| `--coord-space` | `normalized_1000` | Model coordinate space: `normalized_1000` (`0..1000`) or `pixels`. |
| `--vision-grid` | `false` | Opt-in 100 px coordinate grid overlay (only used in `pixels` mode). |
| `--reasoning-effort` | `off` | `reasoning_effort` field sent to LLM (`off` auto-maps to `none` for `llama.cpp`; `""` omits). |
| `--max-steps` | `12` | Maximum agent steps per user prompt. |
| `--stt-base-url` | `""` (disabled) | Optional OpenAI-compatible `/v1/audio/transcriptions` base URL (`$STT_BASE_URL`). |
| `--stt-api-key` | `""` | Optional Bearer key for the STT server (`$STT_API_KEY`). |
| `--stt-model` | `whisper-1` | Model name sent to `/v1/audio/transcriptions` (`$STT_MODEL`). |
| `--vad-threshold` | `42` | Voice speech-onset threshold in `-dBov` (lower = louder speech required). |
| `--proxy-upstream` | `true` | Proxy browser traffic for `chatgpt.com`/`ab.chatgpt.com` to real upstream. |
| `--ffmpeg` | auto-detect | Explicit path to `ffmpeg` binary. |
| `--trace-jsonl` | `""` | Append structured JSONL audit & wire trace records to this file. |
| `--mock-actions` | `false` | Deterministic no-LLM test mode (verifies WebRTC + command loop). |
| `--extra-gate` | — | Extra Statsig feature gate name to enable (repeatable / comma-separated). |

## Troubleshooting

- **Run `skydive-redirect doctor` first** — it checks `ffmpeg`, CA trust, `/etc/hosts`, macOS window visibility, and `/models` reachability in one shot.
- **Inspect what the model saw and clicked** — pass `--trace-jsonl /tmp/skydive-redirect.jsonl`, then run `skydive-redirect audit /tmp/skydive-redirect.jsonl`.
- **Port 443 already in use** — check `sudo lsof -i :443` and stop any conflicting listener.
- **No screenshots reaching the model** — confirm `ffmpeg` is installed (`brew install ffmpeg`) and macOS Screen Recording permission is granted to Skydive.app.
- **Offline / isolated mode** — pass `--proxy-upstream=false` if you do not want browser traffic proxied to `chatgpt.com`.

## Security & Privacy Notes

- Local certificates (`ca.key` / `leaf.key`) are generated locally on your machine with `0600` permissions and never leave disk.
- The built-in reverse proxy strictly allowlists `chatgpt.com` and `ab.chatgpt.com` only (never an open proxy) and never logs cookies, `Authorization` headers, or browser request/response bodies.
- Trace files (`--trace-jsonl`) omit ICE credentials, DTLS fingerprints, and `Authorization` headers.

## License

MIT — see [LICENSE](LICENSE).
