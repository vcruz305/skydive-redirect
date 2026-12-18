package rtc

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"strings"
)

// jpegSOI / jpegEOI are the JPEG start-of-image and end-of-image markers.
var (
	jpegSOI = []byte{0xFF, 0xD8}
	jpegEOI = []byte{0xFF, 0xD9}
)

// ResolveFFmpegPath returns the ffmpeg binary to use. When ffmpegPath is empty
// it checks $PATH, then standard Homebrew locations (/opt/homebrew/bin/ffmpeg,
// /usr/local/bin/ffmpeg). Returns "" if no binary is found.
func ResolveFFmpegPath(ffmpegPath string) string {
	return resolveFFmpegPath(ffmpegPath)
}

func resolveFFmpegPath(ffmpegPath string) string {
	if ffmpegPath != "" {
		if strings.ContainsRune(ffmpegPath, os.PathSeparator) {
			if st, err := os.Stat(ffmpegPath); err == nil && !st.IsDir() {
				return ffmpegPath
			}
			return ffmpegPath // let exec surface the real error
		}
		if p, err := exec.LookPath(ffmpegPath); err == nil {
			return p
		}
		return ffmpegPath
	}
	if p, err := exec.LookPath("ffmpeg"); err == nil {
		return p
	}
	for _, candidate := range []string{"/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"} {
		if st, err := os.Stat(candidate); err == nil && !st.IsDir() {
			return candidate
		}
	}
	return ""
}

// DecodeH264ToJPEG converts an Annex-B H.264 bitstream (typically SPS/PPS + IDR)
// into a single JPEG frame by piping the bitstream through ffmpeg.
//
// ffmpegPath == "" auto-detects the Hermes ffmpeg build, then $PATH.
func DecodeH264ToJPEG(ctx context.Context, ffmpegPath string, annexB []byte) ([]byte, error) {
	if len(annexB) == 0 {
		return nil, errors.New("rtc: empty annex-b bitstream")
	}

	path := resolveFFmpegPath(ffmpegPath)
	if path == "" {
		return nil, errors.New("rtc: ffmpeg binary not found (set Config.FFmpegPath)")
	}

	args := []string{
		"-hide_banner",
		"-loglevel", "error",
		"-f", "h264",
		"-i", "pipe:0",
		"-frames:v", "1",
		"-f", "image2",
		"-vcodec", "mjpeg",
		"-q:v", "4",
		"pipe:1",
	}

	cmd := exec.CommandContext(ctx, path, args...) //nolint:gosec // path is operator-configured
	cmd.Stdin = bytes.NewReader(annexB)

	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(stderr.String())
		if msg == "" {
			msg = err.Error()
		}
		return nil, fmt.Errorf("rtc: ffmpeg h264->jpeg failed: %s", msg)
	}

	out := stdout.Bytes()
	if !bytes.HasPrefix(out, jpegSOI) {
		return nil, errors.New("rtc: ffmpeg output is not a JPEG (missing SOI marker)")
	}
	if len(out) < len(jpegSOI)+len(jpegEOI) || !bytes.HasSuffix(out, jpegEOI) {
		return nil, errors.New("rtc: ffmpeg produced a truncated JPEG (missing EOI marker)")
	}

	return out, nil
}

// DecodeLastH264FrameToJPEG decodes a multi-frame Annex-B GOP (SPS/PPS + IDR +
// subsequent delta frames) and returns the LAST decoded JPEG frame. Used as a
// fallback when a sender does not answer an on-demand RTCP PLI quickly enough
// so the VLM still sees the current desktop rather than an old keyframe.
func DecodeLastH264FrameToJPEG(ctx context.Context, ffmpegPath string, annexBGOP []byte) ([]byte, error) {
	if len(annexBGOP) == 0 {
		return nil, errors.New("rtc: empty annex-b bitstream")
	}

	path := resolveFFmpegPath(ffmpegPath)
	if path == "" {
		return nil, errors.New("rtc: ffmpeg binary not found (set Config.FFmpegPath)")
	}

	args := []string{
		"-hide_banner",
		"-loglevel", "error",
		"-f", "h264",
		"-i", "pipe:0",
		"-f", "image2pipe",
		"-vcodec", "mjpeg",
		"-q:v", "4",
		"pipe:1",
	}

	cmd := exec.CommandContext(ctx, path, args...) //nolint:gosec // path is operator-configured
	cmd.Stdin = bytes.NewReader(annexBGOP)

	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(stderr.String())
		if msg == "" {
			msg = err.Error()
		}
		return nil, fmt.Errorf("rtc: ffmpeg h264 GOP->jpeg failed: %s", msg)
	}

	raw := stdout.Bytes()
	last := extractLastJPEG(raw)
	if len(last) == 0 {
		return nil, errors.New("rtc: ffmpeg GOP output contained no valid JPEG frame")
	}
	return last, nil
}

// extractLastJPEG locates the final complete SOI..EOI JPEG image inside a
// concatenated image2pipe/mjpeg stream.
func extractLastJPEG(stream []byte) []byte {
	end := bytes.LastIndex(stream, jpegEOI)
	if end < 0 {
		return nil
	}
	end += len(jpegEOI)
	// Walk backwards from end to find the matching SOI for the final JPEG.
	// Concatenated MJPEG frames always start immediately at offset 0 or right
	// after the previous frame's EOI (0xFF 0xD9 0xFF 0xD8).
	boundary := []byte{0xFF, 0xD9, 0xFF, 0xD8}
	if prev := bytes.LastIndex(stream[:end-len(jpegEOI)], boundary); prev >= 0 {
		return append([]byte(nil), stream[prev+len(jpegEOI):end]...)
	}
	start := bytes.Index(stream[:end], jpegSOI)
	if start < 0 || end-start < len(jpegSOI)+len(jpegEOI) {
		return nil
	}
	return append([]byte(nil), stream[start:end]...)
}
