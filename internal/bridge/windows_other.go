//go:build !darwin

package bridge

// WindowInfo describes one on-screen application window in global desktop
// point coordinates (ordered front-to-back).
type WindowInfo struct {
	Owner  string
	X, Y   float64
	W, H   float64
	ZOrder int
}

// ListOSWindows is a no-op on non-macOS platforms.
func ListOSWindows() []WindowInfo {
	return nil
}
