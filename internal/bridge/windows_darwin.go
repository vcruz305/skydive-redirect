//go:build darwin

package bridge

/*
#cgo LDFLAGS: -framework CoreGraphics -framework CoreFoundation
#include <CoreGraphics/CoreGraphics.h>
#include <CoreFoundation/CoreFoundation.h>
#include <stdlib.h>

typedef struct {
	char owner[128];
	double x;
	double y;
	double w;
	double h;
	int layer;
} cgWinEntry;

static int fetchOnScreenWindows(cgWinEntry *out, int maxOut) {
	if (!out || maxOut <= 0) return 0;
	CFArrayRef list = CGWindowListCopyWindowInfo(
		kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements,
		kCGNullWindowID
	);
	if (!list) return 0;
	CFIndex n = CFArrayGetCount(list);
	int count = 0;
	for (CFIndex i = 0; i < n && count < maxOut; i++) {
		CFDictionaryRef d = (CFDictionaryRef)CFArrayGetValueAtIndex(list, i);
		if (!d) continue;

		int layer = -1;
		CFNumberRef layerRef = (CFNumberRef)CFDictionaryGetValue(d, kCGWindowLayer);
		if (layerRef) CFNumberGetValue(layerRef, kCFNumberIntType, &layer);
		if (layer != 0) continue; // normal application windows only

		CFDictionaryRef boundsRef = (CFDictionaryRef)CFDictionaryGetValue(d, kCGWindowBounds);
		CGRect rect = CGRectZero;
		if (!boundsRef || !CGRectMakeWithDictionaryRepresentation(boundsRef, &rect)) continue;
		if (rect.size.width < 80 || rect.size.height < 60) continue;

		CFStringRef ownerRef = (CFStringRef)CFDictionaryGetValue(d, kCGWindowOwnerName);
		if (!ownerRef) continue;
		char buf[128] = {0};
		if (!CFStringGetCString(ownerRef, buf, sizeof(buf), kCFStringEncodingUTF8)) continue;
		if (buf[0] == '\0') continue;

		cgWinEntry *e = &out[count++];
		for (int j = 0; j < 127; j++) {
			e->owner[j] = buf[j];
			if (buf[j] == '\0') break;
		}
		e->owner[127] = '\0';
		e->x = rect.origin.x;
		e->y = rect.origin.y;
		e->w = rect.size.width;
		e->h = rect.size.height;
		e->layer = layer;
	}
	CFRelease(list);
	return count;
}
*/
import "C"

import "strings"

// WindowInfo describes one on-screen macOS application window in global
// desktop point coordinates (ordered front-to-back by WindowServer Z-order).
type WindowInfo struct {
	Owner  string
	X, Y   float64
	W, H   float64
	ZOrder int
}

// ListOSWindows queries macOS CoreGraphics (read-only, ~1ms in-process, zero
// Automation/AppleScript prompts) for visible normal-layer application windows
// in front-to-back Z-order. Returns nil gracefully when no WindowServer is
// reachable.
func ListOSWindows() []WindowInfo {
	const maxEntries = 64
	var raw [maxEntries]C.cgWinEntry
	n := int(C.fetchOnScreenWindows(&raw[0], maxEntries))
	if n <= 0 {
		return nil
	}
	out := make([]WindowInfo, 0, n)
	for i := 0; i < n; i++ {
		owner := strings.TrimSpace(C.GoString(&raw[i].owner[0]))
		if owner == "" || isIgnoredWindowOwner(owner) {
			continue
		}
		out = append(out, WindowInfo{
			Owner:  owner,
			X:      float64(raw[i].x),
			Y:      float64(raw[i].y),
			W:      float64(raw[i].w),
			H:      float64(raw[i].h),
			ZOrder: len(out),
		})
	}
	return out
}

func isIgnoredWindowOwner(owner string) bool {
	switch owner {
	case "Window Server", "Control Center", "Notification Center", "Dock", "Spotlight", "Skydive":
		return true
	}
	return false
}
