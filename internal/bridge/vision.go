package bridge

import (
	"bytes"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/jpeg"
	"math"
	"regexp"
	"strconv"
	"strings"
)

var displayBoundsRE = regexp.MustCompile(`(?m)^\s*(\d+)=\((-?\d+),(-?\d+),(-?\d+),(-?\d+)\)`)

// displayDesc is one parsed monitor rectangle from Skydive's Desktop context.
type displayDesc struct {
	ID     int
	Left   int
	Top    int
	Right  int
	Bottom int
	Width  int
	Height int
}

// ThumbnailBox describes one detected display thumbnail in the composite video
// picture. Skydive renders displays in "Display IDs in thumbnail order" (often
// including the active display as one of the thumbnails).
type ThumbnailBox struct {
	Index     int             // 1-based thumbnail order in the strip
	DisplayID int             // matched display ID from Desktop context (0 if unknown)
	IsActive  bool            // true when this thumbnail corresponds to the active display
	Rect      image.Rectangle // exact pixel rectangle in composite picture space
	Center    image.Point     // safe click target center inside the thumbnail
}

// FrameAnalysis summarizes the live composite video picture geometry.
type FrameAnalysis struct {
	Width              int
	Height             int
	MultiDisplay       bool
	ActiveDisplayID    int // best-matching display ID from Desktop context (0 if unknown)
	MainRect           image.Rectangle
	StripOrientation   string // "", "right", or "bottom"
	Thumbnails         []ThumbnailBox
	PixelsDetectedEdge bool
}

func parseDisplays(deskCtx string) []displayDesc {
	matches := displayBoundsRE.FindAllStringSubmatch(deskCtx, -1)
	out := make([]displayDesc, 0, len(matches))
	for _, m := range matches {
		id, err0 := strconv.Atoi(m[1])
		l, err1 := strconv.Atoi(m[2])
		top, err2 := strconv.Atoi(m[3])
		r, err3 := strconv.Atoi(m[4])
		b, err4 := strconv.Atoi(m[5])
		if err0 != nil || err1 != nil || err2 != nil || err3 != nil || err4 != nil {
			continue
		}
		if r-l > 0 && b-top > 0 {
			out = append(out, displayDesc{
				ID:     id,
				Left:   l,
				Top:    top,
				Right:  r,
				Bottom: b,
				Width:  r - l,
				Height: b - top,
			})
		}
	}
	return out
}

// AnalyzeFrame decodes composite multi-display layout from the live frame's
// actual pixel dimensions, pixel strip boundaries, and Skydive's display list.
// Unlike a step-0-only estimate, this adapts immediately when the user or agent
// switches active displays (e.g. 1056x608 on a 16:10 display vs 1184x604 on a
// 16:9 display).
func AnalyzeFrame(img image.Image, deskCtx string) FrameAnalysis {
	if img == nil {
		return FrameAnalysis{}
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	if w <= 0 || h <= 0 {
		return FrameAnalysis{}
	}
	displays := parseDisplays(deskCtx)
	fa := FrameAnalysis{
		Width:        w,
		Height:       h,
		MultiDisplay: len(displays) > 1,
		MainRect:     image.Rect(0, 0, w, h),
	}
	if len(displays) <= 1 {
		if len(displays) == 1 {
			fa.ActiveDisplayID = displays[0].ID
		}
		return fa
	}

	// Pick the display whose aspect ratio best matches the composite frame
	// once Skydive's ~8..18% thumbnail strip is accounted for. Skydive places
	// the strip on the right for landscape main displays and on the bottom for
	// portrait main displays.
	bestScore := math.MaxFloat64
	bestMainW, bestMainH := w, h
	bestOrient := "right"
	bestID := displays[0].ID

	for _, d := range displays {
		aspect := float64(d.Width) / float64(d.Height)
		if d.Width >= d.Height {
			estW := int(math.Round(float64(h) * aspect))
			stripW := w - estW
			// Typical Skydive right strip is ~6%..22% of picture width (e.g. 110..120px on 1056..1184px).
			if estW > 0 && stripW >= 32 && stripW <= w/3 {
				// Prefer strips closest to Skydive's observed ~10%..12% strip ratio.
				ratio := float64(stripW) / float64(w)
				score := math.Abs(ratio - 0.105)
				if score < bestScore {
					bestScore = score
					bestMainW = estW
					bestMainH = h
					bestOrient = "right"
					bestID = d.ID
				}
			}
		} else {
			estH := int(math.Round(float64(w) / aspect))
			stripH := h - estH
			if estH > 0 && stripH >= 32 && stripH <= h/3 {
				ratio := float64(stripH) / float64(h)
				score := math.Abs(ratio - 0.105)
				if score < bestScore {
					bestScore = score
					bestMainW = w
					bestMainH = estH
					bestOrient = "bottom"
					bestID = d.ID
				}
			}
		}
	}

	// Fallback if none fell cleanly in the narrow strip band: use display 1's aspect.
	if bestScore == math.MaxFloat64 {
		d := displays[0]
		if d.Width >= d.Height {
			estW := int(math.Round(float64(h) * float64(d.Width) / float64(d.Height)))
			if estW > 0 && estW < w {
				bestMainW, bestMainH, bestOrient = estW, h, "right"
			}
		} else {
			estH := int(math.Round(float64(w) * float64(d.Height) / float64(d.Width)))
			if estH > 0 && estH < h {
				bestMainW, bestMainH, bestOrient = w, estH, "bottom"
			}
		}
	}

	fa.ActiveDisplayID = bestID
	fa.StripOrientation = bestOrient
	fa.MainRect = image.Rect(0, 0, bestMainW, bestMainH)

	// Scan the thumbnail strip pixels to locate the exact non-black thumbnail
	// rectangles (empty strip padding is solid black and causes execution_failed
	// if targeted).
	if bestOrient == "right" && bestMainW < w-16 {
		fa.Thumbnails = detectRightStripThumbnails(img, bestMainW, w, h)
		if len(fa.Thumbnails) > 0 {
			fa.PixelsDetectedEdge = true
		}
	} else if bestOrient == "bottom" && bestMainH < h-16 {
		fa.Thumbnails = detectBottomStripThumbnails(img, bestMainH, w, h)
		if len(fa.Thumbnails) > 0 {
			fa.PixelsDetectedEdge = true
		}
	}
	// Map detected thumbnails back to Display IDs from Skydive's
	// "Display IDs in thumbnail order" context so the model knows which
	// thumbnail is ALREADY active vs which thumbnails switch to other displays.
	// When multiple monitors share the exact same aspect ratio (e.g. two 2560x1440
	// displays), visually match MainRect against each thumbnail via 16x10 RGB
	// correlation so ActiveDisplayID never confuses Display 2 and Display 3.
	if len(fa.Thumbnails) == len(displays) {
		if matchedIdx := matchActiveThumbnail(img, fa.MainRect, fa.Thumbnails); matchedIdx >= 0 && matchedIdx < len(displays) {
			fa.ActiveDisplayID = displays[matchedIdx].ID
		}
		for i := range fa.Thumbnails {
			fa.Thumbnails[i].DisplayID = displays[i].ID
			fa.Thumbnails[i].IsActive = (displays[i].ID == fa.ActiveDisplayID)
		}
	} else if len(fa.Thumbnails) == len(displays)-1 {
		// Fallback if Skydive omits the active display from the strip.
		ti := 0
		for _, d := range displays {
			if d.ID == fa.ActiveDisplayID {
				continue
			}
			if ti < len(fa.Thumbnails) {
				fa.Thumbnails[ti].DisplayID = d.ID
				ti++
			}
		}
	}
	return fa
}

// matchActiveThumbnail compares MainRect against each detected display
// thumbnail on a 16x10 downsampled RGB grid and returns the 0-based index of
// the best matching thumbnail when it clearly wins (margin >= 4 RGB units), or
// -1 if thumbnails are visually identical (e.g. uniform synthetic test frames).
func matchActiveThumbnail(img image.Image, mainRect image.Rectangle, thumbs []ThumbnailBox) int {
	if img == nil || len(thumbs) < 2 || mainRect.Dx() < 32 || mainRect.Dy() < 32 {
		return -1
	}
	b := img.Bounds()
	const gw, gh = 16, 10
	sampleRect := func(r image.Rectangle) [gw * gh * 3]uint8 {
		var out [gw * gh * 3]uint8
		dx, dy := r.Dx(), r.Dy()
		if dx <= 0 || dy <= 0 {
			return out
		}
		idx := 0
		for gy := 0; gy < gh; gy++ {
			py := b.Min.Y + r.Min.Y + (gy*dy+dy/2)/gh
			for gx := 0; gx < gw; gx++ {
				px := b.Min.X + r.Min.X + (gx*dx+dx/2)/gw
				cr, cg, cb, _ := img.At(px, py).RGBA()
				out[idx+0] = uint8(cr >> 8)
				out[idx+1] = uint8(cg >> 8)
				out[idx+2] = uint8(cb >> 8)
				idx += 3
			}
		}
		return out
	}

	mainSig := sampleRect(mainRect)
	bestIdx := -1
	bestMAD := math.MaxFloat64
	secondMAD := math.MaxFloat64
	for i, tb := range thumbs {
		sig := sampleRect(tb.Rect)
		var sum int
		for k := range mainSig {
			d := int(mainSig[k]) - int(sig[k])
			if d < 0 {
				d = -d
			}
			sum += d
		}
		mad := float64(sum) / float64(len(mainSig))
		if mad < bestMAD {
			secondMAD = bestMAD
			bestMAD = mad
			bestIdx = i
		} else if mad < secondMAD {
			secondMAD = mad
		}
	}
	if bestIdx >= 0 && bestMAD < 45.0 && (secondMAD-bestMAD) >= 4.0 {
		return bestIdx
	}
	return -1
}

// FormatDisplayWindowsNote maps live macOS application windows onto Skydive's
// Display IDs so the VLM immediately knows which screen each open app (e.g.
// Spotify, Notes, Chrome) lives on without guessing across tiny thumbnails.
func FormatDisplayWindowsNote(windows []WindowInfo, deskCtx string, fa FrameAnalysis, space CoordSpace) (note string, frontmost string) {
	if len(windows) == 0 {
		return "", ""
	}
	displays := parseDisplays(deskCtx)
	frontmost = windows[0].Owner

	// Single-display or no display context: just list frontmost + open apps.
	if len(displays) <= 1 {
		seen := make(map[string]bool)
		var apps []string
		for _, w := range windows {
			if seen[w.Owner] {
				continue
			}
			seen[w.Owner] = true
			label := w.Owner
			if len(apps) == 0 {
				label += " [FRONTMOST]"
			}
			apps = append(apps, label)
			if len(apps) >= 6 {
				break
			}
		}
		return fmt.Sprintf("Live macOS windows (frontmost: %s): %s", frontmost, strings.Join(apps, ", ")), frontmost
	}

	// Assign each visible window to the display containing its center (or
	// nearest display by overlap/distance if straddling two monitors).
	perDisplay := make(map[int][]string, len(displays))
	seenPerDisplay := make(map[int]map[string]bool, len(displays))
	for _, d := range displays {
		seenPerDisplay[d.ID] = make(map[string]bool)
	}
	for i, w := range windows {
		cx := w.X + w.W/2.0
		cy := w.Y + w.H/2.0
		dispID := matchPointToDisplay(cx, cy, displays)
		if dispID == 0 {
			continue
		}
		if seenPerDisplay[dispID][w.Owner] {
			continue
		}
		seenPerDisplay[dispID][w.Owner] = true
		label := w.Owner
		if i == 0 {
			label += " [FRONTMOST]"
		}
		if len(perDisplay[dispID]) < 5 {
			perDisplay[dispID] = append(perDisplay[dispID], label)
		}
	}

	norm := space == CoordNormalized1000
	toX := func(px int) int {
		if !norm || fa.Width <= 0 {
			return px
		}
		return int(math.Round(float64(px) * 1000.0 / float64(fa.Width)))
	}
	toY := func(py int) int {
		if !norm || fa.Height <= 0 {
			return py
		}
		return int(math.Round(float64(py) * 1000.0 / float64(fa.Height)))
	}
	thumbByDisplay := make(map[int]ThumbnailBox, len(fa.Thumbnails))
	for _, tb := range fa.Thumbnails {
		if tb.DisplayID > 0 {
			thumbByDisplay[tb.DisplayID] = tb
		}
	}

	var b strings.Builder
	fmt.Fprintf(&b, "Live macOS windows by display (frontmost app: %s):\n", frontmost)
	for _, d := range displays {
		apps := perDisplay[d.ID]
		appList := "(no app windows)"
		if len(apps) > 0 {
			appList = strings.Join(apps, ", ")
		}
		if d.ID == fa.ActiveDisplayID {
			fmt.Fprintf(&b, "- Display %d (ACTIVE in main view): %s\n", d.ID, appList)
		} else if tb, ok := thumbByDisplay[d.ID]; ok {
			fmt.Fprintf(&b, "- Display %d (click Thumbnail T%d at x=%d, y=%d to view): %s\n",
				d.ID, tb.Index, toX(tb.Center.X), toY(tb.Center.Y), appList)
		} else {
			fmt.Fprintf(&b, "- Display %d: %s\n", d.ID, appList)
		}
	}
	return strings.TrimRight(b.String(), "\n"), frontmost
}

func matchPointToDisplay(cx, cy float64, displays []displayDesc) int {
	for _, d := range displays {
		if cx >= float64(d.Left) && cx <= float64(d.Right) && cy >= float64(d.Top) && cy <= float64(d.Bottom) {
			return d.ID
		}
	}
	// Fallback: nearest display center.
	bestID := 0
	bestDist := math.MaxFloat64
	for _, d := range displays {
		dcx := float64(d.Left+d.Right) / 2.0
		dcy := float64(d.Top+d.Bottom) / 2.0
		dx, dy := cx-dcx, cy-dcy
		dist := dx*dx + dy*dy
		if dist < bestDist {
			bestDist = dist
			bestID = d.ID
		}
	}
	return bestID
}

// detectRightStripThumbnails finds vertical non-black rectangular thumbnail
// bands inside x in [stripStart, w).
func detectRightStripThumbnails(img image.Image, stripStart, w, h int) []ThumbnailBox {
	b := img.Bounds()
	// Allow a small margin past stripStart to skip any 1-4px border gutter.
	scanX0 := stripStart + 4
	if scanX0 >= w-4 {
		scanX0 = stripStart
	}
	scanX1 := w - 2
	if scanX1 <= scanX0 {
		return nil
	}

	rowActive := make([]bool, h)
	for y := 0; y < h; y++ {
		lit := 0
		samples := 0
		for x := scanX0; x < scanX1; x += 2 {
			samples++
			if pixelLuma(img.At(b.Min.X+x, b.Min.Y+y)) > 14 {
				lit++
			}
		}
		if samples > 0 && lit*5 >= samples { // >=20% non-black pixels on this row
			rowActive[y] = true
		}
	}

	var boxes []ThumbnailBox
	const minThumbH = 24
	const maxGap = 3
	y := 0
	for y < h {
		if !rowActive[y] {
			y++
			continue
		}
		y0 := y
		gap := 0
		for y < h {
			if rowActive[y] {
				gap = 0
				y++
				continue
			}
			gap++
			if gap > maxGap {
				break
			}
			y++
		}
		y1 := y - gap
		if y1-y0 < minThumbH {
			continue
		}
		// Tighten horizontal bounds inside this vertical band.
		x0, x1 := scanX0, scanX1
		for x := stripStart; x < w; x++ {
			if colHasContent(img, b, x, y0, y1) {
				x0 = x
				break
			}
		}
		for x := w - 1; x >= x0; x-- {
			if colHasContent(img, b, x, y0, y1) {
				x1 = x + 1
				break
			}
		}
		if x1-x0 < 20 {
			continue
		}
		r := image.Rect(x0, y0, x1, y1)
		boxes = append(boxes, ThumbnailBox{
			Index:  len(boxes) + 1,
			Rect:   r,
			Center: image.Pt((r.Min.X+r.Max.X)/2, (r.Min.Y+r.Max.Y)/2),
		})
	}
	return boxes
}

// detectBottomStripThumbnails finds horizontal non-black thumbnail bands inside
// y in [stripStart, h).
func detectBottomStripThumbnails(img image.Image, stripStart, w, h int) []ThumbnailBox {
	b := img.Bounds()
	scanY0 := stripStart + 4
	if scanY0 >= h-4 {
		scanY0 = stripStart
	}
	scanY1 := h - 2
	if scanY1 <= scanY0 {
		return nil
	}
	colActive := make([]bool, w)
	for x := 0; x < w; x++ {
		lit := 0
		samples := 0
		for y := scanY0; y < scanY1; y += 2 {
			samples++
			if pixelLuma(img.At(b.Min.X+x, b.Min.Y+y)) > 14 {
				lit++
			}
		}
		if samples > 0 && lit*5 >= samples {
			colActive[x] = true
		}
	}
	var boxes []ThumbnailBox
	const minThumbW = 24
	const maxGap = 3
	x := 0
	for x < w {
		if !colActive[x] {
			x++
			continue
		}
		x0 := x
		gap := 0
		for x < w {
			if colActive[x] {
				gap = 0
				x++
				continue
			}
			gap++
			if gap > maxGap {
				break
			}
			x++
		}
		x1 := x - gap
		if x1-x0 < minThumbW {
			continue
		}
		r := image.Rect(x0, scanY0, x1, scanY1)
		boxes = append(boxes, ThumbnailBox{
			Index:  len(boxes) + 1,
			Rect:   r,
			Center: image.Pt((r.Min.X+r.Max.X)/2, (r.Min.Y+r.Max.Y)/2),
		})
	}
	return boxes
}

func colHasContent(img image.Image, b image.Rectangle, x, y0, y1 int) bool {
	lit := 0
	samples := 0
	for y := y0; y < y1; y += 2 {
		samples++
		if pixelLuma(img.At(b.Min.X+x, b.Min.Y+y)) > 14 {
			lit++
		}
	}
	return samples > 0 && lit*5 >= samples
}

func pixelLuma(c color.Color) uint8 {
	r, g, b, _ := c.RGBA()
	// Standard Rec.601 luma in 0..255.
	return uint8((299*(r>>8) + 587*(g>>8) + 114*(b>>8)) / 1000)
}

// CoordSpace selects the coordinate system spoken between the VLM and the
// bridge before dispatching absolute computer.move commands to Skydive.
type CoordSpace string

const (
	// CoordPixels expects raw composite video picture pixels (0..w-1, 0..h-1).
	CoordPixels CoordSpace = "pixels"
	// CoordNormalized1000 expects strictly normalized [0, 1000] coordinates on
	// both axes (native to Qwen3/3.5, NorthCUA, UI-Venus, and Duvo VLMs)
	// and rescales them to exact Skydive picture pixels at dispatch time.
	CoordNormalized1000 CoordSpace = "normalized_1000"
)

// FormatPictureGeometryNote builds the per-step coordinate specification
// injected into the prompt. It intentionally avoids dummy example click points
// (which VLMs blindly copy) and reports exact valid ranges plus exact display
// thumbnail centers in whichever CoordSpace is active.
func FormatPictureGeometryNote(fa FrameAnalysis, gridEnabled bool) string {
	return FormatPictureGeometryNoteForSpace(fa, gridEnabled, CoordPixels)
}

// FormatPictureGeometryNoteForSpace builds the per-step coordinate
// specification in either raw picture pixels or [0, 1000] normalized space.
func FormatPictureGeometryNoteForSpace(fa FrameAnalysis, gridEnabled bool, space CoordSpace) string {
	if fa.Width <= 0 || fa.Height <= 0 {
		return ""
	}
	norm := space == CoordNormalized1000
	toX := func(px int) int {
		if !norm {
			return px
		}
		return int(math.Round(float64(px) * 1000.0 / float64(fa.Width)))
	}
	toY := func(py int) int {
		if !norm {
			return py
		}
		return int(math.Round(float64(py) * 1000.0 / float64(fa.Height)))
	}

	var b strings.Builder
	if norm {
		fmt.Fprintf(&b, "Coordinate space (STRICT normalized 0..1000 — REQUIRED for move/click/drag/zoom):\n")
		fmt.Fprintf(&b, "- Express EVERY x and y on a 0..1000 scale relative to the image shown (0=left/top edge, 1000=right/bottom edge; native picture is %dx%d px — the bridge converts 0..1000 to exact pixels automatically).\n",
			fa.Width, fa.Height)
	} else {
		fmt.Fprintf(&b, "Picture coordinate space (REQUIRED for move/click/drag):\n")
		fmt.Fprintf(&b, "- Current video picture size: %dx%d pixels (valid x: 0..%d, y: 0..%d).\n",
			fa.Width, fa.Height, fa.Width-1, fa.Height-1)
	}
	if !fa.MultiDisplay {
		if norm {
			fmt.Fprintf(&b, "- NEVER use raw macOS desktop points from Desktop context; always use 0..1000 coordinates.")
		} else {
			fmt.Fprintf(&b, "- Use picture pixel coordinates, NOT macOS desktop points.")
		}
	} else {
		mainX1 := fa.MainRect.Max.X - 1
		mainY1 := fa.MainRect.Max.Y - 1
		if norm {
			fmt.Fprintf(&b, "- Active display large main view: x in %d..%d, y in %d..%d (on 0..1000 scale)",
				toX(fa.MainRect.Min.X), toX(fa.MainRect.Max.X), toY(fa.MainRect.Min.Y), toY(fa.MainRect.Max.Y))
		} else {
			fmt.Fprintf(&b, "- Active display large main view: x in %d..%d, y in %d..%d",
				fa.MainRect.Min.X, mainX1, fa.MainRect.Min.Y, mainY1)
		}
		if fa.ActiveDisplayID > 0 {
			fmt.Fprintf(&b, " (Display %d)", fa.ActiveDisplayID)
		}
		fmt.Fprintf(&b, ".\n")
		if len(fa.Thumbnails) > 0 {
			fmt.Fprintf(&b, "- Display thumbnails in the strip (click an inactive thumbnail center to switch that display into the large main view):\n")
			for _, tb := range fa.Thumbnails {
				rx0, ry0 := toX(tb.Rect.Min.X), toY(tb.Rect.Min.Y)
				rx1, ry1 := toX(tb.Rect.Max.X-1), toY(tb.Rect.Max.Y-1)
				cx, cy := toX(tb.Center.X), toY(tb.Center.Y)
				if norm {
					rx1, ry1 = toX(tb.Rect.Max.X), toY(tb.Rect.Max.Y)
				}
				switch {
				case tb.DisplayID > 0 && tb.IsActive:
					fmt.Fprintf(&b, "  * Thumbnail T%d = Display %d (CURRENTLY ACTIVE in main view — do NOT click): x=%d..%d, y=%d..%d\n",
						tb.Index, tb.DisplayID, rx0, rx1, ry0, ry1)
				case tb.DisplayID > 0:
					fmt.Fprintf(&b, "  * Thumbnail T%d = Display %d: x=%d..%d, y=%d..%d (click center x=%d, y=%d to switch to Display %d)\n",
						tb.Index, tb.DisplayID, rx0, rx1, ry0, ry1, cx, cy, tb.DisplayID)
				default:
					fmt.Fprintf(&b, "  * Thumbnail T%d: x=%d..%d, y=%d..%d (click center x=%d, y=%d)\n",
						tb.Index, rx0, rx1, ry0, ry1, cx, cy)
				}
			}
		} else {
			fmt.Fprintf(&b, "- Other displays appear as thumbnails outside the main view; clicking a thumbnail switches it into the large view.\n")
		}
		fmt.Fprintf(&b, "- Empty black padding outside the main view and thumbnails returns execution_failed.\n")
		if norm {
			fmt.Fprintf(&b, "- NEVER use raw desktop points from Desktop context; always use 0..1000 coordinates.")
		} else {
			fmt.Fprintf(&b, "- NEVER use raw desktop points from Desktop context as move/click coordinates.")
		}
	}
	if gridEnabled && !norm {
		fmt.Fprintf(&b, "\n- Screenshot overlay: a 100px pixel coordinate grid with labeled edge rulers (0, 100, 200, ...) is drawn directly on the image to help you read exact x,y coordinates. If a red crosshair labeled LAST(x,y) is shown, it marks where your previous click landed.")
	}
	return b.String()
}

// ComputeZoomRect computes a clamped crop rectangle in full-picture pixel
// coordinates from a model's zoom request (either a center point + optional
// span/radius, or an explicit bounding box x1,y1,x2,y2 / bbox).
func ComputeZoomRect(fa FrameAnalysis, zoomAction map[string]any, space CoordSpace) (image.Rectangle, bool) {
	if fa.Width <= 0 || fa.Height <= 0 || zoomAction == nil {
		return image.Rectangle{}, false
	}
	norm := space == CoordNormalized1000
	toPxX := func(v float64) int {
		if norm {
			return int(math.Round(v * float64(fa.Width) / 1000.0))
		}
		return int(math.Round(v))
	}
	toPxY := func(v float64) int {
		if norm {
			return int(math.Round(v * float64(fa.Height) / 1000.0))
		}
		return int(math.Round(v))
	}

	const minCropW = 160
	const minCropH = 100

	var x0, y0, x1, y1 int
	hasBox := false

	// 1. Explicit bbox: [x1, y1, x2, y2] or {x1,y1,x2,y2}
	if rawBox, ok := zoomAction["bbox"].([]any); ok && len(rawBox) >= 4 {
		v0, ok0 := numberOr(rawBox[0])
		v1, ok1 := numberOr(rawBox[1])
		v2, ok2 := numberOr(rawBox[2])
		v3, ok3 := numberOr(rawBox[3])
		if ok0 && ok1 && ok2 && ok3 {
			x0, y0, x1, y1 = toPxX(v0), toPxY(v1), toPxX(v2), toPxY(v3)
			hasBox = true
		}
	}
	if !hasBox {
		v0, ok0 := numberOr(zoomAction["x1"])
		v1, ok1 := numberOr(zoomAction["y1"])
		v2, ok2 := numberOr(zoomAction["x2"])
		v3, ok3 := numberOr(zoomAction["y2"])
		if ok0 && ok1 && ok2 && ok3 {
			x0, y0, x1, y1 = toPxX(v0), toPxY(v1), toPxX(v2), toPxY(v3)
			hasBox = true
		}
	}
	if hasBox {
		if x0 > x1 {
			x0, x1 = x1, x0
		}
		if y0 > y1 {
			y0, y1 = y1, y0
		}
		// Add 10% safety padding around an explicit box so borders aren't clipped.
		padX := (x1 - x0) / 10
		padY := (y1 - y0) / 10
		x0 -= padX
		x1 += padX
		y0 -= padY
		y1 += padY
	} else {
		// 2. Center point (x, y) or coordinate/point + optional radius (default 36% of frame).
		xSpec, ySpec, ok := extractPointSpec(zoomAction)
		if !ok {
			return image.Rectangle{}, false
		}
		cxRaw, okX := numberOr(xSpec["absolute"])
		cyRaw, okY := numberOr(ySpec["absolute"])
		if !okX || !okY {
			return image.Rectangle{}, false
		}
		cx, cy := toPxX(cxRaw), toPxY(cyRaw)
		halfW := fa.Width * 18 / 100
		halfH := fa.Height * 18 / 100
		if rad, okR := numberOr(zoomAction["radius"]); okR && rad > 0 {
			if norm {
				halfW = int(math.Round(rad * float64(fa.Width) / 1000.0))
				halfH = int(math.Round(rad * float64(fa.Height) / 1000.0))
			} else {
				halfW = int(math.Round(rad))
				halfH = int(math.Round(rad))
			}
		}
		x0, x1 = cx-halfW, cx+halfW
		y0, y1 = cy-halfH, cy+halfH
	}

	// Enforce sensible minimum and maximum crop bounds, keeping aspect clean.
	cw, ch := x1-x0, y1-y0
	if cw < minCropW {
		cx := (x0 + x1) / 2
		x0, x1 = cx-minCropW/2, cx+minCropW/2
		cw = x1 - x0
	}
	if ch < minCropH {
		cy := (y0 + y1) / 2
		y0, y1 = cy-minCropH/2, cy+minCropH/2
		ch = y1 - y0
	}
	if cw > fa.Width {
		x0, x1 = 0, fa.Width
	} else {
		if x0 < 0 {
			x1 -= x0
			x0 = 0
		}
		if x1 > fa.Width {
			x0 -= x1 - fa.Width
			x1 = fa.Width
		}
		if x0 < 0 {
			x0 = 0
		}
	}
	if ch > fa.Height {
		y0, y1 = 0, fa.Height
	} else {
		if y0 < 0 {
			y1 -= y0
			y0 = 0
		}
		if y1 > fa.Height {
			y0 -= y1 - fa.Height
			y1 = fa.Height
		}
		if y0 < 0 {
			y0 = 0
		}
	}
	r := image.Rect(x0, y0, x1, y1)
	if r.Dx() < 32 || r.Dy() < 32 {
		return image.Rectangle{}, false
	}
	return r, true
}

// CropAndZoomJPEG crops rect from img, upscales it 2x with crisp bilinear
// resampling (capped at 1600px on the longest side), and encodes as high-quality
// JPEG so small UI buttons (e.g. 12px media controls) become sharp targets.
func CropAndZoomJPEG(img image.Image, rect image.Rectangle) ([]byte, int, int, error) {
	if img == nil {
		return nil, 0, 0, fmt.Errorf("vision: nil image")
	}
	b := img.Bounds()
	clamped := rect.Add(b.Min).Intersect(b)
	if clamped.Dx() < 16 || clamped.Dy() < 16 {
		return nil, 0, 0, fmt.Errorf("vision: crop rect too small: %v", clamped)
	}

	// Copy source into RGBA for fast bilinear sampling.
	srcW, srcH := clamped.Dx(), clamped.Dy()
	src := image.NewRGBA(image.Rect(0, 0, srcW, srcH))
	draw.Draw(src, src.Bounds(), img, clamped.Min, draw.Src)

	scale := 2.0
	dstW := int(math.Round(float64(srcW) * scale))
	dstH := int(math.Round(float64(srcH) * scale))
	if maxSide := 1600; dstW > maxSide || dstH > maxSide {
		if dstW >= dstH {
			scale = float64(maxSide) / float64(srcW)
		} else {
			scale = float64(maxSide) / float64(srcH)
		}
		dstW = int(math.Round(float64(srcW) * scale))
		dstH = int(math.Round(float64(srcH) * scale))
	}

	dst := image.NewRGBA(image.Rect(0, 0, dstW, dstH))
	for dy := 0; dy < dstH; dy++ {
		sy := (float64(dy)+0.5)*float64(srcH)/float64(dstH) - 0.5
		if sy < 0 {
			sy = 0
		}
		if sy > float64(srcH-1) {
			sy = float64(srcH - 1)
		}
		y0 := int(sy)
		y1 := y0 + 1
		if y1 >= srcH {
			y1 = srcH - 1
		}
		wy := sy - float64(y0)
		wy0 := 1.0 - wy

		for dx := 0; dx < dstW; dx++ {
			sx := (float64(dx)+0.5)*float64(srcW)/float64(dstW) - 0.5
			if sx < 0 {
				sx = 0
			}
			if sx > float64(srcW-1) {
				sx = float64(srcW - 1)
			}
			x0 := int(sx)
			x1 := x0 + 1
			if x1 >= srcW {
				x1 = srcW - 1
			}
			wx := sx - float64(x0)
			wx0 := 1.0 - wx

			o00 := src.PixOffset(x0, y0)
			o10 := src.PixOffset(x1, y0)
			o01 := src.PixOffset(x0, y1)
			o11 := src.PixOffset(x1, y1)
			doff := dst.PixOffset(dx, dy)

			w00 := wx0 * wy0
			w10 := wx * wy0
			w01 := wx0 * wy
			w11 := wx * wy
			for ch := 0; ch < 3; ch++ {
				v := float64(src.Pix[o00+ch])*w00 +
					float64(src.Pix[o10+ch])*w10 +
					float64(src.Pix[o01+ch])*w01 +
					float64(src.Pix[o11+ch])*w11
				if v < 0 {
					v = 0
				} else if v > 255 {
					v = 255
				}
				dst.Pix[doff+ch] = uint8(v + 0.5)
			}
			dst.Pix[doff+3] = 255
		}
	}

	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, dst, &jpeg.Options{Quality: 92}); err != nil {
		return nil, 0, 0, err
	}
	return buf.Bytes(), dstW, dstH, nil
}

// ResizeImageToJPEG downscales img proportionally so its width does not exceed
// maxWidth (preserving exact aspect ratio so [0, 1000] normalized coordinates
// stay invariant) and encodes as JPEG. Downscaling 1184x604 -> 832x424 cuts
// local VLM vision-encoder latency by ~2.4x with identical click accuracy.
// Returns nil, nil when img is already <= maxWidth (caller reuses raw JPEG).
func ResizeImageToJPEG(img image.Image, maxWidth int, quality int) ([]byte, error) {
	if img == nil || maxWidth <= 0 {
		return nil, nil
	}
	b := img.Bounds()
	srcW, srcH := b.Dx(), b.Dy()
	if srcW <= maxWidth || srcW <= 0 || srcH <= 0 {
		return nil, nil
	}
	dstW := maxWidth
	dstH := int(math.Round(float64(srcH) * float64(dstW) / float64(srcW)))
	if dstH < 32 {
		dstH = 32
	}
	src := image.NewRGBA(image.Rect(0, 0, srcW, srcH))
	draw.Draw(src, src.Bounds(), img, b.Min, draw.Src)

	dst := image.NewRGBA(image.Rect(0, 0, dstW, dstH))
	for dy := 0; dy < dstH; dy++ {
		sy := (float64(dy)+0.5)*float64(srcH)/float64(dstH) - 0.5
		if sy < 0 {
			sy = 0
		} else if sy > float64(srcH-1) {
			sy = float64(srcH - 1)
		}
		y0 := int(sy)
		y1 := y0 + 1
		if y1 >= srcH {
			y1 = srcH - 1
		}
		wy := sy - float64(y0)
		wy0 := 1.0 - wy
		for dx := 0; dx < dstW; dx++ {
			sx := (float64(dx)+0.5)*float64(srcW)/float64(dstW) - 0.5
			if sx < 0 {
				sx = 0
			} else if sx > float64(srcW-1) {
				sx = float64(srcW - 1)
			}
			x0 := int(sx)
			x1 := x0 + 1
			if x1 >= srcW {
				x1 = srcW - 1
			}
			wx := sx - float64(x0)
			wx0 := 1.0 - wx

			o00 := src.PixOffset(x0, y0)
			o10 := src.PixOffset(x1, y0)
			o01 := src.PixOffset(x0, y1)
			o11 := src.PixOffset(x1, y1)
			doff := dst.PixOffset(dx, dy)
			w00, w10, w01, w11 := wx0*wy0, wx*wy0, wx0*wy, wx*wy
			for ch := 0; ch < 3; ch++ {
				v := float64(src.Pix[o00+ch])*w00 +
					float64(src.Pix[o10+ch])*w10 +
					float64(src.Pix[o01+ch])*w01 +
					float64(src.Pix[o11+ch])*w11
				if v < 0 {
					v = 0
				} else if v > 255 {
					v = 255
				}
				dst.Pix[doff+ch] = uint8(v + 0.5)
			}
			dst.Pix[doff+3] = 255
		}
	}
	if quality <= 0 {
		quality = 84
	}
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, dst, &jpeg.Options{Quality: quality}); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// MapModelCoordToPicture maps an absolute model coordinate (x, y) into exact
// clamped full-screen Skydive video picture pixels, accounting for both
// CoordSpace (normalized_1000 vs pixels) and an optional active zoom crop rect.
func MapModelCoordToPicture(rawX, rawY float64, fullW, fullH int, space CoordSpace, zoom *image.Rectangle, zoomImgW, zoomImgH int) (int, int) {
	if fullW <= 0 || fullH <= 0 {
		return int(math.Round(rawX)), int(math.Round(rawY))
	}
	var px, py float64
	if zoom != nil && zoom.Dx() > 0 && zoom.Dy() > 0 {
		if space == CoordNormalized1000 {
			px = float64(zoom.Min.X) + (rawX/1000.0)*float64(zoom.Dx())
			py = float64(zoom.Min.Y) + (rawY/1000.0)*float64(zoom.Dy())
		} else {
			zw, zh := float64(zoomImgW), float64(zoomImgH)
			if zw <= 0 {
				zw = float64(zoom.Dx())
			}
			if zh <= 0 {
				zh = float64(zoom.Dy())
			}
			px = float64(zoom.Min.X) + (rawX/zw)*float64(zoom.Dx())
			py = float64(zoom.Min.Y) + (rawY/zh)*float64(zoom.Dy())
		}
	} else if space == CoordNormalized1000 {
		px = (rawX / 1000.0) * float64(fullW)
		py = (rawY / 1000.0) * float64(fullH)
	} else {
		px = rawX
		py = rawY
	}
	ix := int(math.Round(px))
	iy := int(math.Round(py))
	if ix < 0 {
		ix = 0
	} else if ix >= fullW {
		ix = fullW - 1
	}
	if iy < 0 {
		iy = 0
	} else if iy >= fullH {
		iy = fullH - 1
	}
	return ix, iy
}

// FrameDiff computes a fast perceptual difference between two decoded frames
// by downsampling both to a 64x36 grayscale grid.
// Returns:
//   - madPct: mean absolute luma difference in 0..100%
//   - changedAreaPct: percentage of grid cells whose luma changed by > 8/255
//   - sizeChanged: true if image dimensions changed (e.g. active display switch)
func FrameDiff(prev, curr image.Image) (madPct float64, changedAreaPct float64, sizeChanged bool) {
	if prev == nil || curr == nil {
		return 0, 0, false
	}
	pb, cb := prev.Bounds(), curr.Bounds()
	if pb.Dx() <= 0 || pb.Dy() <= 0 || cb.Dx() <= 0 || cb.Dy() <= 0 {
		return 0, 0, false
	}
	if pb.Dx() != cb.Dx() || pb.Dy() != cb.Dy() {
		return 100, 100, true
	}

	const gw, gh = 64, 36
	var totalDiff float64
	changed := 0
	total := gw * gh
	for gy := 0; gy < gh; gy++ {
		py := pb.Min.Y + (gy*pb.Dy()+pb.Dy()/2)/gh
		cy := cb.Min.Y + (gy*cb.Dy()+cb.Dy()/2)/gh
		for gx := 0; gx < gw; gx++ {
			px := pb.Min.X + (gx*pb.Dx()+pb.Dx()/2)/gw
			cx := cb.Min.X + (gx*cb.Dx()+cb.Dx()/2)/gw
			l1 := int(pixelLuma(prev.At(px, py)))
			l2 := int(pixelLuma(curr.At(cx, cy)))
			d := l1 - l2
			if d < 0 {
				d = -d
			}
			totalDiff += float64(d)
			if d > 8 {
				changed++
			}
		}
	}
	madPct = (totalDiff / float64(total) / 255.0) * 100.0
	changedAreaPct = (float64(changed) / float64(total)) * 100.0
	return madPct, changedAreaPct, false
}

// AnnotateFrameJPEG renders a high-contrast, non-obstructive 100px pixel
// coordinate grid, edge coordinate rulers, thumbnail box outlines, and an
// optional red LAST(x,y) click crosshair onto a copy of img and encodes it as
// JPEG. This dramatically improves VLM click coordinate accuracy on desktop UIs.
func AnnotateFrameJPEG(img image.Image, fa FrameAnalysis, lastClick *image.Point) ([]byte, error) {
	if img == nil {
		return nil, fmt.Errorf("vision: nil image")
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	dst := image.NewRGBA(image.Rect(0, 0, w, h))
	draw.Draw(dst, dst.Bounds(), img, b.Min, draw.Src)

	const step = 100
	gridLight := color.RGBA{R: 0, G: 230, B: 255, A: 80}
	gridDark := color.RGBA{R: 0, G: 0, B: 0, A: 80}
	labelBG := color.RGBA{R: 12, G: 16, B: 24, A: 215}
	labelFG := color.RGBA{R: 255, G: 245, B: 110, A: 255}
	thumbColor := color.RGBA{R: 0, G: 225, B: 255, A: 220}

	// Dashed 100px grid lines with dual dark/cyan pixels so lines stay visible
	// on both pure-white Chrome pages and pure-black Spotify windows without
	// obscuring icons or text.
	for x := step; x < w; x += step {
		for y := 0; y < h; y++ {
			if (y/4)%2 == 0 {
				blendPixel(dst, x, y, gridLight)
				if x+1 < w {
					blendPixel(dst, x+1, y, gridDark)
				}
			}
		}
	}
	for y := step; y < h; y += step {
		for x := 0; x < w; x++ {
			if (x/4)%2 == 0 {
				blendPixel(dst, x, y, gridLight)
				if y+1 < h {
					blendPixel(dst, x, y+1, gridDark)
				}
			}
		}
	}

	// Crisp X coordinate ticks along top and bottom edges.
	for x := step; x < w-20; x += step {
		txt := strconv.Itoa(x)
		tw := textWidth(txt, 1)
		drawLabelPill(dst, x-tw/2, 2, txt, 1, labelFG, labelBG)
		drawLabelPill(dst, x-tw/2, h-11, txt, 1, labelFG, labelBG)
	}
	// Crisp Y coordinate ticks along left and right edges.
	for y := step; y < h-12; y += step {
		txt := strconv.Itoa(y)
		tw := textWidth(txt, 1)
		drawLabelPill(dst, 2, y-4, txt, 1, labelFG, labelBG)
		drawLabelPill(dst, w-tw-4, y-4, txt, 1, labelFG, labelBG)
	}

	// Subtle intersection labels every 200px inside the main view so the VLM
	// does not have to trace long lines to the edge.
	interBG := color.RGBA{R: 10, G: 14, B: 20, A: 170}
	interFG := color.RGBA{R: 170, G: 245, B: 255, A: 235}
	mainMaxX := fa.MainRect.Max.X
	mainMaxY := fa.MainRect.Max.Y
	if mainMaxX <= 0 || mainMaxX > w {
		mainMaxX = w
	}
	if mainMaxY <= 0 || mainMaxY > h {
		mainMaxY = h
	}
	for y := 200; y < mainMaxY-24; y += 200 {
		for x := 200; x < mainMaxX-40; x += 200 {
			drawLabelPill(dst, x+3, y+3, fmt.Sprintf("%d,%d", x, y), 1, interFG, interBG)
		}
	}

	// Outline detected display thumbnails so the VLM sees clickable targets
	// and never clicks black padding below them.
	for _, tb := range fa.Thumbnails {
		drawRectOutline(dst, tb.Rect, thumbColor)
		tag := fmt.Sprintf("T%d", tb.Index)
		drawLabelPill(dst, tb.Rect.Min.X+2, tb.Rect.Min.Y+2, tag, 1, color.RGBA{0, 255, 255, 255}, labelBG)
	}

	// Bright red target crosshair at the previous click coordinate so the VLM
	// can visually verify whether its last click hit or missed the button.
	if lastClick != nil && lastClick.X >= 0 && lastClick.X < w && lastClick.Y >= 0 && lastClick.Y < h {
		red := color.RGBA{R: 255, G: 45, B: 45, A: 255}
		white := color.RGBA{R: 255, G: 255, B: 255, A: 255}
		cx, cy := lastClick.X, lastClick.Y
		for d := -16; d <= 16; d++ {
			if d >= -3 && d <= 3 {
				continue
			}
			setThickPixel(dst, cx+d, cy, red)
			setThickPixel(dst, cx, cy+d, red)
		}
		drawCircleOutline(dst, cx, cy, 10, red)
		drawCircleOutline(dst, cx, cy, 11, white)
		tag := fmt.Sprintf("LAST(%d,%d)", cx, cy)
		lx := cx + 14
		ly := cy - 12
		if lx+textWidth(tag, 1)+4 >= w {
			lx = cx - textWidth(tag, 1) - 18
		}
		if ly < 14 {
			ly = cy + 12
		}
		drawLabelPill(dst, lx, ly, tag, 1, white, color.RGBA{R: 190, G: 20, B: 20, A: 235})
	}

	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, dst, &jpeg.Options{Quality: 88}); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func blendPixel(img *image.RGBA, x, y int, c color.RGBA) {
	if x < 0 || y < 0 || x >= img.Bounds().Dx() || y >= img.Bounds().Dy() {
		return
	}
	off := img.PixOffset(x, y)
	a := uint32(c.A)
	inv := 255 - a
	img.Pix[off+0] = uint8((uint32(c.R)*a + uint32(img.Pix[off+0])*inv) / 255)
	img.Pix[off+1] = uint8((uint32(c.G)*a + uint32(img.Pix[off+1])*inv) / 255)
	img.Pix[off+2] = uint8((uint32(c.B)*a + uint32(img.Pix[off+2])*inv) / 255)
	img.Pix[off+3] = 255
}

func setThickPixel(img *image.RGBA, x, y int, c color.RGBA) {
	for dy := 0; dy <= 1; dy++ {
		for dx := 0; dx <= 1; dx++ {
			blendPixel(img, x+dx, y+dy, c)
		}
	}
}

func drawRectOutline(img *image.RGBA, r image.Rectangle, c color.RGBA) {
	for x := r.Min.X; x < r.Max.X; x++ {
		blendPixel(img, x, r.Min.Y, c)
		blendPixel(img, x, r.Max.Y-1, c)
	}
	for y := r.Min.Y; y < r.Max.Y; y++ {
		blendPixel(img, r.Min.X, y, c)
		blendPixel(img, r.Max.X-1, y, c)
	}
}

func drawCircleOutline(img *image.RGBA, cx, cy, radius int, c color.RGBA) {
	steps := radius * 8
	for i := 0; i < steps; i++ {
		ang := 2 * math.Pi * float64(i) / float64(steps)
		x := cx + int(math.Round(float64(radius)*math.Cos(ang)))
		y := cy + int(math.Round(float64(radius)*math.Sin(ang)))
		blendPixel(img, x, y, c)
	}
}

func textWidth(s string, scale int) int {
	if len(s) == 0 {
		return 0
	}
	return len(s)*6*scale - scale
}

func drawLabelPill(img *image.RGBA, x, y int, text string, scale int, fg, bg color.RGBA) {
	tw := textWidth(text, scale)
	th := 7 * scale
	pad := 1
	if x < 1 {
		x = 1
	}
	if y < 1 {
		y = 1
	}
	if x+tw+pad*2 >= img.Bounds().Dx() {
		x = img.Bounds().Dx() - tw - pad*2 - 1
	}
	if y+th+pad*2 >= img.Bounds().Dy() {
		y = img.Bounds().Dy() - th - pad*2 - 1
	}
	for py := y - pad; py < y+th+pad; py++ {
		for px := x - pad; px < x+tw+pad; px++ {
			blendPixel(img, px, py, bg)
		}
	}
	cx := x
	for i := 0; i < len(text); i++ {
		ch := text[i]
		if ch >= 'a' && ch <= 'z' {
			ch -= 'a' - 'A'
		}
		glyph, ok := font5x7[ch]
		if ok {
			for row := 0; row < 7; row++ {
				bits := glyph[row]
				for col := 0; col < 5; col++ {
					if (bits & (1 << (4 - col))) != 0 {
						for sy := 0; sy < scale; sy++ {
							for sx := 0; sx < scale; sx++ {
								blendPixel(img, cx+col*scale+sx, y+row*scale+sy, fg)
							}
						}
					}
				}
			}
		}
		cx += 6 * scale
	}
}

// Minimal 5x7 bitmap font for coordinate grid labels and crosshair tags.
var font5x7 = map[byte][7]uint8{
	'0': {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E},
	'1': {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E},
	'2': {0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F},
	'3': {0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E},
	'4': {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02},
	'5': {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E},
	'6': {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E},
	'7': {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08},
	'8': {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E},
	'9': {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C},
	',': {0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08},
	'(': {0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02},
	')': {0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08},
	'-': {0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00},
	'A': {0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11},
	'L': {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F},
	'S': {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E},
	'T': {0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04},
	' ': {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00},
}
