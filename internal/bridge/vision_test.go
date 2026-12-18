package bridge

import (
	"bytes"
	"context"
	"encoding/json"
	"image"
	"image/color"
	"image/draw"
	"image/jpeg"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/vcruz305/skydive-redirect/internal/protocol"
)

const testThreeDisplayCtx = "Display IDs in thumbnail order (left,top,right,bottom in desktop points):\n" +
	"1=(0,0,1728,1117) SIZE=10.9\n" +
	"2=(-1640,-1440,920,0) SIZE=8.4\n" +
	"3=(924,-1440,3484,0) SIZE=8.4\n" +
	`Default save folder: "~/Documents/Skydive"`

func makeSyntheticComposite(w, h, mainW int, thumbs []image.Rectangle, mainFill color.RGBA) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	// Black background (strip padding).
	draw.Draw(img, img.Bounds(), &image.Uniform{color.RGBA{0, 0, 0, 255}}, image.Point{}, draw.Src)
	// Main display view.
	draw.Draw(img, image.Rect(0, 0, mainW, h), &image.Uniform{mainFill}, image.Point{}, draw.Src)
	// Secondary display thumbnails.
	for _, r := range thumbs {
		draw.Draw(img, r, &image.Uniform{color.RGBA{60, 120, 180, 255}}, image.Point{}, draw.Src)
	}
	return img
}

func encodeTestJPEG(t *testing.T, img image.Image) []byte {
	t.Helper()
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, img, &jpeg.Options{Quality: 85}); err != nil {
		t.Fatalf("jpeg.Encode: %v", err)
	}
	return buf.Bytes()
}

func TestAnalyzeFrameMultiDisplaySwitchesAndThumbnails(t *testing.T) {
	// Case 1: Display 1 (1728x1117, 16:10) active -> live composite 1056x608.
	thumbs1 := []image.Rectangle{
		image.Rect(946, 12, 1052, 74),
		image.Rect(946, 84, 1052, 146),
	}
	img1 := makeSyntheticComposite(1056, 608, 940, thumbs1, color.RGBA{30, 35, 45, 255})
	fa1 := AnalyzeFrame(img1, testThreeDisplayCtx)
	if fa1.ActiveDisplayID != 1 {
		t.Fatalf("Display 1 active: got ActiveDisplayID=%d, want 1", fa1.ActiveDisplayID)
	}
	if fa1.MainRect.Dx() != 941 || fa1.MainRect.Dy() != 608 {
		t.Fatalf("Display 1 MainRect=%v, want 941x608", fa1.MainRect)
	}
	if len(fa1.Thumbnails) != 2 {
		t.Fatalf("Display 1 thumbnails=%d, want 2 (%+v)", len(fa1.Thumbnails), fa1.Thumbnails)
	}
	if !fa1.Thumbnails[0].Center.In(thumbs1[0]) || !fa1.Thumbnails[1].Center.In(thumbs1[1]) {
		t.Fatalf("thumbnail centers outside rects: got %+v", fa1.Thumbnails)
	}

	// Case 2: Display 2 (2560x1440, 16:9) active -> live composite 1184x604 with all 3 thumbnails in strip.
	thumbs2 := []image.Rectangle{
		image.Rect(1080, 10, 1180, 74),
		image.Rect(1080, 84, 1180, 148),
		image.Rect(1080, 158, 1180, 222),
	}
	img2 := makeSyntheticComposite(1184, 604, 1074, thumbs2, color.RGBA{25, 25, 25, 255})
	fa2 := AnalyzeFrame(img2, testThreeDisplayCtx)
	if fa2.ActiveDisplayID != 2 {
		t.Fatalf("Display 2 active: got ActiveDisplayID=%d, want 2", fa2.ActiveDisplayID)
	}
	if fa2.MainRect.Dx() != 1074 || fa2.MainRect.Dy() != 604 {
		t.Fatalf("Display 2 MainRect=%v, want 1074x604", fa2.MainRect)
	}
	if len(fa2.Thumbnails) != 3 {
		t.Fatalf("Display 2 thumbnails=%d, want 3 (%+v)", len(fa2.Thumbnails), fa2.Thumbnails)
	}
	if fa2.Thumbnails[0].DisplayID != 1 || fa2.Thumbnails[0].IsActive ||
		fa2.Thumbnails[1].DisplayID != 2 || !fa2.Thumbnails[1].IsActive ||
		fa2.Thumbnails[2].DisplayID != 3 || fa2.Thumbnails[2].IsActive {
		t.Fatalf("unexpected thumbnail DisplayID/IsActive mapping: %+v", fa2.Thumbnails)
	}
	note2 := FormatPictureGeometryNote(fa2, true)
	if !strings.Contains(note2, "1184x604") || !strings.Contains(note2, "0..1073") ||
		!strings.Contains(note2, "Thumbnail T2 = Display 2 (CURRENTLY ACTIVE") ||
		!strings.Contains(note2, "Thumbnail T1 = Display 1:") {
		t.Fatalf("unexpected Display 2 geometry note:\n%s", note2)
	}
}

func TestDragAppendsReleaseAndInspectBatchResultsHandlesUserInterrupt(t *testing.T) {
	dragCmds, dropped := normalizeActionsWithDropped([]map[string]any{
		{"type": "drag", "from_x": 100, "from_y": 200, "to_x": 400, "to_y": 500},
		{"type": "bogus_unknown_action", "foo": "bar"},
	})
	if dropped != 1 {
		t.Fatalf("dropped=%d, want 1", dropped)
	}
	wantTypes := []string{"computer.move", "computer.drag", "computer.move", "computer.release"}
	if len(dragCmds) != len(wantTypes) {
		t.Fatalf("drag cmds=%+v, want %v", dragCmds, wantTypes)
	}
	for i, wt := range wantTypes {
		if dragCmds[i]["type"] != wt {
			t.Fatalf("dragCmds[%d]=%v, want %s", i, dragCmds[i], wt)
		}
	}

	raw := []byte(`[
		{"results":[{"command_id":"cmd_1_1","status":"succeeded"}]},
		{"results":[{"command_id":"cmd_1_2","status":"failed","code":"execution_failed"}]},
		{"results":[{"command_id":"cmd_1_3","status":"skipped","code":"stale_context"}]},
		{"results":[{"command_id":"cmd_1_4","status":"interrupted","code":"user_input"}]}
	]`)
	sum := inspectBatchResults(raw)
	if sum.Succeeded != 1 || len(sum.Failed) != 1 || sum.SkippedStale != 1 || !sum.UserInterrupted {
		t.Fatalf("unexpected batch result summary: %+v", sum)
	}
}

func TestNormalized1000AndCropZoomRoundTrip(t *testing.T) {
	thumbs := []image.Rectangle{
		image.Rect(1080, 10, 1180, 74),
		image.Rect(1080, 84, 1180, 148),
		image.Rect(1080, 158, 1180, 222),
	}
	img := makeSyntheticComposite(1184, 604, 1074, thumbs, color.RGBA{22, 22, 24, 255})
	fa := AnalyzeFrame(img, testThreeDisplayCtx)

	// 1. Geometry note uses 0..1000 scale and normalized thumbnail centers.
	note := FormatPictureGeometryNoteForSpace(fa, false, CoordNormalized1000)
	if !strings.Contains(note, "0..1000") || !strings.Contains(note, "x=954") || !strings.Contains(note, "CURRENTLY ACTIVE") {
		t.Fatalf("unexpected normalized_1000 geometry note:\n%s", note)
	}

	// 2. Edge 1000,1000 clamps strictly inside w-1,h-1 (never off-picture).
	ex, ey := MapModelCoordToPicture(1000, 1000, 1184, 604, CoordNormalized1000, nil, 0, 0)
	if ex != 1183 || ey != 603 {
		t.Fatalf("edge (1000,1000) mapped to (%d,%d), want (1183,603)", ex, ey)
	}

	// 3. Crop around normalized (454, 930) (~pixel 537, 562), upscale 2x, and
	// verify mapping zoomed point back to full-screen recovers the target pixel.
	rect, ok := ComputeZoomRect(fa, map[string]any{"type": "zoom", "x": 454, "y": 930}, CoordNormalized1000)
	if !ok {
		t.Fatalf("ComputeZoomRect returned ok=false")
	}
	cropJPG, zw, zh, err := CropAndZoomJPEG(img, rect)
	if err != nil {
		t.Fatalf("CropAndZoomJPEG: %v", err)
	}
	if zw != rect.Dx()*2 || zh != rect.Dy()*2 {
		t.Fatalf("zoomed dims=%dx%d, want %dx%d", zw, zh, rect.Dx()*2, rect.Dy()*2)
	}
	if _, err := jpeg.Decode(bytes.NewReader(cropJPG)); err != nil {
		t.Fatalf("decode zoomed jpeg: %v", err)
	}
	// Target (537, 562) normalized inside rect:
	nx := float64(537-rect.Min.X) * 1000.0 / float64(rect.Dx())
	ny := float64(562-rect.Min.Y) * 1000.0 / float64(rect.Dy())
	mx, my := MapModelCoordToPicture(nx, ny, 1184, 604, CoordNormalized1000, &rect, zw, zh)
	if mx != 537 || my != 562 {
		t.Fatalf("zoom round-trip got (%d,%d), want (537,562)", mx, my)
	}

	// 4. Relative computer.move offsets must NOT be rescaled.
	relActions := []map[string]any{
		{"type": "computer.move", "x": map[string]any{"relative": -25.0}, "y": map[string]any{"relative": 15.0}},
	}
	scaleActionsToPicture(relActions, fa, CoordNormalized1000, &rect, zw, zh)
	if relActions[0]["x"].(map[string]any)["relative"] != -25.0 {
		t.Fatalf("relative move was mutated: %+v", relActions[0])
	}
}

func TestEndToEndNormalized1000ZoomThenClickMapsFullScreenPixels(t *testing.T) {
	img := makeSyntheticComposite(1184, 604, 1074,
		[]image.Rectangle{
			image.Rect(1080, 10, 1180, 74),
			image.Rect(1080, 84, 1180, 148),
			image.Rect(1080, 158, 1180, 222),
		},
		color.RGBA{20, 20, 22, 255},
	)
	frameJPG := encodeTestJPEG(t, img)

	var mu sync.Mutex
	call := 0
	var req2Body string
	mockServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/v1/models" {
			_, _ = w.Write([]byte(`{"data":[{"id":"test-vlm"}]}`))
			return
		}
		var bodyMap map[string]any
		_ = json.NewDecoder(r.Body).Decode(&bodyMap)
		rawBody, _ := json.Marshal(bodyMap)

		mu.Lock()
		call++
		n := call
		if n == 2 {
			req2Body = string(rawBody)
		}
		mu.Unlock()

		var reply string
		switch n {
		case 1:
			// Step 0: request a 2x zoom centered at normalized (500, 500) -> pixel (592, 302).
			reply = `{"label":"Zooming in on center","actions":[{"type":"zoom","x":500,"y":500}],"done":false}`
		case 2:
			// Step 1 (zoomed view): click exact center (500, 500) of the zoom crop -> maps back to ~(592, 302)!
			reply = `{"label":"Clicking target","actions":[{"type":"click","x":500,"y":500}],"done":true}`
		default:
			reply = `{"label":"Done","actions":[{"type":"stop"}],"done":true}`
		}
		resp, _ := json.Marshal(map[string]any{
			"choices": []map[string]any{
				{"message": map[string]any{"role": "assistant", "content": reply}},
			},
		})
		_, _ = w.Write(resp)
	}))
	defer mockServer.Close()

	ft := &fakeTransport{frames: [][]byte{frameJPG}}
	sess := NewSession("sess_zoom", ft, Config{
		OpenAIBaseURL:    mockServer.URL + "/v1",
		VisionMode:       VisionOn,
		CoordSpace:       CoordNormalized1000,
		MaxSteps:         6,
		SessionOpenDelay: -1,
		Bootstrap:        protocol.SessionBootstrap{Context: testThreeDisplayCtx},
	})
	defer sess.Close()
	sess.HandleOpen(context.Background())

	go func() {
		seen := 0
		for {
			time.Sleep(5 * time.Millisecond)
			if sess.isClosed() {
				return
			}
			msgs := ft.rawSnapshot()
			for ; seen < len(msgs); seen++ {
				var ev struct {
					Type     string `json:"type"`
					BatchSeq int    `json:"batch_seq"`
					Updates  []struct {
						CommandID string `json:"command_id"`
					} `json:"updates"`
				}
				if json.Unmarshal(msgs[seen], &ev) != nil || ev.Type != "computer.commands" {
					continue
				}
				for _, u := range ev.Updates {
					res, _ := json.Marshal(map[string]any{
						"type":      "computer.command.results",
						"batch_seq": ev.BatchSeq,
						"results":   []map[string]any{{"command_id": u.CommandID, "status": "succeeded"}},
					})
					sess.HandleMessage(context.Background(), res)
				}
			}
		}
	}()

	inMsg, _ := json.Marshal(map[string]any{"type": "input.text.append", "event_id": "ez1", "text": "Click the center button"})
	sess.HandleMessage(context.Background(), inMsg)

	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		sess.mu.Lock()
		memLen := len(sess.turnMemory)
		sess.mu.Unlock()
		if memLen >= 1 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}

	mu.Lock()
	r2 := req2Body
	mu.Unlock()
	if !strings.Contains(r2, "ZOOMED VIEW ACTIVE") {
		t.Fatalf("step 1 missing ZOOMED VIEW ACTIVE prompt")
	}

	// Exactly ONE computer.commands batch should have been sent (step 0 zoom sent zero wire commands),
	// and its computer.move should land at full-screen pixel ~(592, 302) (center of 1184x604).
	cmdBatches := 0
	var gotX, gotY float64
	foundMove := false
	for _, raw := range ft.rawSnapshot() {
		var ev struct {
			Type    string `json:"type"`
			Updates []struct {
				Command map[string]any `json:"command"`
			} `json:"updates"`
		}
		if json.Unmarshal(raw, &ev) != nil || ev.Type != "computer.commands" {
			continue
		}
		cmdBatches++
		for _, u := range ev.Updates {
			if u.Command["type"] == "computer.move" {
				if xm, ok := u.Command["x"].(map[string]any); ok {
					gotX, _ = numberOr(xm["absolute"])
				}
				if ym, ok := u.Command["y"].(map[string]any); ok {
					gotY, _ = numberOr(ym["absolute"])
				}
				foundMove = true
			}
		}
	}
	if cmdBatches != 1 || !foundMove {
		t.Fatalf("expected 1 command batch with computer.move, got batches=%d foundMove=%v", cmdBatches, foundMove)
	}
	if gotX < 590 || gotX > 594 || gotY < 300 || gotY > 304 {
		t.Fatalf("zoomed click mapped to (%.0f, %.0f), want ~(592, 302)", gotX, gotY)
	}
}

func TestResizeImageToJPEGPreservesAspectAndShrinksFast(t *testing.T) {
	img := makeSyntheticComposite(1184, 604, 1074, nil, color.RGBA{24, 24, 28, 255})
	resized, err := ResizeImageToJPEG(img, 832, 84)
	if err != nil {
		t.Fatalf("ResizeImageToJPEG: %v", err)
	}
	cfg, err := jpeg.DecodeConfig(bytes.NewReader(resized))
	if err != nil {
		t.Fatalf("DecodeConfig: %v", err)
	}
	if cfg.Width != 832 || cfg.Height != 424 {
		t.Fatalf("resized dims=%dx%d, want 832x424", cfg.Width, cfg.Height)
	}
	// Already <= maxWidth returns nil so caller reuses original bytes.
	if same, err := ResizeImageToJPEG(img, 1400, 84); err != nil || same != nil {
		t.Fatalf("expected nil when already <= maxWidth, got len=%d err=%v", len(same), err)
	}
}

func TestMatchActiveThumbnailDisambiguatesIdenticalResolutionDisplays(t *testing.T) {
	// Display 2 and Display 3 are BOTH 2560x1440 (16:9). Paint MainRect and
	// Thumbnail 3 with the same green color while T1=blue and T2=red;
	// AnalyzeFrame must pick ActiveDisplayID == 3, not Display 2.
	img := image.NewRGBA(image.Rect(0, 0, 1184, 604))
	draw.Draw(img, img.Bounds(), &image.Uniform{color.RGBA{0, 0, 0, 255}}, image.Point{}, draw.Src)
	draw.Draw(img, image.Rect(0, 0, 1074, 604), &image.Uniform{color.RGBA{40, 180, 90, 255}}, image.Point{}, draw.Src)
	draw.Draw(img, image.Rect(1080, 10, 1180, 74), &image.Uniform{color.RGBA{40, 80, 200, 255}}, image.Point{}, draw.Src)
	draw.Draw(img, image.Rect(1080, 84, 1180, 148), &image.Uniform{color.RGBA{190, 40, 40, 255}}, image.Point{}, draw.Src)
	draw.Draw(img, image.Rect(1080, 158, 1180, 222), &image.Uniform{color.RGBA{40, 180, 90, 255}}, image.Point{}, draw.Src)

	fa := AnalyzeFrame(img, testThreeDisplayCtx)
	if fa.ActiveDisplayID != 3 {
		t.Fatalf("expected ActiveDisplayID=3 via thumbnail visual match, got %d", fa.ActiveDisplayID)
	}
	if !fa.Thumbnails[2].IsActive || fa.Thumbnails[1].IsActive {
		t.Fatalf("expected T3 active and T2 inactive, got %+v", fa.Thumbnails)
	}

	// Verify FormatDisplayWindowsNote places Spotify (-953,-1219) on Display 2 with exact T2 coords!
	wins := []WindowInfo{
		{Owner: "Spotify", X: -953, Y: -1219, W: 800, H: 600, ZOrder: 0},
		{Owner: "Google Chrome", X: 32, Y: 33, W: 1700, H: 1050, ZOrder: 1},
		{Owner: "Mail", X: 1200, Y: -1200, W: 900, H: 600, ZOrder: 2},
	}
	note, front := FormatDisplayWindowsNote(wins, testThreeDisplayCtx, fa, CoordNormalized1000)
	if front != "Spotify" {
		t.Fatalf("frontmost=%q, want Spotify", front)
	}
	if !strings.Contains(note, "Display 2 (click Thumbnail T2 at x=954, y=190 to view): Spotify [FRONTMOST]") {
		t.Fatalf("unexpected window map note:\n%s", note)
	}
	// Verify live CoreGraphics ListOSWindows runs cleanly without panic.
	_ = ListOSWindows()
	if !strings.Contains(note, "Display 3 (ACTIVE in main view): Mail") {
		t.Fatalf("expected Display 3 active with Mail:\n%s", note)
	}
	if !strings.Contains(note, "Display 1 (click Thumbnail T1 at") || !strings.Contains(note, "Google Chrome") {
		t.Fatalf("expected Display 1 with Google Chrome:\n%s", note)
	}
}

func TestLlamaCppReasoningEffortAndVoiceCoalesceFilter(t *testing.T) {
	s := &Session{cfg: Config{ReasoningEffort: "off"}, modelOwner: "llamacpp"}
	if got := s.effectiveReasoningEffort(); got != "none" {
		t.Fatalf("llamacpp off -> %q, want none", got)
	}
	s2 := &Session{cfg: Config{ReasoningEffort: "off"}, modelOwner: "vllm"}
	if got := s2.effectiveReasoningEffort(); got != "off" {
		t.Fatalf("vllm off -> %q, want off", got)
	}
	if shouldCoalesceVoice("Rich.", "Open up Spotify.") {
		t.Fatal("1-word noise artifact should not coalesce onto fresh Open command")
	}
	if !shouldCoalesceVoice("Open up the Notes app.", "And create a new note.") {
		t.Fatal("multi-clause dictation should coalesce")
	}
	if !shouldCoalesceVoice("Open up the.", "Old church basement and press play.") {
		t.Fatal("incomplete phrase + continuation should coalesce")
	}

	// Multiline text must expand '\n' into real computer.press("return") keystrokes
	// so Apple Notes and other Cocoa apps reliably insert line breaks.
	ml := normalizeActions([]map[string]any{
		{"type": "text", "text": "Todo List\n- Buy milk\n- Call mom"},
	})
	if len(ml) != 5 ||
		ml[0]["type"] != "computer.text" || ml[0]["text"] != "Todo List" ||
		ml[1]["type"] != "computer.press" || ml[1]["key"] != "return" ||
		ml[2]["text"] != "- Buy milk" ||
		ml[3]["type"] != "computer.press" || ml[3]["key"] != "return" ||
		ml[4]["text"] != "- Call mom" {
		t.Fatalf("unexpected multiline expansion: %+v", ml)
	}
}

func TestAnnotateFrameJPEGDrawsGridAndLastClickCrosshair(t *testing.T) {
	thumbs := []image.Rectangle{image.Rect(1080, 10, 1180, 74)}
	img := makeSyntheticComposite(1184, 604, 1074, thumbs, color.RGBA{24, 24, 24, 255})
	fa := AnalyzeFrame(img, testThreeDisplayCtx)
	pt := image.Pt(453, 382)

	out, err := AnnotateFrameJPEG(img, fa, &pt)
	if err != nil {
		t.Fatalf("AnnotateFrameJPEG: %v", err)
	}
	decoded, err := jpeg.Decode(bytes.NewReader(out))
	if err != nil {
		t.Fatalf("jpeg.Decode annotated: %v", err)
	}
	if decoded.Bounds().Dx() != 1184 || decoded.Bounds().Dy() != 604 {
		t.Fatalf("annotated dims=%v, want 1184x604", decoded.Bounds())
	}
	// Verify bright red crosshair pixel was rendered right next to lastClick.
	c := decoded.At(453+8, 382)
	r, g, b, _ := c.RGBA()
	if (r>>8) < 160 || (g>>8) > 100 || (b>>8) > 100 {
		t.Fatalf("expected red crosshair at (461,382), got rgb=(%d,%d,%d)", r>>8, g>>8, b>>8)
	}
}

func TestFrameDiffDetectsIdenticalSmallLargeAndResize(t *testing.T) {
	imgA := makeSyntheticComposite(1056, 608, 940, nil, color.RGBA{40, 40, 40, 255})
	imgB := makeSyntheticComposite(1056, 608, 940, nil, color.RGBA{40, 40, 40, 255})

	mad, area, resized := FrameDiff(imgA, imgB)
	if mad != 0 || area != 0 || resized {
		t.Fatalf("identical frames: got mad=%.2f area=%.2f resized=%v", mad, area, resized)
	}

	// Draw a big bright window across half the main view.
	draw.Draw(imgB, image.Rect(100, 100, 700, 500), &image.Uniform{color.RGBA{220, 220, 220, 255}}, image.Point{}, draw.Src)
	mad2, area2, resized2 := FrameDiff(imgA, imgB)
	if resized2 || mad2 < 10 || area2 < 20 {
		t.Fatalf("large change: got mad=%.2f area=%.2f resized=%v", mad2, area2, resized2)
	}

	// Switch resolution to Display 2 (1184x604).
	imgC := makeSyntheticComposite(1184, 604, 1074, nil, color.RGBA{40, 40, 40, 255})
	mad3, area3, resized3 := FrameDiff(imgA, imgC)
	if !resized3 || mad3 != 100 || area3 != 100 {
		t.Fatalf("resized frames: got mad=%.2f area=%.2f resized=%v", mad3, area3, resized3)
	}
}

func TestNormalizeActionsDoubleClickRightClickAndKeyAliases(t *testing.T) {
	got := normalizeActions([]map[string]any{
		{"type": "double_click", "x": 200, "y": 300},
		{"type": "right_click", "x": 150, "y": 160},
		{"type": "click", "x": 50, "y": 60, "clicks": 2},
		{"type": "press", "key": "spacebar"},
		{"type": "press", "key": "arrow_up"},
		{"type": "hotkey", "name": "⌘+space"},
	})

	var types []string
	for _, cmd := range got {
		types = append(types, strOr(cmd["type"], ""))
	}
	wantPrefix := []string{
		"computer.move", "computer.click", "computer.sleep", "computer.click",
		"computer.move", "computer.click",
		"computer.move", "computer.click", "computer.sleep", "computer.click",
		"computer.press", "computer.press",
		"computer.hold", "computer.press", "computer.release",
	}
	if len(types) != len(wantPrefix) {
		t.Fatalf("normalized len=%d (%v), want %d (%v)", len(types), types, len(wantPrefix), wantPrefix)
	}
	for i := range wantPrefix {
		if types[i] != wantPrefix[i] {
			t.Fatalf("cmd[%d]=%q, want %q (all=%v)", i, types[i], wantPrefix[i], types)
		}
	}
	if got[5]["button"] != "right" {
		t.Fatalf("right_click button=%v, want right", got[5]["button"])
	}
	if got[10]["key"] != "space" || got[11]["key"] != "up" {
		t.Fatalf("key aliases failed: got[10]=%v got[11]=%v", got[10], got[11])
	}
	if got[12]["key"] != "cmd" || got[13]["key"] != "space" {
		t.Fatalf("⌘+space expansion failed: %v %v", got[12], got[13])
	}

	// Verify loose VLM schemas observed in live traces never get silently dropped.
	loose := normalizeActions([]map[string]any{
		{"type": "hotkey", "key": "cmd+space"},
		{"type": "sleep", "key": "ms:400"},
		{"type": "text", "key": "Spotify"},
		{"type": "sleep", "duration": "1.2s"},
		{"type": "click", "coordinate": []any{537, 562}},
		{"type": "click", "key": "450,300"},
	})
	if len(loose) != 10 {
		t.Fatalf("loose normalization len=%d (%+v), want 10", len(loose), loose)
	}
	if loose[3]["ms"] != 400.0 {
		t.Fatalf("sleep ms:400 -> %v, want 400", loose[3]["ms"])
	}
	if loose[4]["type"] != "computer.text" || loose[4]["text"] != "Spotify" {
		t.Fatalf("text key:Spotify -> %v", loose[4])
	}
	if loose[5]["ms"] != 1200.0 {
		t.Fatalf("sleep 1.2s -> %v, want 1200", loose[5]["ms"])
	}
	if loose[6]["type"] != "computer.move" || loose[8]["type"] != "computer.move" {
		t.Fatalf("coordinate/key click did not expand move: %+v", loose[6:])
	}
}

func TestSessionMemoryDuplicateSpotlightBlockedAndStuckClickWarned(t *testing.T) {
	frameJPG := encodeTestJPEG(t, makeSyntheticComposite(1056, 608, 940,
		[]image.Rectangle{image.Rect(946, 12, 1052, 74)}, color.RGBA{28, 30, 36, 255}))

	var mu sync.Mutex
	var seenBodies []string
	call := 0
	mockServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/v1/models" {
			_, _ = w.Write([]byte(`{"data":[{"id":"test-vlm"}]}`))
			return
		}
		var reqBody map[string]any
		_ = json.NewDecoder(r.Body).Decode(&reqBody)
		rawBody, _ := json.Marshal(reqBody)

		mu.Lock()
		seenBodies = append(seenBodies, string(rawBody))
		call++
		n := call
		mu.Unlock()

		var reply string
		switch n {
		case 1:
			// Turn 1: launch Spotify via Spotlight and finish.
			reply = `{"label":"Launching Spotify","actions":[{"type":"hotkey","name":"cmd+space"},{"type":"text","text":"Spotify"},{"type":"press","key":"return"}],"done":true}`
		case 2:
			// Turn 2 step 0: mistakenly tries to launch Spotify via Spotlight AGAIN (must be BLOCKED!).
			reply = `{"label":"Opening Spotify again","actions":[{"type":"hotkey","name":"cmd+space"},{"type":"text","text":"Spotify"},{"type":"press","key":"return"}],"done":false}`
		case 3:
			// Turn 2 step 1: emits broken/truncated JSON (must trigger 1 JSON-repair retry!).
			reply = `{"label":"Oops truncated`
		case 4:
			// JSON-repair reply: clicks (498, 35).
			reply = `{"label":"Clicking play","actions":[{"type":"click","x":498,"y":35}],"done":false}`
		case 5:
			// Turn 2 step 2: clicks same dead pixel (498, 35) a second time.
			reply = `{"label":"Clicking play again","actions":[{"type":"click","x":498,"y":35}],"done":false}`
		default:
			// Turn 2 step 3 (after stuck warning): presses space and finishes.
			reply = `{"label":"Pressing space to play","actions":[{"type":"press","key":"space"}],"done":true}`
		}
		resp, _ := json.Marshal(map[string]any{
			"choices": []map[string]any{
				{"message": map[string]any{"role": "assistant", "content": reply}},
			},
		})
		_, _ = w.Write(resp)
	}))
	defer mockServer.Close()

	ft := &fakeTransport{frames: [][]byte{frameJPG}}
	sess := NewSession("sess_adv", ft, Config{
		OpenAIBaseURL:    mockServer.URL + "/v1",
		VisionMode:       VisionOn,
		MaxSteps:         8,
		SessionOpenDelay: -1,
		Bootstrap:        protocol.SessionBootstrap{Context: testThreeDisplayCtx},
	})
	defer sess.Close()
	sess.HandleOpen(context.Background())

	// Auto-reply succeeded for every emitted computer.commands batch.
	go func() {
		seen := 0
		for {
			time.Sleep(5 * time.Millisecond)
			if sess.isClosed() {
				return
			}
			msgs := ft.rawSnapshot()
			for ; seen < len(msgs); seen++ {
				var ev struct {
					Type     string `json:"type"`
					BatchSeq int    `json:"batch_seq"`
					Updates  []struct {
						CommandID string `json:"command_id"`
					} `json:"updates"`
				}
				if json.Unmarshal(msgs[seen], &ev) != nil || ev.Type != "computer.commands" {
					continue
				}
				for _, u := range ev.Updates {
					res, _ := json.Marshal(map[string]any{
						"type":      "computer.command.results",
						"batch_seq": ev.BatchSeq,
						"results":   []map[string]any{{"command_id": u.CommandID, "status": "succeeded"}},
					})
					sess.HandleMessage(context.Background(), res)
				}
			}
		}
	}()

	// Run Turn 1 ("Open Spotify") and wait for turn completion.
	turn1Input, _ := json.Marshal(map[string]any{"type": "input.text.append", "event_id": "e1", "text": "Open Spotify"})
	sess.HandleMessage(context.Background(), turn1Input)

	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		mu.Lock()
		n := call
		mu.Unlock()
		if n >= 1 {
			sess.mu.Lock()
			memLen := len(sess.turnMemory)
			sess.mu.Unlock()
			if memLen >= 1 {
				break
			}
		}
		time.Sleep(10 * time.Millisecond)
	}

	// Run Turn 2 ("Press play") and wait for completion.
	turn2Input, _ := json.Marshal(map[string]any{"type": "input.text.append", "event_id": "e2", "text": "Press play"})
	sess.HandleMessage(context.Background(), turn2Input)

	deadline = time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		mu.Lock()
		n := call
		mu.Unlock()
		if n >= 6 {
			sess.mu.Lock()
			memLen := len(sess.turnMemory)
			sess.mu.Unlock()
			if memLen >= 2 {
				break
			}
		}
		time.Sleep(10 * time.Millisecond)
	}

	mu.Lock()
	bodies := append([]string(nil), seenBodies...)
	mu.Unlock()

	if len(bodies) < 6 {
		t.Fatalf("expected 6 LLM calls, got %d", len(bodies))
	}
	// Verify Desktop context was NOT duplicated in system prompt.
	if c := strings.Count(bodies[0], "Display IDs in thumbnail order"); c != 1 {
		t.Fatalf("expected Desktop context once in system prompt, found %d times", c)
	}
	// Verify Turn 2 received session memory from Turn 1.
	if !strings.Contains(bodies[1], "Recent session history") || !strings.Contains(bodies[1], "Open Spotify") {
		t.Fatalf("Turn 2 missing session memory from Turn 1")
	}
	// Verify Turn 2 received BLOCKED duplicate Spotlight launch message (call 3).
	if !strings.Contains(bodies[2], "BLOCKED duplicate Spotlight launch") {
		t.Fatalf("Turn 2 step 1 missing BLOCKED duplicate Spotlight warning")
	}
	// Verify broken JSON triggered repair prompt (call 4).
	if !strings.Contains(bodies[3], "not valid JSON") {
		t.Fatalf("expected JSON repair retry on call 4")
	}
	// Verify stuck-click warning fired after two identical unchanged clicks (call 6).
	if !strings.Contains(bodies[5], "already clicked near that same spot") {
		t.Fatalf("expected stuck-click warning on call 6")
	}

	// Verify only ONE Spotlight "Spotify" text command was ever emitted on the wire!
	spotifyTextCount := 0
	for _, raw := range ft.rawSnapshot() {
		if strings.Contains(string(raw), `"type":"computer.text"`) && strings.Contains(string(raw), `"Spotify"`) {
			spotifyTextCount++
		}
	}
	if spotifyTextCount != 1 {
		t.Fatalf("expected exactly 1 Spotlight Spotify command on wire (duplicate blocked), got %d", spotifyTextCount)
	}
}
