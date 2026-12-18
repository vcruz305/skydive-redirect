package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"strings"
)

func runAudit(args []string) error {
	fs := flag.NewFlagSet("skydive-redirect audit", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	showAllCmds := fs.Bool("commands", true, "include dispatched computer.commands batches")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}

	path := defaultTracePath
	if fs.NArg() > 0 {
		path = fs.Arg(0)
	}
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("open audit log %q: %w", path, err)
	}
	defer f.Close()

	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	printed := 0
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var rec struct {
			TS    string          `json:"ts"`
			Dir   string          `json:"dir"`
			Kind  string          `json:"kind"`
			Event json.RawMessage `json:"event"`
		}
		if json.Unmarshal([]byte(line), &rec) != nil {
			continue
		}
		ts := rec.TS
		if len(ts) >= 23 {
			ts = ts[11:23]
		}

		switch rec.Dir {
		case "meta":
			var ev map[string]any
			if json.Unmarshal(rec.Event, &ev) != nil {
				continue
			}
			typ, _ := ev["type"].(string)
			switch typ {
			case "voice_transcript":
				fmt.Printf("[%s] VOICE  (%vms): %q\n", ts, ev["stt_ms"], ev["text"])
				printed++
			case "picture_geometry":
				fmt.Printf("[%s] SCREEN %vx%v active=Display %v coords=%v thumbs=%v\n",
					ts, ev["width"], ev["height"], ev["active_display"], ev["coord_space"], ev["thumbnails"])
				printed++
			case "llm_step":
				fmt.Printf("[%s] STEP %-2v (%vms) disp=%v front=%q diff=%v%% done=%v fallback=%v label=%q raw=%v\n",
					ts, ev["step"], ev["llm_ms"], ev["active_display"], ev["frontmost_app"],
					ev["frame_diff_area"], ev["done"], ev["parse_fallback"], ev["label"], ev["raw_actions"])
				printed++
			}
		case "out":
			if !*showAllCmds {
				continue
			}
			var ev struct {
				Type     string `json:"type"`
				BatchSeq int    `json:"batch_seq"`
				Updates  []struct {
					Command map[string]any `json:"command"`
				} `json:"updates"`
			}
			if json.Unmarshal(rec.Event, &ev) != nil || ev.Type != "computer.commands" {
				continue
			}
			cmds := make([]map[string]any, 0, len(ev.Updates))
			for _, u := range ev.Updates {
				cmds = append(cmds, u.Command)
			}
			b, _ := json.Marshal(cmds)
			fmt.Printf("[%s] EXEC   batch=%d %s\n", ts, ev.BatchSeq, string(b))
			printed++
		case "in":
			var ev struct {
				Type    string `json:"type"`
				Text    string `json:"text"`
				Results []struct {
					CommandID string `json:"command_id"`
					Status    string `json:"status"`
					Code      string `json:"code"`
				} `json:"results"`
			}
			if json.Unmarshal(rec.Event, &ev) != nil {
				continue
			}
			if ev.Type == "input.text.append" {
				fmt.Printf("[%s] TEXT   %q\n", ts, ev.Text)
				printed++
			} else if ev.Type == "session.close" {
				fmt.Printf("[%s] CLOSE  client closed session\n", ts)
				printed++
			} else if ev.Type == "computer.command.results" {
				for _, r := range ev.Results {
					if r.Status != "succeeded" {
						fmt.Printf("[%s] RESULT %s status=%s code=%s\n", ts, r.CommandID, r.Status, r.Code)
						printed++
					}
				}
			}
		}
	}
	if err := sc.Err(); err != nil {
		return err
	}
	if printed == 0 {
		fmt.Printf("(no audit events found in %s)\n", path)
	}
	return nil
}
