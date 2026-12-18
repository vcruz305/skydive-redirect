package protocol

import (
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"sort"
	"strconv"
	"time"
)

// defaultStatsigGates are enabled unconditionally by the emulator.
var defaultStatsigGates = []string{
	"skydive-instant-typing",
	"skydive-onboarding",
	"skydive-session-end-reconnect",
	"skydive-recordings",
	"macos-mac-parity-spinner",
}

// StatsigDJB2 returns the decimal unsigned 32-bit djb2 hash Statsig uses for
// gate name keys. Seeds from zero and folds with (h<<5)-h+c.
func StatsigDJB2(s string) string {
	var h uint32 = 0
	for i := 0; i < len(s); i++ {
		h = (h << 5) - h + uint32(s[i])
	}
	return strconv.FormatUint(uint64(h), 10)
}

// StatsigSHA256Base64 returns the base64 (std encoding) SHA-256 of s, the other
// key form Statsig clients look up gates by.
func StatsigSHA256Base64(s string) string {
	sum := sha256.Sum256([]byte(s))
	return base64.StdEncoding.EncodeToString(sum[:])
}

type statsigGate struct {
	Name               string `json:"name"`
	Value              bool   `json:"value"`
	RuleID             string `json:"rule_id"`
	SecondaryExposures []any  `json:"secondary_exposures"`
	IDType             string `json:"id_type"`
}

type statsigInitialize struct {
	HasUpdates     bool                   `json:"has_updates"`
	Time           int64                  `json:"time"`
	DynamicConfigs map[string]any         `json:"dynamic_configs"`
	LayerConfigs   map[string]any         `json:"layer_configs"`
	FeatureGates   map[string]statsigGate `json:"feature_gates"`
}

// BuildStatsigInitializeResponse builds the ab.chatgpt.com /v1/initialize body
// with every default gate plus extraGates, keyed by both SHA-256 base64 and
// djb2 decimal forms.
func BuildStatsigInitializeResponse(extraGates []string) []byte {
	gates := make(map[string]statsigGate, (len(defaultStatsigGates)+len(extraGates))*2)

	names := make([]string, 0, len(defaultStatsigGates)+len(extraGates))
	names = append(names, defaultStatsigGates...)
	names = append(names, extraGates...)
	sort.Strings(names)

	for _, name := range names {
		if name == "" {
			continue
		}
		for _, key := range []string{StatsigSHA256Base64(name), StatsigDJB2(name)} {
			gates[key] = statsigGate{
				Name:               key,
				Value:              true,
				RuleID:             "default",
				SecondaryExposures: []any{},
				IDType:             "userID",
			}
		}
	}

	resp := statsigInitialize{
		HasUpdates:     true,
		Time:           time.Now().UnixMilli(),
		DynamicConfigs: map[string]any{},
		LayerConfigs:   map[string]any{},
		FeatureGates:   gates,
	}
	b, err := json.Marshal(resp)
	if err != nil {
		return []byte(`{"has_updates":true,"time":0,"dynamic_configs":{},"layer_configs":{},"feature_gates":{}}`)
	}
	return b
}
