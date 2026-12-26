// ORT session environment-variable parsing (issue #1081).
//
// Reads tests/fixtures/ort_session/env_parse_cases.json, shared with the
// Python, Rust, C# and C++ tests, and checks resolveIntraOpThreads against
// every case. Spec: [env_vars.parsing] of docs/spec/ort-session-contract.toml.

package piperplus

import (
	"bytes"
	"encoding/json"
	"errors"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type envParseCase struct {
	Name     string          `json:"name"`
	Value    *string         `json:"value"`
	Expected json.RawMessage `json:"expected"`
}

type envParseCases struct {
	SchemaVersion int `json:"schema_version"`
	IntraThreads  struct {
		EnvVar       string         `json:"env_var"`
		AutoDetected int            `json:"auto_detected"`
		Cases        []envParseCase `json:"cases"`
	} `json:"intra_threads"`
}

// findOrtSessionFixture walks up from the package directory to the repo root
// and returns tests/fixtures/ort_session/<name>, like loadOrtSessionContract.
func findOrtSessionFixture(t *testing.T, name string) string {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatalf("os.Getwd: %v", err)
	}
	dir := wd
	for i := 0; i < 6; i++ {
		candidate := filepath.Join(dir, "tests", "fixtures", "ort_session", name)
		if _, err := os.Stat(candidate); err == nil {
			return candidate
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			break
		}
		dir = parent
	}
	t.Fatalf("could not locate tests/fixtures/ort_session/%s starting from %s", name, wd)
	return ""
}

func loadEnvParseCases(t *testing.T) envParseCases {
	t.Helper()
	path := findOrtSessionFixture(t, "env_parse_cases.json")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	var c envParseCases
	if err := json.Unmarshal(data, &c); err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}
	if c.SchemaVersion != 1 {
		t.Fatalf("env_parse_cases.json schema_version = %d, want 1", c.SchemaVersion)
	}
	return c
}

// expectedIntra turns the fixture's expected ("auto", "max" or an integer)
// into the thread count resolveIntraOpThreads must return.
func expectedIntra(t *testing.T, raw json.RawMessage, autoDetected int) int {
	t.Helper()
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		switch s {
		case "auto":
			return autoDetected
		case "max":
			return maxIntraThreads
		default:
			t.Fatalf("unknown expected %q", s)
		}
	}
	var n int
	if err := json.Unmarshal(raw, &n); err != nil {
		t.Fatalf("expected is neither a string nor an integer: %s", raw)
	}
	return n
}

func TestIntraOpThreads_EnvParseCases(t *testing.T) {
	c := loadEnvParseCases(t)
	if c.IntraThreads.EnvVar != envIntraThreads {
		t.Fatalf("intra_threads.env_var = %q, want production constant %q",
			c.IntraThreads.EnvVar, envIntraThreads)
	}
	if len(c.IntraThreads.Cases) == 0 {
		t.Fatal("intra_threads.cases is empty")
	}
	auto := c.IntraThreads.AutoDetected
	for _, tc := range c.IntraThreads.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			raw, set := "", false
			if tc.Value != nil {
				raw, set = *tc.Value, true
			}
			want := expectedIntra(t, tc.Expected, auto)
			got := resolveIntraOpThreads(raw, set, auto, slog.New(slog.NewTextHandler(&bytes.Buffer{}, nil)))
			if got != want {
				t.Errorf("resolveIntraOpThreads(%q, set=%v, auto=%d) = %d, want %d",
					raw, set, auto, got, want)
			}
		})
	}
}

func TestIntraOpThreads_WarnsOnlyWhenSetAndNotInteger(t *testing.T) {
	tests := []struct {
		name     string
		raw      string
		set      bool
		wantWarn bool
	}{
		{"unset", "", false, false},
		{"integer", "2", true, false},
		{"clamped", "100", true, false},
		{"empty", "", true, true},
		{"word", "abc", true, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var buf bytes.Buffer
			logger := slog.New(slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelDebug}))
			resolveIntraOpThreads(tt.raw, tt.set, 3, logger)
			warned := strings.Contains(buf.String(), "level=WARN")
			if warned != tt.wantWarn {
				t.Errorf("warned = %v, want %v (log: %q)", warned, tt.wantWarn, buf.String())
			}
			if tt.wantWarn && !strings.Contains(buf.String(), envIntraThreads) {
				t.Errorf("warning does not name %s: %q", envIntraThreads, buf.String())
			}
		})
	}
}

func TestAutoDetectIntraOpThreads(t *testing.T) {
	tests := []struct{ cores, want int }{
		{0, 1}, {1, 1}, {2, 1}, {3, 1}, {4, 2}, {6, 3}, {8, 4}, {16, 4}, {128, 4},
	}
	for _, tt := range tests {
		if got := autoDetectIntraOpThreads(tt.cores); got != tt.want {
			t.Errorf("autoDetectIntraOpThreads(%d) = %d, want %d", tt.cores, got, tt.want)
		}
	}
}

func TestEnvTruthy(t *testing.T) {
	tests := []struct {
		raw  string
		want bool
	}{
		{"1", true},
		{"true", true},
		{"TRUE", true},
		{"Yes", true},
		{" yes\n", true},
		{"", false},
		{"0", false},
		{"false", false},
		{"no", false},
		{"on", false},
		{"2", false},
	}
	for _, tt := range tests {
		if got := envTruthy(tt.raw); got != tt.want {
			t.Errorf("envTruthy(%q) = %v, want %v", tt.raw, got, tt.want)
		}
	}
}

func TestWarmupInputData(t *testing.T) {
	for _, caps := range []ModelCapabilities{
		{},
		{HasSpeakerID: true, HasLanguageID: true, HasProsody: true, HasSpeakerEmbedding: true},
	} {
		d, err := newWarmupInputData(caps, 256)
		if err != nil {
			t.Fatalf("newWarmupInputData: %v", err)
		}
		if len(d.phonemeIDs) != warmupPhonemeLength {
			t.Fatalf("phonemeIDs len = %d, want %d", len(d.phonemeIDs), warmupPhonemeLength)
		}
		if d.phonemeIDs[0] != warmupBosToken || d.phonemeIDs[warmupPhonemeLength-1] != warmupEosToken {
			t.Errorf("phonemeIDs not bookended by BOS/EOS: %d ... %d",
				d.phonemeIDs[0], d.phonemeIDs[warmupPhonemeLength-1])
		}
		for i := 1; i < warmupPhonemeLength-1; i++ {
			if d.phonemeIDs[i] != warmupDummyPhoneme {
				t.Fatalf("phonemeIDs[%d] = %d, want %d", i, d.phonemeIDs[i], warmupDummyPhoneme)
			}
		}
		if want := []float32{warmupNoiseScale, warmupLengthScale, warmupNoiseW}; !equalFloat32(d.scales, want) {
			t.Errorf("scales = %v, want %v", d.scales, want)
		}
		if d.scales[0] != 0.4 || d.scales[1] != 1.0 || d.scales[2] != 0.5 {
			t.Errorf("scales = %v, want [0.4 1 0.5]", d.scales)
		}
		if got, want := d.prosody != nil, caps.HasProsody; got != want {
			t.Errorf("prosody present = %v, want %v", got, want)
		}
		if caps.HasProsody && len(d.prosody) != warmupPhonemeLength*3 {
			t.Errorf("prosody len = %d, want %d", len(d.prosody), warmupPhonemeLength*3)
		}
		if got, want := d.speakerEmbedding != nil, caps.HasSpeakerEmbedding; got != want {
			t.Errorf("speaker_embedding present = %v, want %v", got, want)
		}
		if caps.HasSpeakerEmbedding && len(d.speakerEmbedding) != 256 {
			t.Errorf("speaker_embedding len = %d, want 256 (the model's declared dim)", len(d.speakerEmbedding))
		}
		for _, v := range d.prosody {
			if v != 0 {
				t.Fatal("prosody must be all zeros")
			}
		}
		for _, v := range d.speakerEmbedding {
			if v != 0 {
				t.Fatal("speaker_embedding must be all zeros")
			}
		}
	}
}

// TestWarmupInputData_UnresolvedEmbeddingDimFails: warmup uses the width
// resolved at load time and never guesses one (#1082).
func TestWarmupInputData_UnresolvedEmbeddingDimFails(t *testing.T) {
	caps := ModelCapabilities{HasSpeakerEmbedding: true}
	for _, dim := range []int64{0, -1} {
		_, err := newWarmupInputData(caps, dim)
		var serr *SpeakerEmbeddingError
		if !errors.As(err, &serr) || serr.Code != SpeakerEmbeddingErrDimUnknown {
			t.Errorf("dim %d: error = %v, want dim-unknown", dim, err)
		}
	}
	if _, err := newWarmupInputData(ModelCapabilities{}, 0); err != nil {
		t.Errorf("no speaker_embedding input: %v", err)
	}
}

func TestWithNoWarmup(t *testing.T) {
	o := &LoadOptions{}
	WithNoWarmup()(o)
	if !o.NoWarmup {
		t.Error("WithNoWarmup did not set LoadOptions.NoWarmup")
	}
}

func TestWarmupDisabled(t *testing.T) {
	t.Setenv(envDisableWarmup, "")
	if warmupDisabled(false) {
		t.Error("warmup must run by default")
	}
	if !warmupDisabled(true) {
		t.Error("WithNoWarmup must disable warmup")
	}
	t.Setenv(envDisableWarmup, " True ")
	if !warmupDisabled(false) {
		t.Errorf("%s=True must disable warmup", envDisableWarmup)
	}
	t.Setenv(envDisableWarmup, "0")
	if warmupDisabled(false) {
		t.Errorf("%s=0 must not disable warmup", envDisableWarmup)
	}
}

func equalFloat32(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
