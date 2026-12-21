package parallelism

// PIPER_PLUS_G2P_PARALLELISM parsing against the shared fixture
// tests/fixtures/ort_session/env_parse_cases.json (issue #1081), read by the
// Python, Rust, C#, C++ and Go tests. Spec: [env_vars.parsing] of
// docs/spec/ort-session-contract.toml.

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

type g2pParseCase struct {
	Name       string          `json:"name"`
	Value      *string         `json:"value"`
	NSentences *int            `json:"n_sentences"`
	Expected   json.RawMessage `json:"expected"`
}

type g2pParseCases struct {
	SchemaVersion  int `json:"schema_version"`
	G2PParallelism struct {
		EnvVar     string         `json:"env_var"`
		NSentences int            `json:"n_sentences"`
		Cases      []g2pParseCase `json:"cases"`
	} `json:"g2p_parallelism"`
}

func loadG2PParseCases(t *testing.T) g2pParseCases {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatalf("os.Getwd: %v", err)
	}
	dir := wd
	for i := 0; i < 8; i++ {
		candidate := filepath.Join(dir, "tests", "fixtures", "ort_session", "env_parse_cases.json")
		if data, err := os.ReadFile(candidate); err == nil {
			var c g2pParseCases
			if err := json.Unmarshal(data, &c); err != nil {
				t.Fatalf("parse %s: %v", candidate, err)
			}
			if c.SchemaVersion != 1 {
				t.Fatalf("schema_version = %d, want 1", c.SchemaVersion)
			}
			return c
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			break
		}
		dir = parent
	}
	t.Fatalf("could not locate tests/fixtures/ort_session/env_parse_cases.json starting from %s", wd)
	return g2pParseCases{}
}

func TestResolve_EnvParseCases(t *testing.T) {
	c := loadG2PParseCases(t)
	if c.G2PParallelism.EnvVar != EnvVarName {
		t.Fatalf("g2p_parallelism.env_var = %q, want production constant %q",
			c.G2PParallelism.EnvVar, EnvVarName)
	}
	if len(c.G2PParallelism.Cases) == 0 {
		t.Fatal("g2p_parallelism.cases is empty")
	}
	for _, tc := range c.G2PParallelism.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			n := c.G2PParallelism.NSentences
			if tc.NSentences != nil {
				n = *tc.NSentences
			}

			// "auto" is whatever Resolve returns with the variable unset.
			// t.Setenv registers the restore of the original value; the
			// Unsetenv then makes the variable truly unset (null).
			t.Setenv(EnvVarName, "")
			_ = os.Unsetenv(EnvVarName)
			auto := Resolve(n)

			if tc.Value != nil {
				t.Setenv(EnvVarName, *tc.Value)
			}

			var want int
			var s string
			if err := json.Unmarshal(tc.Expected, &s); err == nil {
				if s != "auto" {
					t.Fatalf("unknown expected %q", s)
				}
				want = auto
			} else if err := json.Unmarshal(tc.Expected, &want); err != nil {
				t.Fatalf("expected is neither \"auto\" nor an integer: %s", tc.Expected)
			}

			if got := Resolve(n); got != want {
				t.Errorf("Resolve(%d) with %s=%v = %d, want %d", n, EnvVarName, quoted(tc.Value), got, want)
			}
		})
	}
}

// TestParseEnvInt pins the integer grammar of [env_vars.parsing]: trimmed,
// base 10, optional sign, 64-bit. strconv.Atoi would reject 99999999999 on
// a 32-bit platform, so the parser must not depend on the size of int.
func TestParseEnvInt(t *testing.T) {
	tests := []struct {
		raw  string
		want int64
		ok   bool
	}{
		{"5", 5, true},
		{" \t5\n ", 5, true},
		{"+5", 5, true},
		{"-1", -1, true},
		{"99999999999", 99999999999, true},
		{"9223372036854775807", 9223372036854775807, true},
		{"9223372036854775808", 0, false},
		{"", 0, false},
		{" ", 0, false},
		{"2.5", 0, false},
		{"3abc", 0, false},
		{"0x5", 0, false},
		{"1_000", 0, false},
		{"1 2", 0, false},
	}
	for _, tt := range tests {
		got, ok := ParseEnvInt(tt.raw)
		if ok != tt.ok || (ok && got != tt.want) {
			t.Errorf("ParseEnvInt(%q) = (%d, %v), want (%d, %v)", tt.raw, got, ok, tt.want, tt.ok)
		}
	}
}

// TestClampInt64ToInt checks the narrowing used after ParseEnvInt: values
// outside the platform int range saturate instead of wrapping.
func TestClampInt64ToInt(t *testing.T) {
	if got := ClampInt64ToInt(99999999999, 1, 8); got != 8 {
		t.Errorf("ClampInt64ToInt(99999999999, 1, 8) = %d, want 8", got)
	}
	if got := ClampInt64ToInt(-99999999999, 1, 8); got != 1 {
		t.Errorf("ClampInt64ToInt(-99999999999, 1, 8) = %d, want 1", got)
	}
	if got := ClampInt64ToInt(3, 1, 8); got != 3 {
		t.Errorf("ClampInt64ToInt(3, 1, 8) = %d, want 3", got)
	}
}

func quoted(v *string) string {
	if v == nil {
		return "<unset>"
	}
	return `"` + *v + `"`
}
