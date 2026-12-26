package main

import (
	"bufio"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

// Shared fixtures for prosody_features in JSONL (Issue #1086).
// Spec: docs/spec/inference-input-contract.toml [prosody_features.jsonl].
const (
	jsonlProsodyCasesFixture = "tests/fixtures/phoneme_input/jsonl_prosody_cases.json"
	prosodyPhonemeIDsJSONL   = "tests/fixtures/audio-corpus/parity/prosody_phoneme_ids.jsonl"
)

func repoFixturePath(t *testing.T, rel string) string {
	t.Helper()
	_, file, _, _ := runtime.Caller(0)
	root := filepath.Clean(filepath.Join(filepath.Dir(file), "../../../.."))
	return filepath.Join(root, filepath.FromSlash(rel))
}

func readFixtureLines(t *testing.T, rel string) []string {
	t.Helper()
	f, err := os.Open(repoFixturePath(t, rel))
	if err != nil {
		t.Fatalf("open %s: %v", rel, err)
	}
	defer func() { _ = f.Close() }()
	var lines []string
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for scanner.Scan() {
		if line := strings.TrimSpace(scanner.Text()); line != "" {
			lines = append(lines, line)
		}
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("read %s: %v", rel, err)
	}
	return lines
}

// TestParseJSONLInput_ProsodyParityLines: the three lines of the CLI parity
// fixture (object / array / mixed with null) reach the synthesis request as
// the same prosody rows, one per phoneme id.
func TestParseJSONLInput_ProsodyParityLines(t *testing.T) {
	lines := readFixtureLines(t, prosodyPhonemeIDsJSONL)
	if len(lines) != 3 {
		t.Fatalf("%s: expected 3 lines, got %d", prosodyPhonemeIDsJSONL, len(lines))
	}
	var first [][3]int64
	for i, line := range lines {
		input, err := parseJSONLInput(line)
		if err != nil {
			t.Fatalf("line %d: %v", i+1, err)
		}
		req := buildRequest(nil, input)
		if len(req.ProsodyFeatures) != len(req.PhonemeIDs) {
			t.Fatalf("line %d: %d prosody rows for %d phoneme ids", i+1, len(req.ProsodyFeatures), len(req.PhonemeIDs))
		}
		if i == 0 {
			first = req.ProsodyFeatures
			continue
		}
		for k := range first {
			if req.ProsodyFeatures[k] != first[k] {
				t.Errorf("line %d row %d: %v, line 1 has %v", i+1, k, req.ProsodyFeatures[k], first[k])
			}
		}
	}
}

// TestParseJSONLInput_ProsodyInvalidCases: the CLI rejects every invalid
// line of the shared parser fixture with the contract's error code.
func TestParseJSONLInput_ProsodyInvalidCases(t *testing.T) {
	data, err := os.ReadFile(repoFixturePath(t, jsonlProsodyCasesFixture))
	if err != nil {
		t.Fatal(err)
	}
	var f struct {
		Invalid []struct {
			Name      string `json:"name"`
			Line      string `json:"line"`
			ErrorCode string `json:"error_code"`
		} `json:"invalid"`
	}
	if err := json.Unmarshal(data, &f); err != nil {
		t.Fatal(err)
	}
	if len(f.Invalid) == 0 {
		t.Fatalf("%s: no invalid cases", jsonlProsodyCasesFixture)
	}
	for _, c := range f.Invalid {
		t.Run(c.Name, func(t *testing.T) {
			_, err := parseJSONLInput(c.Line)
			if err == nil {
				t.Fatalf("expected error with code %q, got nil", c.ErrorCode)
			}
			if !strings.HasPrefix(err.Error(), "piper-plus: prosody_features: ") || !strings.Contains(err.Error(), c.ErrorCode) {
				t.Errorf("error %q should start with the prosody prefix and contain %q", err.Error(), c.ErrorCode)
			}
		})
	}
}
