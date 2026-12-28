//go:build integration

package main

// The shared case table tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json
// (docs/spec/cli-flag-contract.toml [language_resolution]), run through every
// CLI JSONL entry point (--batch, stdin --json-input, --streaming):
//
//   - warn: one language_id_map warning (none under --quiet), exit 0, audio
//     written, lid 0 fed.
//   - pass: no warning, exit 0, audio written, lid expect.lid fed.
//   - error: one error line starting with expect.line_prefix, non-zero
//     exit, no audio (an existing --output-file is left as it was) and no
//     synthesis run.
//
// A case's line carries "language_id", "language" (a code, read like
// --language), or both ("language_id" wins).
//
// Each case copies <model>.onnx and <model>.onnx.json with config_patch
// applied (a null value removes the key) to a temporary directory, so
// nothing is written next to the fixtures. The lid fed to the graph is read
// from the --debug "onnx feed" records.

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const jsonlLanguageIDCasesFixture = "tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json"

type jsonlLanguageIDCase struct {
	ID          string                     `json:"id"`
	Model       string                     `json:"model"`
	ConfigPatch map[string]json.RawMessage `json:"config_patch"`
	JSONL       json.RawMessage            `json:"jsonl"`
	Expect      struct {
		Result     string   `json:"result"`
		Lid        *float64 `json:"lid"`
		LinePrefix string   `json:"line_prefix"`
	} `json:"expect"`
}

func loadJSONLLanguageIDCases(t *testing.T) []jsonlLanguageIDCase {
	t.Helper()
	data, err := os.ReadFile(repoFixturePath(t, jsonlLanguageIDCasesFixture))
	if err != nil {
		t.Fatal(err)
	}
	var doc struct {
		Cases []jsonlLanguageIDCase `json:"cases"`
	}
	if err := json.Unmarshal(data, &doc); err != nil {
		t.Fatalf("%s: %v", jsonlLanguageIDCasesFixture, err)
	}
	if len(doc.Cases) == 0 {
		t.Fatalf("%s: no cases", jsonlLanguageIDCasesFixture)
	}
	return doc.Cases
}

// copyPatchedModel copies tests/fixtures/onnx_io_kinds/<model>.onnx to a
// temporary directory with its .onnx.json after patch (a JSON null removes
// the key) and returns the model path.
func copyPatchedModel(t *testing.T, model string, patch map[string]json.RawMessage) string {
	t.Helper()
	dir := t.TempDir()
	base := "tests/fixtures/onnx_io_kinds/" + model
	onnx, err := os.ReadFile(repoFixturePath(t, base+".onnx"))
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(repoFixturePath(t, base+".onnx.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]json.RawMessage
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	for k, v := range patch {
		if string(bytes.TrimSpace(v)) == "null" {
			delete(cfg, k)
		} else {
			cfg[k] = v
		}
	}
	patched, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, model+".onnx")
	if err := os.WriteFile(out, onnx, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(out+".json", patched, 0o600); err != nil {
		t.Fatal(err)
	}
	return out
}

func TestCLI_JSONLLanguageIDCases(t *testing.T) {
	t.Parallel()
	for _, tc := range loadJSONLLanguageIDCases(t) {
		t.Run(tc.ID, func(t *testing.T) {
			t.Parallel()
			model := copyPatchedModel(t, tc.Model, tc.ConfigPatch)
			var compact bytes.Buffer
			if err := json.Compact(&compact, tc.JSONL); err != nil {
				t.Fatal(err)
			}
			line := compact.String() // one JSONL line
			switch tc.Expect.Result {
			case "warn", "pass":
				if tc.Expect.Lid == nil {
					t.Fatalf("case %s: %s without expect.lid", tc.ID, tc.Expect.Result)
				}
				want := *tc.Expect.Lid
				for _, entry := range lidEntries {
					res, out := runLidEntry(t, model, entry, line, "--debug")
					label := tc.ID + "/" + entry.label
					requireAudio(t, label, res, out)
					// Other warnings (a phonemizer dictionary that is not
					// installed) do not concern the language_id.
					wantWarn := 0
					if tc.Expect.Result == "warn" {
						wantWarn = 1
					}
					if n := warnLines(res.stderr, "language_id"); n != wantWarn {
						t.Errorf("%s: got %d language_id warnings, want %d:\n%s", label, n, wantWarn, res.stderr)
					}
					if got := synthesisLid(t, res.stderr); len(got) != 1 || got[0] != want {
						t.Errorf("%s: lid fed %v, want [%v]:\n%s", label, got, want, res.stderr)
					}
					if tc.Expect.Result == "warn" {
						res, out = runLidEntry(t, model, entry, line, "--quiet")
						requireAudio(t, label+" --quiet", res, out)
						if strings.Contains(res.stderr, "WARN") {
							t.Errorf("%s --quiet: printed a warning:\n%s", label, res.stderr)
						}
					}
				}
			case "error":
				// "piper-plus: language_id: out-of-range" for an id,
				// "... unknown-language-code" for a "language" code.
				prefix := tc.Expect.LinePrefix
				if prefix == "" {
					t.Fatalf("case %s: error without expect.line_prefix", tc.ID)
				}
				for _, entry := range lidEntries {
					res, out := runLidEntry(t, model, entry, line, "--debug")
					label := tc.ID + "/" + entry.label
					requireErrorLine(t, label, res, prefix)
					if out != "" {
						if _, err := os.Stat(out); err == nil {
							t.Errorf("%s: left %s", label, out)
						}
					} else if len(res.stdout) != 0 {
						t.Errorf("%s: wrote %d bytes to stdout", label, len(res.stdout))
					}
					if feeds := feedRecords(t, res.stderr)["synthesis"]; len(feeds) != 0 {
						t.Errorf("%s: ran inference (%d feeds):\n%s", label, len(feeds), res.stderr)
					}
				}
				// An existing --output-file is not touched.
				dir := t.TempDir()
				batch := filepath.Join(dir, "in.jsonl")
				if err := os.WriteFile(batch, []byte(line+"\n"), 0o600); err != nil {
					t.Fatal(err)
				}
				out := filepath.Join(dir, "keep.wav")
				keep := []byte("existing")
				if err := os.WriteFile(out, keep, 0o600); err != nil {
					t.Fatal(err)
				}
				res := runCLI(t, nil, "--model", model, "--batch", batch, "--output-file", out)
				requireErrorLine(t, tc.ID+"/output-file", res, prefix)
				if got, err := os.ReadFile(out); err != nil || !bytes.Equal(got, keep) {
					t.Errorf("%s: existing output file changed: %q, %v", tc.ID, got, err)
				}
			default:
				t.Fatalf("case %s: unknown expect.result %q", tc.ID, tc.Expect.Result)
			}
		})
	}
}
