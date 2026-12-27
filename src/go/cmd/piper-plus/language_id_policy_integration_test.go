//go:build integration

package main

// The language rules of docs/spec/cli-flag-contract.toml
// [language_resolution] for a numeric JSONL language_id, through every CLI
// JSONL entry point (--batch, stdin --json-input, --streaming), with the two
// fixture models that declare lid:
//
//   - lid-without-language-map (no language_id_map, no num_languages): a
//     language_id is dropped with one warning (none under --quiet) and lid 0
//     is fed; a --language code is treated the same way.
//   - multilingual-prosody (language_id_map {ja: 0, en: 1}, num_languages
//     2): language_id 1 is fed as 1; an ID outside 0..1 is one error line,
//     exit 1, no output file (an existing one is not touched) and no
//     inference.
//
// language_id that is not a JSON integer is wrong-dtype and a negative one
// out-of-range on both models (docs/spec/inference-input-contract.toml
// [language_id.error_codes]).
//
// The models are copied to a temporary directory, so the ORT cache files
// they produce are not written next to the fixtures.

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const (
	lidNoMapModel = "lid-without-language-map"
	lidMapModel   = "multilingual-prosody"
)

// copyOnnxIOKindModel copies tests/fixtures/onnx_io_kinds/<name>.onnx and its
// .onnx.json to a temporary directory and returns the model path.
func copyOnnxIOKindModel(t *testing.T, name string) string {
	t.Helper()
	dir := t.TempDir()
	for _, ext := range []string{".onnx", ".onnx.json"} {
		data, err := os.ReadFile(repoFixturePath(t, "tests/fixtures/onnx_io_kinds/"+name+ext))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, name+ext), data, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	return filepath.Join(dir, name+".onnx")
}

// lidEntry is one way of handing a JSONL line to the CLI.
type lidEntry struct {
	label string
	args  func(dir, batch string) []string // args after --model
	stdin bool                             // the line goes to stdin
	out   func(dir string) string          // the output file, "" for stdout
}

var lidEntries = []lidEntry{
	{
		label: "batch",
		args: func(dir, batch string) []string {
			return []string{"--batch", batch, "--output-dir", filepath.Join(dir, "out")}
		},
		out: func(dir string) string { return filepath.Join(dir, "out", "line_001.wav") },
	},
	{
		label: "stdin",
		args: func(dir, _ string) []string {
			return []string{"--json-input", "--output-dir", filepath.Join(dir, "out")}
		},
		stdin: true,
		out:   func(dir string) string { return filepath.Join(dir, "out", "line_001.wav") },
	},
	{
		label: "streaming",
		args:  func(_, batch string) []string { return []string{"--streaming", "--batch", batch} },
		out:   func(string) string { return "" },
	},
}

// runLidEntry writes line (raw JSON text) and runs it through entry.
func runLidEntry(t *testing.T, model string, entry lidEntry, line string, flags ...string) (cliResult, string) {
	t.Helper()
	dir := t.TempDir()
	batch := filepath.Join(dir, "in.jsonl")
	if err := os.WriteFile(batch, []byte(line+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	args := append([]string{"--model", model}, flags...)
	args = append(args, entry.args(dir, batch)...)
	var stdin []byte
	if entry.stdin {
		stdin = []byte(line + "\n")
	}
	return runCLI(t, stdin, args...), entry.out(dir)
}

func phonemeIDsJSON(t *testing.T, fx cliOnnxFixture) string {
	t.Helper()
	raw, err := json.Marshal(fx.PhonemeIDs)
	if err != nil {
		t.Fatal(err)
	}
	return string(raw)
}

// synthesisLid returns the lid values fed in the synthesis runs (not the
// warmup).
func synthesisLid(t *testing.T, stderr string) []float64 {
	t.Helper()
	var out []float64
	for _, feed := range feedRecords(t, stderr)["synthesis"] {
		if rec, ok := feed["lid"]; ok {
			out = append(out, rec.values...)
		}
	}
	return out
}

func warnLines(stderr, substr string) int {
	n := 0
	for _, l := range strings.Split(stderr, "\n") {
		if strings.Contains(l, "level=WARN") && strings.Contains(l, substr) {
			n++
		}
	}
	return n
}

func requireAudio(t *testing.T, label string, res cliResult, out string) {
	t.Helper()
	if res.code != 0 {
		t.Fatalf("%s: exit %d:\n%s", label, res.code, res.stderr)
	}
	if out == "" {
		if len(res.stdout) == 0 {
			t.Errorf("%s: no audio on stdout", label)
		}
		return
	}
	if info, err := os.Stat(out); err != nil || info.Size() <= 44 {
		t.Errorf("%s: no audio in %s (%v)", label, out, err)
	}
}

// Rows A and D: a language_id the model takes, or one a model without a
// language_id_map drops with a warning.
func TestCLI_JSONLLanguageIDFeed(t *testing.T) {
	t.Parallel()
	fx := loadCLIOnnxFixture(t)
	ids := phonemeIDsJSON(t, fx)
	noMap := copyOnnxIOKindModel(t, lidNoMapModel)
	withMap := copyOnnxIOKindModel(t, lidMapModel)
	for _, entry := range lidEntries {
		t.Run("A/"+entry.label, func(t *testing.T) {
			t.Parallel()
			line := `{"phoneme_ids": ` + ids + `, "language_id": 1}`
			res, out := runLidEntry(t, noMap, entry, line, "--debug")
			requireAudio(t, "language_id 1 without a map", res, out)
			if n := warnLines(res.stderr, "language_id_map"); n != 1 {
				t.Errorf("got %d language_id_map warnings, want 1:\n%s", n, res.stderr)
			}
			if got := synthesisLid(t, res.stderr); len(got) != 1 || got[0] != 0 {
				t.Errorf("lid fed %v, want [0]:\n%s", got, res.stderr)
			}

			res, out = runLidEntry(t, noMap, entry, line, "--quiet")
			requireAudio(t, "--quiet language_id 1 without a map", res, out)
			if strings.Contains(res.stderr, "WARN") {
				t.Errorf("--quiet printed a warning:\n%s", res.stderr)
			}
		})
		t.Run("D/"+entry.label, func(t *testing.T) {
			t.Parallel()
			res, out := runLidEntry(t, withMap, entry, `{"phoneme_ids": `+ids+`, "language_id": 1}`, "--debug")
			requireAudio(t, "language_id 1 with a map", res, out)
			if got := synthesisLid(t, res.stderr); len(got) != 1 || got[0] != 1 {
				t.Errorf("lid fed %v, want [1]:\n%s", got, res.stderr)
			}
			if n := warnLines(res.stderr, "language_id_map"); n != 0 {
				t.Errorf("got %d language_id_map warnings, want 0:\n%s", n, res.stderr)
			}
		})
	}
}

// Row C: a language_id outside the model's languages stops the line before
// inference.
func TestCLI_JSONLLanguageIDOutOfRange(t *testing.T) {
	t.Parallel()
	fx := loadCLIOnnxFixture(t)
	ids := phonemeIDsJSON(t, fx)
	withMap := copyOnnxIOKindModel(t, lidMapModel)
	for _, id := range []string{"2", "4"} {
		for _, entry := range lidEntries {
			t.Run(id+"/"+entry.label, func(t *testing.T) {
				t.Parallel()
				res, out := runLidEntry(t, withMap, entry, `{"phoneme_ids": `+ids+`, "language_id": `+id+`}`, "--debug")
				requireErrorLine(t, "language_id "+id, res, "piper-plus: language_id: out-of-range")
				if out != "" {
					if _, err := os.Stat(out); err == nil {
						t.Errorf("language_id %s left %s", id, out)
					}
				} else if len(res.stdout) != 0 {
					t.Errorf("language_id %s wrote %d bytes to stdout", id, len(res.stdout))
				}
				if feeds := feedRecords(t, res.stderr)["synthesis"]; len(feeds) != 0 {
					t.Errorf("language_id %s ran inference (%d feeds):\n%s", id, len(feeds), res.stderr)
				}
			})
		}
	}
	// An existing --output-file is not touched.
	t.Run("4/output-file", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		batch := filepath.Join(dir, "in.jsonl")
		if err := os.WriteFile(batch, []byte(`{"phoneme_ids": `+ids+`, "language_id": 4}`+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		out := filepath.Join(dir, "keep.wav")
		keep := []byte("existing")
		if err := os.WriteFile(out, keep, 0o600); err != nil {
			t.Fatal(err)
		}
		res := runCLI(t, nil, "--model", withMap, "--batch", batch, "--output-file", out)
		requireErrorLine(t, "language_id 4 --output-file", res, "piper-plus: language_id: out-of-range")
		if got, err := os.ReadFile(out); err != nil || !bytes.Equal(got, keep) {
			t.Errorf("existing output file changed: %q, %v", got, err)
		}
	})
}

// Row E: language_id must be a JSON integer >= 0 on both models.
func TestCLI_JSONLLanguageIDTypes(t *testing.T) {
	t.Parallel()
	fx := loadCLIOnnxFixture(t)
	ids := phonemeIDsJSON(t, fx)
	models := map[string]string{
		lidNoMapModel: copyOnnxIOKindModel(t, lidNoMapModel),
		lidMapModel:   copyOnnxIOKindModel(t, lidMapModel),
	}
	for name, model := range models {
		for _, tc := range []struct{ value, code string }{
			{`"1"`, "wrong-dtype"},
			{`1.0`, "wrong-dtype"},
			{`true`, "wrong-dtype"},
			{`[1]`, "wrong-dtype"},
			{`-1`, "out-of-range"},
		} {
			for _, entry := range lidEntries {
				t.Run(name+"/"+tc.value+"/"+entry.label, func(t *testing.T) {
					t.Parallel()
					res, out := runLidEntry(t, model, entry, `{"phoneme_ids": `+ids+`, "language_id": `+tc.value+`}`)
					requireErrorLine(t, "language_id "+tc.value, res, "piper-plus: language_id: "+tc.code)
					if out != "" {
						if _, err := os.Stat(out); err == nil {
							t.Errorf("language_id %s left %s", tc.value, out)
						}
					}
				})
			}
		}
	}
}

// Row B: a --language on a model without a language_id_map warns once and
// feeds lid 0 when a phonemizer reads the code. A number is read as a code
// that no phonemizer reads: since B-3 it stops the CLI before inference
// with one unknown-language-code line (docs/spec/cli-flag-contract.toml
// [language_resolution] no_map_unknown_text_code), as "xx" does; before B-3
// it warned and fed lid 0.
func TestCLI_LanguageFlagWithoutMapFeedsLid0(t *testing.T) {
	t.Parallel()
	noMap := copyOnnxIOKindModel(t, lidNoMapModel)
	t.Run("number", func(t *testing.T) {
		t.Parallel()
		out := filepath.Join(t.TempDir(), "b.wav")
		res := runCLI(t, nil, "--model", noMap, "--debug", "--language", "1", "--text", "a bad cab", "--output-file", out)
		requireErrorLine(t, "--language 1", res, "piper-plus: language_id: unknown-language-code")
		if _, err := os.Stat(out); err == nil {
			t.Errorf("--language 1 wrote %s", out)
		}
		if feeds := feedRecords(t, res.stderr)["synthesis"]; len(feeds) != 0 {
			t.Errorf("--language 1 ran inference (%d feeds):\n%s", len(feeds), res.stderr)
		}
	})
	for _, code := range []string{"en"} {
		t.Run(code, func(t *testing.T) {
			t.Parallel()
			out := filepath.Join(t.TempDir(), "b.wav")
			res := runCLI(t, nil, "--model", noMap, "--debug", "--language", code, "--text", "a bad cab", "--output-file", out)
			requireAudio(t, "--language "+code, res, out)
			if n := warnLines(res.stderr, "language_id_map"); n != 1 {
				t.Errorf("got %d language_id_map warnings, want 1:\n%s", n, res.stderr)
			}
			if got := synthesisLid(t, res.stderr); len(got) != 1 || got[0] != 0 {
				t.Errorf("lid fed %v, want [0]:\n%s", got, res.stderr)
			}
			res = runCLI(t, nil, "--model", noMap, "--quiet", "--language", code, "--text", "a bad cab", "--output-file", out)
			requireAudio(t, "--quiet --language "+code, res, out)
			if strings.Contains(res.stderr, "WARN") {
				t.Errorf("--quiet printed a warning:\n%s", res.stderr)
			}
		})
	}
}
