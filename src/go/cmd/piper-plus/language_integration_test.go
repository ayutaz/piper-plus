//go:build integration

package main

// --language and --quiet through the CLI with the test model (rules 7 and 8 of
// the language code contract, Issue #1399 / #1019):
//
//   - --quiet drops the warnings of the language code path (a --language on a
//     model without a language_id_map, no --language on a multilingual model)
//     and still prints an error: an unmapped --language fails the command.
//   - --language "" and a JSONL line with "language": "" are no language.

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// noMapConfig writes the test model's config as a single-language model:
// no language_id_map, language "es".
func noMapConfig(t *testing.T, model string) string {
	t.Helper()
	data, err := os.ReadFile(model + ".json")
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(data, &cfg); err != nil {
		t.Fatal(err)
	}
	delete(cfg, "language_id_map")
	cfg["num_languages"] = 1
	cfg["language"] = map[string]any{"code": "es"}
	out, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "nomap.onnx.json")
	if err := os.WriteFile(path, out, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func integrationModel(t *testing.T) string {
	t.Helper()
	if os.Getenv("ONNX_RUNTIME_SHARED_LIBRARY_PATH") == "" {
		t.Skip("ONNX_RUNTIME_SHARED_LIBRARY_PATH not set")
	}
	model := os.Getenv("PIPER_PLUS_TEST_MODEL")
	if model == "" {
		t.Skip("PIPER_PLUS_TEST_MODEL not set")
	}
	return model
}

func TestCLI_QuietLanguageWarnings(t *testing.T) {
	model := integrationModel(t)
	noMap := noMapConfig(t, model)
	dir := t.TempDir()
	wav := filepath.Join(dir, "out.wav")
	const warning = "language_id_map"

	// A --language a phonemizer reads, on a model without a map: one
	// warning, synthesis goes on.
	r := runCLI(t, nil, "--model", model, "--config", noMap, "--language", "fr", "--text", "hola", "--output-file", wav)
	if r.code != 0 {
		t.Fatalf("--language fr on a model without a map: exit %d\n%s", r.code, r.stderr)
	}
	if n := strings.Count(r.stderr, warning); n != 1 {
		t.Errorf("got %d warnings for --language fr, want 1:\n%s", n, r.stderr)
	}

	// The same with --quiet: no warning, still synthesized.
	_ = os.Remove(wav)
	r = runCLI(t, nil, "--quiet", "--model", model, "--config", noMap, "--language", "fr", "--text", "hola", "--output-file", wav)
	if r.code != 0 {
		t.Fatalf("--quiet --language fr: exit %d\n%s", r.code, r.stderr)
	}
	if strings.Contains(r.stderr, "WARN") {
		t.Errorf("--quiet printed a warning:\n%s", r.stderr)
	}
	if _, err := os.Stat(wav); err != nil {
		t.Errorf("--quiet --language fr wrote no audio: %v", err)
	}

	// No --language on the multilingual model: its automatic-detection
	// warning is hidden by --quiet as well.
	r = runCLI(t, nil, "--quiet", "--model", model, "--text", "hola", "--output-file", wav)
	if r.code != 0 {
		t.Fatalf("--quiet without --language: exit %d\n%s", r.code, r.stderr)
	}
	if strings.Contains(r.stderr, "WARN") {
		t.Errorf("--quiet printed a warning:\n%s", r.stderr)
	}

	// An unmapped --language with --quiet: still an error, printed, and the
	// command fails.
	r = runCLI(t, nil, "--quiet", "--model", model, "--language", "de", "--text", "hola", "--output-file", wav)
	if r.code == 0 {
		t.Fatal("--quiet --language de on the multilingual model did not fail")
	}
	requireErrorLine(t, "--quiet --language de", r, "piper-plus: ")
	for _, part := range []string{"--language", `"de"`, "pt-PT"} {
		if !strings.Contains(r.stderr, part) {
			t.Errorf("--quiet hid the error (no %q):\n%s", part, r.stderr)
		}
	}
}

func TestCLI_EmptyLanguageIsUnspecified(t *testing.T) {
	model := integrationModel(t)
	dir := t.TempDir()
	quietDet := []string{"--quiet", "--model", model, "--noise-scale", "0", "--noise-w", "0"}
	read := func(path string) []byte {
		t.Helper()
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		return data
	}

	none := filepath.Join(dir, "none.wav")
	if r := runCLI(t, nil, append(quietDet, "--text", "hola", "--output-file", none)...); r.code != 0 {
		t.Fatalf("no --language: exit %d\n%s", r.code, r.stderr)
	}
	empty := filepath.Join(dir, "empty.wav")
	if r := runCLI(t, nil, append(quietDet, "--language", "", "--text", "hola", "--output-file", empty)...); r.code != 0 {
		t.Fatalf("--language \"\": exit %d\n%s", r.code, r.stderr)
	}
	if !bytes.Equal(read(none), read(empty)) {
		t.Error("--language \"\" wrote different audio from no --language")
	}

	// A JSONL line with "language": "" is a line without "language".
	batch := filepath.Join(dir, "batch.jsonl")
	if err := os.WriteFile(batch, []byte("{\"text\":\"hola\",\"language\":\"\"}\n{\"text\":\"hola\"}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	outDir := filepath.Join(dir, "batch")
	if err := os.MkdirAll(outDir, 0o750); err != nil {
		t.Fatal(err)
	}
	if r := runCLI(t, nil, append(quietDet, "--batch", batch, "--output-dir", outDir)...); r.code != 0 {
		t.Fatalf("--batch with \"language\": \"\": exit %d\n%s", r.code, r.stderr)
	}
	line1, line2 := read(filepath.Join(outDir, "line_001.wav")), read(filepath.Join(outDir, "line_002.wav"))
	if !bytes.Equal(line1, line2) || !bytes.Equal(line1, read(none)) {
		t.Error(`a JSONL line with "language": "" wrote different audio from a line without it`)
	}
}

// TestCLI_NoMapUnknownTextLanguage: on a model without a language_id_map, a
// language code that no phonemizer of the Go runtime reads ("xx") stops text
// input with one "piper-plus: language_id: unknown-language-code" line, a
// non-zero exit and no audio, before inference
// (docs/spec/cli-flag-contract.toml [language_resolution]
// no_map_unknown_text_code). Before B-3 the CLI warned and synthesized. The
// same code on a JSONL phoneme_ids line needs no phonemizer and stays a
// warning (case no-map-no-num-languages-code-xx of
// tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json).
func TestCLI_NoMapUnknownTextLanguage(t *testing.T) {
	if os.Getenv("ONNX_RUNTIME_SHARED_LIBRARY_PATH") == "" {
		t.Skip("ONNX_RUNTIME_SHARED_LIBRARY_PATH not set")
	}
	t.Parallel()
	const prefix = "piper-plus: language_id: unknown-language-code"
	for name, patch := range map[string]map[string]json.RawMessage{
		"no-num-languages": {"num_languages": json.RawMessage("null")},
		"num-languages-2":  {"num_languages": json.RawMessage("2")},
		"empty-map":        {"language_id_map": json.RawMessage("{}")},
	} {
		model := copyPatchedModel(t, "lid-without-language-map", patch)
		dir := t.TempDir()
		noInference := func(label string, r cliResult) {
			t.Helper()
			requireErrorLine(t, label, r, prefix)
			if !strings.Contains(r.stderr, `"xx"`) {
				t.Errorf("%s: the error does not name the code:\n%s", label, r.stderr)
			}
			if feeds := feedRecords(t, r.stderr)["synthesis"]; len(feeds) != 0 {
				t.Errorf("%s: ran inference (%d feeds):\n%s", label, len(feeds), r.stderr)
			}
		}

		wav := filepath.Join(dir, "out.wav")
		r := runCLI(t, nil, "--debug", "--model", model, "--language", "xx", "--text", "hola", "--output-file", wav)
		noInference(name+"/--text", r)
		if _, err := os.Stat(wav); err == nil {
			t.Errorf("%s/--text: wrote %s", name, wav)
		}

		r = runCLI(t, nil, "--debug", "--model", model, "--language", "xx", "--streaming", "--text", "hola")
		noInference(name+"/--streaming", r)
		if len(r.stdout) != 0 {
			t.Errorf("%s/--streaming: wrote %d bytes to stdout", name, len(r.stdout))
		}

		// A JSONL text line's "language" is read like --language.
		batch := filepath.Join(dir, "in.jsonl")
		if err := os.WriteFile(batch, []byte(`{"text":"hola","language":"xx"}`+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		outDir := filepath.Join(dir, "batch")
		r = runCLI(t, nil, "--debug", "--model", model, "--batch", batch, "--output-dir", outDir)
		noInference(name+"/jsonl-text", r)
		if _, err := os.Stat(filepath.Join(outDir, "line_001.wav")); err == nil {
			t.Errorf("%s/jsonl-text: wrote line_001.wav", name)
		}
	}
}
