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
	"log"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// cliRun is the stderr of one piper-plus run, the slog default output
// (where a warning that skips the CLI logger would land) and the error.
type cliRun struct {
	stderr  string
	logged  string
	execErr error
}

// runCLI runs piper-plus with args after setting every flag these tests use
// back to its default (flag values persist across rootCmd.Execute calls).
func runCLI(t *testing.T, args ...string) cliRun {
	t.Helper()
	for _, name := range []string{
		"model", "config", "text", "language", "output-file", "output-dir",
		"quiet", "noise-scale", "noise-w", "length-scale", "batch",
	} {
		f := rootCmd.Flag(name)
		if f == nil {
			t.Fatalf("no flag --%s", name)
		}
		if err := f.Value.Set(f.DefValue); err != nil {
			t.Fatalf("reset --%s: %v", name, err)
		}
		f.Changed = false
	}
	var stderr, logged bytes.Buffer
	savedLog := log.Writer()
	log.SetOutput(&logged)
	rootCmd.SetErr(&stderr)
	rootCmd.SetArgs(args)
	t.Cleanup(func() {
		rootCmd.SetArgs(nil)
		rootCmd.SetErr(nil)
	})
	err := rootCmd.Execute()
	log.SetOutput(savedLog)
	return cliRun{stderr: stderr.String(), logged: logged.String(), execErr: err}
}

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

	// A --language on a model without a map: one warning, synthesis goes on.
	r := runCLI(t, "--model", model, "--config", noMap, "--language", "de", "--text", "hola", "--output-file", wav)
	if r.execErr != nil {
		t.Fatalf("--language de on a model without a map: %v\n%s", r.execErr, r.stderr)
	}
	if n := strings.Count(r.stderr, warning); n != 1 {
		t.Errorf("got %d warnings for --language de, want 1:\n%s", n, r.stderr)
	}

	// The same with --quiet: no warning, still synthesized.
	_ = os.Remove(wav)
	r = runCLI(t, "--quiet", "--model", model, "--config", noMap, "--language", "de", "--text", "hola", "--output-file", wav)
	if r.execErr != nil {
		t.Fatalf("--quiet --language de: %v\n%s", r.execErr, r.stderr)
	}
	if strings.Contains(r.stderr+r.logged, "WARN") {
		t.Errorf("--quiet printed a warning:\n%s%s", r.stderr, r.logged)
	}
	if _, err := os.Stat(wav); err != nil {
		t.Errorf("--quiet --language de wrote no audio: %v", err)
	}

	// No --language on the multilingual model: its automatic-detection
	// warning is hidden by --quiet as well.
	r = runCLI(t, "--quiet", "--model", model, "--text", "hola", "--output-file", wav)
	if r.execErr != nil {
		t.Fatalf("--quiet without --language: %v\n%s", r.execErr, r.stderr)
	}
	if strings.Contains(r.stderr+r.logged, "WARN") {
		t.Errorf("--quiet printed a warning:\n%s%s", r.stderr, r.logged)
	}

	// An unmapped --language with --quiet: still an error, printed, and the
	// command fails.
	r = runCLI(t, "--quiet", "--model", model, "--language", "de", "--text", "hola", "--output-file", wav)
	if r.execErr == nil {
		t.Fatal("--quiet --language de on the multilingual model did not fail")
	}
	for _, part := range []string{"Error:", `"de"`, "pt-PT"} {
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
	if r := runCLI(t, append(quietDet, "--text", "hola", "--output-file", none)...); r.execErr != nil {
		t.Fatalf("no --language: %v\n%s", r.execErr, r.stderr)
	}
	empty := filepath.Join(dir, "empty.wav")
	if r := runCLI(t, append(quietDet, "--language", "", "--text", "hola", "--output-file", empty)...); r.execErr != nil {
		t.Fatalf("--language \"\": %v\n%s", r.execErr, r.stderr)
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
	if r := runCLI(t, append(quietDet, "--batch", batch, "--output-dir", outDir)...); r.execErr != nil {
		t.Fatalf("--batch with \"language\": \"\": %v\n%s", r.execErr, r.stderr)
	}
	line1, line2 := read(filepath.Join(outDir, "line_001.wav")), read(filepath.Join(outDir, "line_002.wav"))
	if !bytes.Equal(line1, line2) || !bytes.Equal(line1, read(none)) {
		t.Error(`a JSONL line with "language": "" wrote different audio from a line without it`)
	}
}
