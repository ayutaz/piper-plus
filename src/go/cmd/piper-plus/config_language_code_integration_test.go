//go:build integration

package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

// TestCLI_JSONInputOnMultilingualConfigWithLanguageCode runs the CLI's
// --json-input on test/models/zero-shot-test.onnx, a phoneme_type
// "multilingual" config without a language_id_map whose language.code is
// "en_US". The config's language block does not pick the phonemizer (Python
// and Rust read such a config over the default languages,
// docs/spec/inference-input-contract.toml [phoneme_type]); the CLI used to
// stop loading the voice with `unsupported language "en_US"` (#1442).
func TestCLI_JSONInputOnMultilingualConfigWithLanguageCode(t *testing.T) {
	if os.Getenv("ONNX_RUNTIME_SHARED_LIBRARY_PATH") == "" {
		t.Skip("ONNX_RUNTIME_SHARED_LIBRARY_PATH not set")
	}
	dir := t.TempDir()
	for _, ext := range []string{".onnx", ".onnx.json"} {
		data, err := os.ReadFile(repoFixturePath(t, "test/models/zero-shot-test"+ext))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "zero-shot-test"+ext), data, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	line, err := json.Marshal(map[string]any{
		"phoneme_ids":       []int{1, 0, 8, 0, 25, 0, 14, 0, 2},
		"speaker_embedding": unitEmbeddingValues(192),
	})
	if err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "out.wav")
	res := runCLI(
		t, append(line, '\n'),
		"--model", filepath.Join(dir, "zero-shot-test.onnx"), "--json-input",
		"--output-file", out, "--noise-scale", "0", "--noise-w", "0",
	)
	if res.code != 0 {
		t.Fatalf("piper-plus --json-input: exit %d:\n%s", res.code, res.stderr)
	}
	info, err := os.Stat(out)
	if err != nil {
		t.Fatal(err)
	}
	if info.Size() <= 44 {
		t.Fatalf("%s has no audio (%d bytes)", out, info.Size())
	}
}
