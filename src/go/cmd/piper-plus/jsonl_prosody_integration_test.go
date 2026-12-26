//go:build integration

package main

import (
	"bytes"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// TestCLI_ProsodyJSONLEndToEnd feeds tests/fixtures/audio-corpus/parity/
// prosody_phoneme_ids.jsonl (object / array / mixed-with-null lines that
// decode to the same rows) through --batch with noise 0. Every line must
// write identical audio, and that audio must differ from the same
// phoneme_ids without prosody (the model's prosody_features input is used).
func TestCLI_ProsodyJSONLEndToEnd(t *testing.T) {
	t.Parallel()
	if os.Getenv("ONNX_RUNTIME_SHARED_LIBRARY_PATH") == "" {
		t.Skip("ONNX_RUNTIME_SHARED_LIBRARY_PATH not set")
	}
	model := os.Getenv("PIPER_PLUS_TEST_MODEL")
	if model == "" {
		t.Skip("PIPER_PLUS_TEST_MODEL not set")
	}

	lines := readFixtureLines(t, prosodyPhonemeIDsJSONL)
	// A fourth line: the same phoneme_ids and language_id, no prosody.
	noProsody := regexp.MustCompile(`,\s*"prosody_features":.*\}$`).ReplaceAllString(lines[0], "}")
	if strings.Contains(noProsody, "prosody") {
		t.Fatalf("could not strip prosody_features from %q", lines[0])
	}
	lines = append(lines, noProsody)

	dir := t.TempDir()
	batch := filepath.Join(dir, "batch.jsonl")
	if err := os.WriteFile(batch, []byte(strings.Join(lines, "\n")+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	outDir := filepath.Join(dir, "out")
	if err := os.MkdirAll(outDir, 0o750); err != nil {
		t.Fatal(err)
	}

	res := runCLI(
		t, nil,
		"--model", model, "--batch", batch, "--output-dir", outDir,
		"--noise-scale", "0", "--noise-w", "0", "--length-scale", "1",
	)
	if res.code != 0 {
		t.Fatalf("piper-plus --batch: exit %d:\n%s", res.code, res.stderr)
	}

	read := func(n int) []byte {
		t.Helper()
		data, err := os.ReadFile(filepath.Join(outDir, "line_00"+string(rune('0'+n))+".wav"))
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	object, array, mixed, none := read(1), read(2), read(3), read(4)
	if !bytes.Equal(object, array) {
		t.Error("object-form and array-form lines wrote different audio")
	}
	if !bytes.Equal(object, mixed) {
		t.Error("object-form and mixed-with-null lines wrote different audio")
	}
	if bytes.Equal(object, none) {
		t.Error("audio with prosody equals audio without prosody; prosody_features was not fed")
	}
}
