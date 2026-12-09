package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// withPipedStdin replaces os.Stdin with the read end of a pipe for the
// duration of the test, the way docker -i, subprocess(stdin=PIPE) and Node
// spawnSync launch the CLI. The pipe is left open and empty.
func withPipedStdin(t *testing.T) {
	t.Helper()
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	orig := os.Stdin
	os.Stdin = r
	t.Cleanup(func() {
		os.Stdin = orig
		_ = w.Close()
		_ = r.Close()
	})
}

func resetInputModeState(t *testing.T) {
	t.Helper()
	jsonInput = false
	t.Cleanup(func() { jsonInput = false })
}

// Issue #1032: a piped stdin must not count as an input mode when --text or
// --batch is given explicitly (Rust and C# behave the same). ONNX Runtime is
// unavailable here, so a run that passes input-mode validation stops at Init.
func TestPipedStdin_ExplicitTextWins(t *testing.T) {
	withPipedStdin(t)
	resetInputModeState(t)
	model := writeFakeModel(t, "voice.onnx")

	_, _, err := runNoticeCLI(t, true, "--model", model, "--text", "hello")
	if err == nil {
		t.Fatal("expected the run to stop at ONNX Runtime init, got nil error")
	}
	if strings.Contains(err.Error(), "mutually exclusive") {
		t.Fatalf("--text with piped stdin was rejected as a mode conflict: %v", err)
	}
	if !strings.Contains(err.Error(), "ONNX Runtime") {
		t.Fatalf("expected the ONNX Runtime init error after validation, got: %v", err)
	}
}

func TestPipedStdin_ExplicitBatchWins(t *testing.T) {
	withPipedStdin(t)
	resetInputModeState(t)
	model := writeFakeModel(t, "voice.onnx")
	batch := filepath.Join(t.TempDir(), "batch.txt")
	if err := os.WriteFile(batch, []byte("hello\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	_, _, err := runNoticeCLI(t, true, "--model", model, "--batch", batch)
	if err == nil {
		t.Fatal("expected the run to stop at ONNX Runtime init, got nil error")
	}
	if strings.Contains(err.Error(), "mutually exclusive") {
		t.Fatalf("--batch with piped stdin was rejected as a mode conflict: %v", err)
	}
}

// Explicit flags that conflict with each other are still rejected.
func TestExplicitInputModes_StillMutuallyExclusive(t *testing.T) {
	model := writeFakeModel(t, "voice.onnx")
	batch := filepath.Join(t.TempDir(), "batch.txt")
	if err := os.WriteFile(batch, []byte("hello\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	cases := map[string][]string{
		"text+batch":       {"--text", "hello", "--batch", batch},
		"text+json-input":  {"--text", "hello", "--json-input"},
		"batch+json-input": {"--batch", batch, "--json-input"},
	}
	for name, extra := range cases {
		t.Run(name, func(t *testing.T) {
			resetInputModeState(t)
			args := append([]string{"--model", model}, extra...)
			_, _, err := runNoticeCLI(t, true, args...)
			if err == nil || !strings.Contains(err.Error(), "mutually exclusive") {
				t.Fatalf("expected a mutually-exclusive error, got: %v", err)
			}
		})
	}
}
