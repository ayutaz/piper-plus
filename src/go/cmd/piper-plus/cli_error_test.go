package main

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/ayutaz/piper-plus/src/go/piperplus"
)

// A failed run prints one stderr line that starts with "piper-plus: "
// (docs/spec/onnx-io-signature.toml [runtime_feed.cli]); a contract error
// in the chain comes first, the CLI's context after it in brackets.
func TestFormatCLIError(t *testing.T) {
	t.Parallel()
	dimErr := &piperplus.SpeakerEmbeddingError{Code: piperplus.SpeakerEmbeddingErrWrongDim, Detail: "got 193 values, the model takes 192"}
	idErr := &piperplus.JSONLIDError{Field: "speaker_id", Code: piperplus.JSONLIDErrWrongDtype, Value: `"1"`}
	for _, tc := range []struct {
		err  error
		want string
	}{
		{
			fmt.Errorf("synthesis failed on line 2: %w", dimErr),
			"piper-plus: speaker_embedding: wrong-dim (got 193 values, the model takes 192) [synthesis failed on line 2]",
		},
		{
			fmt.Errorf("line 1: %w", idErr),
			`piper-plus: speaker_id: wrong-dtype ("1"; want a JSON integer >= 0) [line 1]`,
		},
		{&piperplus.OutputMissingError{Outputs: []string{"audio"}}, `piper-plus: output: missing (no output named "output"; the model declares [audio])`},
		{errors.New("model path required: specify --model"), "piper-plus: model path required: specify --model"},
		{errors.New("piperplus: voice is closed"), "piper-plus: voice is closed"},
		{errors.New("onnxruntime said:\n index: 1 Got: 193\n Please fix"), "piper-plus: onnxruntime said: index: 1 Got: 193 Please fix"},
	} {
		got := formatCLIError(tc.err)
		if got != tc.want {
			t.Errorf("formatCLIError(%q)\n got  %q\n want %q", tc.err, got, tc.want)
		}
		if strings.Contains(got, "\n") || !strings.HasPrefix(got, "piper-plus: ") {
			t.Errorf("formatCLIError(%q) = %q: not one piper-plus: line", tc.err, got)
		}
	}
}

// writeOutput writes the path itself (docs/spec/output-file-contract.toml
// [regular_path], which replaced the temporary file and rename): an existing
// file keeps its mode, no temporary file is left, and a failed write is the
// one write-failed line naming the path as given.
func TestWriteOutputRegularPath(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	path := filepath.Join(dir, "out.wav")
	if err := os.WriteFile(path, []byte("existing content"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := writeOutput(subsystemOutputFile, path, func(w io.Writer) error {
		_, err := w.Write([]byte("new"))
		return err
	}); err != nil {
		t.Fatal(err)
	}
	if data, _ := os.ReadFile(path); string(data) != "new" {
		t.Errorf("write left %q, want the file truncated to %q", data, "new")
	}
	if st, err := os.Stat(path); err != nil {
		t.Fatal(err)
	} else if runtime.GOOS != "windows" && st.Mode().Perm() != 0o600 {
		t.Errorf("mode %#o, want the existing 0600 kept", st.Mode().Perm())
	}
	entries, _ := os.ReadDir(dir)
	if len(entries) != 1 {
		t.Errorf("directory has %d entries, want only out.wav: %v", len(entries), entries)
	}

	err := writeOutput(subsystemOutputFile, path, func(w io.Writer) error {
		return errors.New("disk full")
	})
	var oe *outputError
	if !errors.As(err, &oe) || oe.Code != codeWriteFailed {
		t.Fatalf("failed write returned %v, want a write-failed outputError", err)
	}
	want := "piper-plus: output-file: write-failed (" + path + ": disk full)"
	if got := cliErrorLine(fmt.Errorf("context: %w", err)); got != want {
		t.Errorf("error line %q, want %q", got, want)
	}
}

// A synthesis that failed inside ONNX Runtime is the inference line, on one
// line, with no context after it.
func TestCLIErrorLineInferenceRunFailed(t *testing.T) {
	t.Parallel()
	err := fmt.Errorf("synthesis failed on line 2: %w", &piperplus.InferenceError{
		Msg: "ONNX inference failed", Err: errors.New("Non-zero status code\n returned while running Gather"), RunFailed: true,
	})
	want := "piper-plus: inference: run-failed (Non-zero status code returned while running Gather)"
	if got := cliErrorLine(err); got != want {
		t.Errorf("cliErrorLine = %q, want %q", got, want)
	}
	// Building the inputs is not an ONNX Runtime run.
	other := &piperplus.InferenceError{Msg: "failed to create input tensors", Err: errors.New("bad shape")}
	if got := cliErrorLine(other); strings.HasPrefix(got, "piper-plus: inference: run-failed") {
		t.Errorf("cliErrorLine(%v) = %q, want the formatCLIError line", other, got)
	}
}
