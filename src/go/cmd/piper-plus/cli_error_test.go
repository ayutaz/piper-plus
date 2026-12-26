package main

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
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

// writeFileAtomic replaces the file only when the write succeeded; a failed
// write leaves neither a new file nor a changed existing one, and no
// temporary file.
func TestWriteFileAtomic(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	path := filepath.Join(dir, "out.wav")
	failing := func(w io.Writer) error {
		_, _ = w.Write([]byte("partial"))
		return errors.New("boom")
	}

	if err := writeFileAtomic(path, failing); err == nil {
		t.Fatal("failed write returned nil")
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Errorf("failed write created %s (%v)", path, err)
	}

	if err := os.WriteFile(path, []byte("existing"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := writeFileAtomic(path, failing); err == nil {
		t.Fatal("failed write returned nil")
	}
	if data, _ := os.ReadFile(path); string(data) != "existing" {
		t.Errorf("failed write changed the existing file to %q", data)
	}

	if err := writeFileAtomic(path, func(w io.Writer) error {
		_, err := w.Write([]byte("new"))
		return err
	}); err != nil {
		t.Fatal(err)
	}
	if data, _ := os.ReadFile(path); string(data) != "new" {
		t.Errorf("successful write left %q", data)
	}
	entries, _ := os.ReadDir(dir)
	if len(entries) != 1 {
		t.Errorf("directory has %d entries, want only out.wav: %v", len(entries), entries)
	}
}
