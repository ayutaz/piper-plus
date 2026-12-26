package main

import (
	"bytes"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Issue #1422: on a zero-shot model (speaker_embedding input, no
// speaker_embedding_mask) a --speaker-embedding file is padded with zeros or
// truncated to the width resolved at load (the graph's static width, else
// config.json's speaker_embedding_dim) with a warning, as the Rust / C# / C++
// CLIs do. Other models get the values as read, and the engine rejects a
// count other than their width as wrong-dim (#1082).
func TestFitSpeakerEmbeddingForModel(t *testing.T) {
	seq := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(i + 1)
		}
		return out
	}

	cases := []struct {
		name     string
		in       []float32
		zeroShot bool
		dim      int // Voice.SpeakerEmbeddingDim: the width resolved at load
		wantLen  int
		wantWarn bool
	}{
		{"zero-shot shorter is padded", seq(4), true, 192, 192, true},
		{"zero-shot longer is truncated", seq(256), true, 192, 192, true},
		{"zero-shot exact is unchanged", seq(192), true, 192, 192, false},
		{"zero-shot pads to the graph width", seq(192), true, 256, 256, true},
		{"zero-shot truncates to the graph width", seq(300), true, 256, 256, true},
		{"not zero-shot shorter is unchanged", seq(4), false, 192, 4, false},
		{"not zero-shot longer is unchanged", seq(256), false, 192, 256, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var buf bytes.Buffer
			logger := slog.New(slog.NewTextHandler(&buf, nil))

			got := fitSpeakerEmbeddingForModel(tc.in, tc.zeroShot, tc.dim, logger)

			if len(got) != tc.wantLen {
				t.Fatalf("len = %d, want %d", len(got), tc.wantLen)
			}
			n := min(len(tc.in), tc.wantLen)
			for i := 0; i < n; i++ {
				if got[i] != tc.in[i] {
					t.Fatalf("value[%d] = %v, want %v", i, got[i], tc.in[i])
				}
			}
			for i := n; i < len(got); i++ {
				if got[i] != 0 {
					t.Fatalf("padding value[%d] = %v, want 0", i, got[i])
				}
			}

			wantMsg := fmt.Sprintf("Speaker embedding has %d values, expected %d; padding/truncating", len(tc.in), tc.dim)
			logged := buf.String()
			if tc.wantWarn {
				if !strings.Contains(logged, "level=WARN") || !strings.Contains(logged, wantMsg) {
					t.Fatalf("want warning %q, log was %q", wantMsg, logged)
				}
			} else if logged != "" {
				t.Fatalf("want no log, got %q", logged)
			}
		})
	}
}

// An empty --speaker-embedding file (no values) is rejected by the CLI, even
// for a zero-shot model: padding it would synthesize an all-zero speaker and
// hide the broken file. It is "piper-plus: speaker_embedding: unreadable"
// (docs/spec/onnx-io-signature.toml [runtime_feed]). The file is read before
// the model is loaded, so the check needs no ONNX Runtime.
func TestCLI_EmptySpeakerEmbeddingFileIsRejected(t *testing.T) {
	dir := t.TempDir()
	empty := filepath.Join(dir, "empty.bin")
	if err := os.WriteFile(empty, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	model := filepath.Join("..", "..", "..", "..", "test", "models", "zero-shot-test.onnx")
	if _, err := os.Stat(model); err != nil {
		t.Fatalf("zero-shot test model: %v", err)
	}

	savedModel, savedText, savedEmb, savedOut := modelPath, textInput, speakerEmbedding, outputFile
	t.Cleanup(func() {
		modelPath, textInput, speakerEmbedding, outputFile = savedModel, savedText, savedEmb, savedOut
		rootCmd.SetArgs(nil)
	})
	rootCmd.SetArgs([]string{
		"--model", model, "--text", "hello", "--speaker-embedding", empty,
		"--output-file", filepath.Join(dir, "out.wav"),
	})
	err := rootCmd.Execute()
	if err == nil || !strings.HasPrefix(formatCLIError(err), "piper-plus: speaker_embedding: unreadable") {
		t.Fatalf("error = %v, want piper-plus: speaker_embedding: unreadable", err)
	}
	if _, statErr := os.Stat(filepath.Join(dir, "out.wav")); statErr == nil {
		t.Fatal("an output file was written for an empty speaker embedding")
	}
}
