//go:build integration

package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestCLI_OnnxIOKinds runs every case of tests/fixtures/onnx_io_kinds/
// cases.json through the CLI (--batch with phoneme_ids, and
// --speaker-embedding for the kinds that take one). The CLI must feed exactly
// the inputs each graph declares (docs/spec/onnx-io-signature.toml
// [runtime_feed]) and write audio; a model whose audio output is not float32
// must fail with "piper-plus: output: wrong-dtype".
func TestCLI_OnnxIOKinds(t *testing.T) {
	if os.Getenv("ONNX_RUNTIME_SHARED_LIBRARY_PATH") == "" {
		t.Skip("ONNX_RUNTIME_SHARED_LIBRARY_PATH not set")
	}
	raw, err := os.ReadFile(repoFixturePath(t, "tests/fixtures/onnx_io_kinds/cases.json"))
	if err != nil {
		t.Fatal(err)
	}
	var fx struct {
		PhonemeIDs []int64 `json:"phoneme_ids"`
		Cases      []struct {
			Name                string `json:"name"`
			Model               string `json:"model"`
			Config              string `json:"config"`
			SpeakerEmbeddingDim *int   `json:"speaker_embedding_dim"`
			LanguageID          *int64 `json:"language_id"`
			Expect              string `json:"expect"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(raw, &fx); err != nil {
		t.Fatal(err)
	}
	if len(fx.Cases) == 0 {
		t.Fatal("no cases")
	}

	saved := []string{modelPath, configPath, batchFile, outputDir, speakerEmbedding}
	savedEmb := resolvedSpeakerEmbedding
	t.Cleanup(func() {
		modelPath, configPath, batchFile, outputDir, speakerEmbedding = saved[0], saved[1], saved[2], saved[3], saved[4]
		resolvedSpeakerEmbedding = savedEmb
		rootCmd.SetArgs(nil)
	})

	for _, c := range fx.Cases {
		t.Run(c.Name, func(t *testing.T) {
			dir := t.TempDir()
			line := map[string]any{"phoneme_ids": fx.PhonemeIDs}
			if c.LanguageID != nil {
				line["language_id"] = *c.LanguageID
			}
			lineJSON, err := json.Marshal(line)
			if err != nil {
				t.Fatal(err)
			}
			batch := filepath.Join(dir, "batch.jsonl")
			if err := os.WriteFile(batch, append(lineJSON, '\n'), 0o600); err != nil {
				t.Fatal(err)
			}
			config := repoFixturePath(t, c.Config)

			type run struct {
				label string
				extra []string
			}
			runs := []run{{label: "zero-fallback"}}
			if c.SpeakerEmbeddingDim != nil {
				runs = append(runs, run{"speaker-embedding",
					[]string{"--speaker-embedding", writeRawEmbedding(t, dir, *c.SpeakerEmbeddingDim)}})
			}
			// Both orders: a run must not see the previous run's embedding.
			if len(runs) == 2 {
				runs = append(runs, runs[0])
			}
			for i, r := range runs {
				label, extra := r.label, r.extra
				outDir := filepath.Join(dir, fmt.Sprintf("out-%d-%s", i, label))
				if err := os.MkdirAll(outDir, 0o750); err != nil {
					t.Fatal(err)
				}
				// The CLI is one-shot: flags not given, and the embedding it
				// resolved, keep the value of the previous run.
				speakerEmbedding = ""
				resolvedSpeakerEmbedding = nil
				rootCmd.SetArgs(append([]string{
					"--model", repoFixturePath(t, c.Model), "--config", config,
					"--batch", batch, "--output-dir", outDir,
				}, extra...))
				err := rootCmd.Execute()
				switch c.Expect {
				case "audio":
					if err != nil {
						t.Fatalf("%s: piper-plus: %v", label, err)
					}
					info, statErr := os.Stat(filepath.Join(outDir, "line_001.wav"))
					if statErr != nil {
						t.Fatalf("%s: no wav written: %v", label, statErr)
					}
					if info.Size() <= 44 {
						t.Errorf("%s: wav has no samples (%d bytes)", label, info.Size())
					}
				case "error":
					if err == nil || !strings.Contains(err.Error(), "piper-plus: output: wrong-dtype") {
						t.Errorf("%s: err = %v, want piper-plus: output: wrong-dtype", label, err)
					}
				default:
					t.Fatalf("unknown expect %q", c.Expect)
				}
			}
		})
	}
}

// writeRawEmbedding writes dim float32 little-endian values (unit L2 norm).
func writeRawEmbedding(t *testing.T, dir string, dim int) string {
	t.Helper()
	buf := make([]byte, 4*dim)
	v := float32(1 / math.Sqrt(float64(dim)))
	for i := 0; i < dim; i++ {
		binary.LittleEndian.PutUint32(buf[4*i:], math.Float32bits(v))
	}
	path := filepath.Join(dir, fmt.Sprintf("emb%d.bin", dim))
	if err := os.WriteFile(path, buf, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}
