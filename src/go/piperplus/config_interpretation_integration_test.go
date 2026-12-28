//go:build integration

package piperplus

// LoadVoice resolves the speaker_embedding width from the model graph and
// config.json's speaker_embedding_dim (#1082,
// tests/fixtures/config/config_interpretation_cases.json), and uses it for
// the zero placeholder and the check of the caller's embedding.

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// configWithEmbeddingDim writes a copy of modelPath's sidecar config with
// speaker_embedding_dim set to the raw JSON value dim (nil or null = key
// absent) and the extra keys merged in.
func configWithEmbeddingDim(t *testing.T, modelPath string, dim json.RawMessage, extra map[string]any) string {
	t.Helper()
	data, err := os.ReadFile(modelPath + ".json")
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(data, &cfg); err != nil {
		t.Fatal(err)
	}
	for k, v := range extra {
		cfg[k] = v
	}
	delete(cfg, "speaker_embedding_dim")
	if raw := strings.TrimSpace(string(dim)); raw != "" && raw != "null" {
		cfg["speaker_embedding_dim"] = dim
	}
	out, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "config.json")
	if err := os.WriteFile(path, out, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

// zeroShotConfigWith writes a copy of the zero-shot test model's config with
// speaker_embedding_dim set to the raw JSON value dim (nil = key absent).
// Its language.code "en_US" stays: a "multilingual" config without a
// language_id_map is read over the default languages whatever its language
// block says (#1442; before, this helper set the code to "en" so that
// LoadVoice could build a phonemizer).
func zeroShotConfigWith(t *testing.T, modelPath string, dim json.RawMessage) string {
	t.Helper()
	return configWithEmbeddingDim(t, modelPath, dim, nil)
}

// TestLoadVoice_SpeakerEmbeddingDimResolvedAtLoad loads the fixture cases
// whose graph a test model has through LoadVoice: graph_dim 192 with
// zero-shot-test.onnx (static width 192) and graph_dim null with
// PIPER_PLUS_TEST_MODEL (multilingual-test-medium.onnx, no speaker_embedding
// input). The dynamic-width cases have no test model; the unit test
// TestConfigInterpretation_SpeakerEmbeddingDim covers them through
// LoadConfig and the resolver newOnnxEngine calls.
func TestLoadVoice_SpeakerEmbeddingDimResolvedAtLoad(t *testing.T) {
	cases := loadConfigInterpretationCases(t)
	ran := map[string]int{}
	for _, tc := range cases.SpeakerEmbeddingDim.Cases {
		graph := strings.TrimSpace(string(tc.GraphDim))
		if graph != "192" && graph != "null" {
			continue
		}
		t.Run(tc.Name, func(t *testing.T) {
			var cfgPath, modelPath string
			if graph == "192" {
				modelPath = zeroShotModelPath(t)
				cfgPath = zeroShotConfigWith(t, modelPath, tc.ConfigDim)
			} else {
				modelPath = testModelPath(t)
				cfgPath = configWithEmbeddingDim(t, modelPath, tc.ConfigDim, nil)
			}
			ran[graph]++
			voice, err := LoadVoice(context.Background(), modelPath, WithConfig(cfgPath), WithNoWarmup())
			if tc.ExpectedError != "" {
				want := cases.SpeakerEmbeddingDim.ErrorPrefix + tc.ExpectedError
				if err == nil {
					_ = voice.Close()
					t.Fatalf("LoadVoice succeeded, want an error containing %q", want)
				}
				var serr *SpeakerEmbeddingError
				if !strings.Contains(err.Error(), want) || !errors.As(err, &serr) || serr.Code != tc.ExpectedError {
					t.Fatalf("LoadVoice error = %v, want a *SpeakerEmbeddingError containing %q", err, want)
				}
				return
			}
			if err != nil {
				t.Fatalf("LoadVoice: %v", err)
			}
			defer voice.Close()
			var want int64
			if tc.Expected != nil {
				want = *tc.Expected
			}
			if got := voice.engine.speakerEmbeddingDim; got != want {
				t.Errorf("speakerEmbeddingDim = %d, want %d", got, want)
			}
		})
	}
	if ran["192"] == 0 {
		t.Fatal("no graph_dim 192 case ran")
	}
}

// TestSynthesizeFromIDs_SpeakerEmbeddingWidth: no embedding sends a zero
// vector of the resolved width; an embedding of another width fails with
// wrong-dim before inference.
func TestSynthesizeFromIDs_SpeakerEmbeddingWidth(t *testing.T) {
	modelPath := zeroShotModelPath(t)
	voice, err := LoadVoice(context.Background(), modelPath,
		WithConfig(zeroShotConfigWith(t, modelPath, nil)))
	if err != nil {
		t.Fatalf("LoadVoice: %v", err)
	}
	defer voice.Close()
	ids := []int64{1, 0, 8, 0, 5, 0, 12, 0, 12, 0, 15, 0, 2}

	if _, err := voice.SynthesizeFromIDs(context.Background(), NewSynthesisRequest(ids)); err != nil {
		t.Fatalf("SynthesizeFromIDs without an embedding: %v", err)
	}

	req := NewSynthesisRequest(ids, WithSpeakerEmbedding(make([]float32, 256)))
	_, err = voice.SynthesizeFromIDs(context.Background(), req)
	var serr *SpeakerEmbeddingError
	if err == nil || !errors.As(err, &serr) || serr.Code != "wrong-dim" ||
		!strings.Contains(err.Error(), "piper-plus: speaker_embedding: wrong-dim") {
		t.Fatalf("256-wide embedding on a 192-wide model: error = %v, want wrong-dim", err)
	}

	emb := make([]float32, 192)
	emb[0] = 1
	if _, err := voice.SynthesizeFromIDs(context.Background(), NewSynthesisRequest(ids, WithSpeakerEmbedding(emb))); err != nil {
		t.Fatalf("192-wide embedding: %v", err)
	}
}
