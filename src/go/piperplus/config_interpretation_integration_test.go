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

// zeroShotConfigWith writes a copy of the zero-shot test model's config with
// speaker_embedding_dim set (nil = key absent). language.code is set to "en"
// so LoadVoice can build the English G2P for the single-language model.
func zeroShotConfigWith(t *testing.T, modelPath string, dim *int) string {
	t.Helper()
	data, err := os.ReadFile(modelPath + ".json")
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(data, &cfg); err != nil {
		t.Fatal(err)
	}
	cfg["language"] = map[string]any{"code": "en"}
	delete(cfg, "speaker_embedding_dim")
	if dim != nil {
		cfg["speaker_embedding_dim"] = *dim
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

func TestLoadVoice_SpeakerEmbeddingDimResolvedAtLoad(t *testing.T) {
	modelPath := zeroShotModelPath(t)
	intp := func(v int) *int { return &v }
	for _, tc := range []struct {
		name      string
		configDim *int
		wantDim   int64
		wantCode  string
	}{
		// zero-shot-test.onnx declares a static width of 192.
		{"graph_192_no_config", nil, 192, ""},
		{"graph_192_config_192", intp(192), 192, ""},
		{"graph_192_config_256", intp(256), 0, "config-dim-mismatch"},
		{"graph_192_config_zero", intp(0), 0, "invalid-config-dim"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			voice, err := LoadVoice(context.Background(), modelPath,
				WithConfig(zeroShotConfigWith(t, modelPath, tc.configDim)), WithNoWarmup())
			if tc.wantCode != "" {
				want := "piper-plus: speaker_embedding: " + tc.wantCode
				if err == nil {
					_ = voice.Close()
					t.Fatalf("LoadVoice succeeded, want an error containing %q", want)
				}
				var serr *SpeakerEmbeddingError
				if !strings.Contains(err.Error(), want) || !errors.As(err, &serr) || serr.Code != tc.wantCode {
					t.Fatalf("LoadVoice error = %v, want a *SpeakerEmbeddingError containing %q", err, want)
				}
				return
			}
			if err != nil {
				t.Fatalf("LoadVoice: %v", err)
			}
			defer voice.Close()
			if got := voice.engine.speakerEmbeddingDim; got != tc.wantDim {
				t.Errorf("speakerEmbeddingDim = %d, want %d", got, tc.wantDim)
			}
		})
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
