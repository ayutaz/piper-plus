//go:build integration

package piperplus

import (
	"bytes"
	"context"
	"log/slog"
	"strings"
	"testing"
)

// TestConfigureSessionOptions_AppliesContract checks the one session setting
// the ORT C API lets us read back (a session config entry). The others
// (threads, optimization level, execution mode, arena, mem pattern) have no
// getter; their values are pinned by ort_session_contract_test.go.
func TestConfigureSessionOptions_AppliesContract(t *testing.T) {
	t.Setenv(envIntraThreads, "2")
	opts, err := configureSessionOptions("cpu", slog.New(slog.NewTextHandler(&bytes.Buffer{}, nil)))
	if err != nil {
		t.Fatalf("configureSessionOptions: %v", err)
	}
	defer func() { _ = opts.Destroy() }()

	got, err := opts.GetSessionConfigEntry(dynamicBlockBaseKey)
	if err != nil {
		t.Fatalf("GetSessionConfigEntry(%s): %v", dynamicBlockBaseKey, err)
	}
	if got != "4" {
		t.Errorf("%s = %q, want \"4\"", dynamicBlockBaseKey, got)
	}
}

func loadVoiceWithLog(t *testing.T, opts ...LoadOption) string {
	t.Helper()
	modelPath := testModelPath(t)
	var buf bytes.Buffer
	logger := slog.New(slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelDebug}))
	v, err := LoadVoice(context.Background(), modelPath, append(opts, WithLogger(logger))...)
	if err != nil {
		t.Fatalf("LoadVoice: %v", err)
	}
	_ = v.Close()
	return buf.String()
}

func TestLoadVoice_RunsWarmup(t *testing.T) {
	t.Setenv(envDisableWarmup, "")
	log := loadVoiceWithLog(t)
	if !strings.Contains(log, "warmup completed") {
		t.Errorf("LoadVoice did not log a completed warmup:\n%s", log)
	}
	if strings.Contains(log, "warmup failed") {
		t.Errorf("warmup failed on the test model:\n%s", log)
	}
}

func TestLoadVoice_WithNoWarmupSkipsWarmup(t *testing.T) {
	t.Setenv(envDisableWarmup, "")
	log := loadVoiceWithLog(t, WithNoWarmup())
	if strings.Contains(log, "warmup completed") {
		t.Errorf("WithNoWarmup did not skip the warmup:\n%s", log)
	}
}

func TestLoadVoice_DisableWarmupEnvSkipsWarmup(t *testing.T) {
	t.Setenv(envDisableWarmup, "yes")
	log := loadVoiceWithLog(t)
	if strings.Contains(log, "warmup completed") {
		t.Errorf("%s=yes did not skip the warmup:\n%s", envDisableWarmup, log)
	}
}

// TestOnnxEngineWarmup runs the warmup on both test models: the multilingual
// model (lid, prosody_features) and the zero-shot model (speaker_embedding,
// whose declared width the warmup must use).
func TestOnnxEngineWarmup(t *testing.T) {
	for _, tc := range []struct {
		name string
		path string
	}{
		{"multilingual", testModelPath(t)},
		{"zero_shot", zeroShotModelPath(t)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			config, err := LoadConfig(tc.path + ".json")
			if err != nil {
				t.Fatalf("LoadConfig: %v", err)
			}
			opts, err := configureSessionOptions("cpu", slog.Default())
			if err != nil {
				t.Fatalf("configureSessionOptions: %v", err)
			}
			defer func() { _ = opts.Destroy() }()
			engine, err := newOnnxEngine(tc.path, config, opts, slog.Default())
			if err != nil {
				t.Fatalf("newOnnxEngine: %v", err)
			}
			defer engine.Close()
			if engine.capabilities.HasSpeakerEmbedding && engine.speakerEmbeddingDim <= 0 {
				t.Errorf("speakerEmbeddingDim = %d, want the declared width", engine.speakerEmbeddingDim)
			}
			if err := engine.warmup(defaultWarmupRuns); err != nil {
				t.Fatalf("warmup: %v", err)
			}
		})
	}
}
