// Tests for the Issue #426 / PR #320 input-feed contract.
//
// MB-iSTFT-VITS2 + Voice Cloning exports declare speaker_embedding /
// speaker_embedding_mask unconditionally; mainline runtimes must feed
// zero embedding + mask=0 so the model falls back to emb_g(sid).
// These tests pin the contract in the Go runtime so the regression
// reported against docker/python-inference cannot re-emerge here.

package piperplus

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// buildInputNamesForTest calls the input-name construction newOnnxEngine
// uses (buildInputNames). The mask argument is whether the graph declares
// speaker_embedding_mask: it is fed only then (docs/spec/
// onnx-io-signature.toml [runtime_feed]). An earlier copy of the
// construction lived here and always added the mask, so these tests passed
// while the engine never fed it.
func buildInputNamesForTest(caps *ModelCapabilities, mask bool) []string {
	return buildInputNames(*caps, mask)
}

func contains(slice []string, value string) bool {
	for _, s := range slice {
		if s == value {
			return true
		}
	}
	return false
}

func TestBuildInputNames_BaseOnly(t *testing.T) {
	caps := &ModelCapabilities{}
	names := buildInputNamesForTest(caps, false)
	if len(names) != 3 {
		t.Errorf("expected 3 base inputs, got %d: %v", len(names), names)
	}
	for _, want := range []string{"input", "input_lengths", "scales"} {
		if !contains(names, want) {
			t.Errorf("base input %q missing: %v", want, names)
		}
	}
}

func TestBuildInputNames_SpeakerEmbeddingAddedWhenDeclared(t *testing.T) {
	// Issue #426: speaker_embedding declared in the ONNX graph must be
	// listed as a session input even if the request itself omits the
	// embedding — the engine fills in zero+mask=0 (buildFeed).
	caps := &ModelCapabilities{
		HasSpeakerID:        true,
		HasSpeakerEmbedding: true,
	}
	names := buildInputNamesForTest(caps, true)
	if !contains(names, "speaker_embedding") {
		t.Errorf("speaker_embedding missing: %v", names)
	}
	if !contains(names, "speaker_embedding_mask") {
		t.Errorf("speaker_embedding_mask missing: %v", names)
	}
}

func TestBuildInputNames_SpeakerEmbeddingAbsentByDefault(t *testing.T) {
	// Legacy non-MB-iSTFT exports must NOT receive these inputs (ORT
	// would reject them).
	caps := &ModelCapabilities{
		HasSpeakerID: true,
		HasProsody:   true,
	}
	names := buildInputNamesForTest(caps, false)
	if contains(names, "speaker_embedding") {
		t.Errorf("speaker_embedding leaked into legacy export: %v", names)
	}
	if contains(names, "speaker_embedding_mask") {
		t.Errorf("speaker_embedding_mask leaked into legacy export: %v", names)
	}
}

func TestBuildInputNames_OrderingProsodyBeforeEmbedding(t *testing.T) {
	// ONNX feed order: ..., prosody_features, speaker_embedding,
	// speaker_embedding_mask (matches export_onnx.py:505-515 and the
	// other runtime implementations — Python, Rust, C++).
	caps := &ModelCapabilities{
		HasSpeakerID:        true,
		HasLanguageID:       true,
		HasProsody:          true,
		HasSpeakerEmbedding: true,
	}
	names := buildInputNamesForTest(caps, true)

	idx := func(target string) int {
		for i, n := range names {
			if n == target {
				return i
			}
		}
		return -1
	}

	prosody := idx("prosody_features")
	emb := idx("speaker_embedding")
	mask := idx("speaker_embedding_mask")

	if prosody == -1 || emb == -1 || mask == -1 {
		t.Fatalf("expected all of prosody_features/speaker_embedding/mask present, got %v", names)
	}
	if prosody >= emb {
		t.Errorf("prosody_features must come before speaker_embedding: got %v", names)
	}
	if emb >= mask {
		t.Errorf("speaker_embedding must come before speaker_embedding_mask: got %v", names)
	}
}

func TestBuildInputNames_MaskOnlyWhenDeclared(t *testing.T) {
	// Every current zero-shot export declares speaker_embedding without
	// speaker_embedding_mask; ORT rejects an input the graph does not
	// declare, so the mask must not be listed for it.
	caps := &ModelCapabilities{
		HasLanguageID:       true,
		HasProsody:          true,
		HasSpeakerEmbedding: true,
	}
	names := buildInputNamesForTest(caps, false)
	if !contains(names, "speaker_embedding") {
		t.Errorf("speaker_embedding missing: %v", names)
	}
	if contains(names, "speaker_embedding_mask") {
		t.Errorf("speaker_embedding_mask listed for a graph that does not declare it: %v", names)
	}
}

// TestResolveSpeakerEmbeddingDim_Width: the width fed, checked and used by
// warmup is the graph's static width, else config.json's
// speaker_embedding_dim; a dynamic width without it fails with dim-unknown
// and no width is assumed (192 or 256). inspectModel reports a symbolic
// axis as -1 (ORT may also report 0).
func TestResolveSpeakerEmbeddingDim_Width(t *testing.T) {
	for _, tc := range []struct {
		name     string
		hasInput bool
		graphDim int64
		config   string // raw JSON; "" = key absent
		want     int64
		wantCode string
	}{
		{"static 192, no config", true, 192, "", 192, ""},
		{"static 256, no config", true, 256, "", 256, ""},
		{"static 192, config 192", true, 192, "192", 192, ""},
		{"static 192, config 256", true, 192, "256", 0, SpeakerEmbeddingErrConfigDimMismatch},
		{"symbolic -1, config 192", true, -1, "192", 192, ""},
		{"symbolic 0, config 256", true, 0, "256", 256, ""},
		{"symbolic, no config", true, -1, "", 0, SpeakerEmbeddingErrDimUnknown},
		{"symbolic, config null", true, -1, "null", 0, SpeakerEmbeddingErrDimUnknown},
		{"symbolic, config 0", true, -1, "0", 0, SpeakerEmbeddingErrInvalidConfigDim},
		{"symbolic, config -192", true, -1, "-192", 0, SpeakerEmbeddingErrInvalidConfigDim},
		{"symbolic, config 192.5", true, -1, "192.5", 0, SpeakerEmbeddingErrInvalidConfigDim},
		{"symbolic, config \"192\"", true, -1, `"192"`, 0, SpeakerEmbeddingErrInvalidConfigDim},
		{"symbolic, config true", true, -1, "true", 0, SpeakerEmbeddingErrInvalidConfigDim},
		{"static, config 1e2", true, 192, "1e2", 0, SpeakerEmbeddingErrInvalidConfigDim},
		{"no input, config 7", false, 0, "7", 0, ""},
		{"no input, config \"x\"", false, 0, `"x"`, 0, ""},
	} {
		var raw json.RawMessage
		if tc.config != "" {
			raw = json.RawMessage(tc.config)
		}
		got, err := resolveSpeakerEmbeddingDim(tc.hasInput, tc.graphDim, raw)
		if tc.wantCode != "" {
			var serr *SpeakerEmbeddingError
			want := "piper-plus: speaker_embedding: " + tc.wantCode
			if !errors.As(err, &serr) || serr.Code != tc.wantCode || !strings.HasPrefix(err.Error(), want) {
				t.Errorf("%s: (%d, %v), want an error starting with %q", tc.name, got, err, want)
			}
			continue
		}
		if err != nil || got != tc.want {
			t.Errorf("%s: (%d, %v), want %d", tc.name, got, err, tc.want)
		}
	}
}

// TestLoadConfig_SpeakerEmbeddingDimRaw: LoadConfig keeps the raw value, so
// a value that is not a JSON integer is invalid-config-dim when the width
// is resolved, not a JSON type error when the config is read.
func TestLoadConfig_SpeakerEmbeddingDimRaw(t *testing.T) {
	for raw, want := range map[string]string{`192`: "192", `"192"`: `"192"`, `192.5`: "192.5", `true`: "true"} {
		path := filepath.Join(t.TempDir(), "config.json")
		cfg := `{"audio":{"sample_rate":22050},"phoneme_id_map":{"_":[0]},"num_symbols":1,"num_speakers":1,"speaker_embedding_dim":` + raw + `}`
		if err := os.WriteFile(path, []byte(cfg), 0o600); err != nil {
			t.Fatal(err)
		}
		c, err := LoadConfig(path)
		if err != nil {
			t.Fatalf("LoadConfig(speaker_embedding_dim %s): %v", raw, err)
		}
		if got := string(c.SpeakerEmbeddingDim); got != want {
			t.Errorf("SpeakerEmbeddingDim = %s, want %s", got, want)
		}
	}
}

func TestOutputDtypeErrorPrefix(t *testing.T) {
	err := (&OnnxEngine{hasAudioOutput: true, audioDtype: 10}).checkAudioOutput() // 10 = FLOAT16
	if err == nil {
		t.Fatal("checkAudioOutput accepted a float16 audio output")
	}
	const prefix = "piper-plus: output: wrong-dtype"
	if !strings.HasPrefix(err.Error(), prefix) {
		t.Errorf("error %q does not start with %q", err, prefix)
	}
	if !strings.Contains(err.Error(), "float16") {
		t.Errorf("error %q does not name the dtype", err)
	}
	if err := (&OnnxEngine{hasAudioOutput: true, audioDtype: 1}).checkAudioOutput(); err != nil { // 1 = FLOAT
		t.Errorf("checkAudioOutput rejected float32: %v", err)
	}
}

func TestOutputMissingErrorPrefix(t *testing.T) {
	err := (&OnnxEngine{audioDtype: 1, graphOutputs: []string{"audio", "durations"}}).checkAudioOutput()
	var missing *OutputMissingError
	if !errors.As(err, &missing) {
		t.Fatalf("checkAudioOutput without an \"output\" output = %v, want *OutputMissingError", err)
	}
	const prefix = "piper-plus: output: missing"
	if !strings.HasPrefix(err.Error(), prefix) {
		t.Errorf("error %q does not start with %q", err, prefix)
	}
}

func TestCheckSpeakerEmbeddingDim(t *testing.T) {
	const prefix = "piper-plus: speaker_embedding: wrong-dim"
	for _, tc := range []struct {
		name     string
		declared int64
		hasInput bool
		got      int
		wantErr  bool
	}{
		{"declared 192, 192 given", 192, true, 192, false},
		{"declared 192, 193 given", 192, true, 193, true},
		{"declared 256, 192 given", 256, true, 192, true},
		{"resolved 256 (config), 256 given", 256, true, 256, false},
		{"resolved 256 (config), 192 given", 256, true, 192, true},
		// nil is "no embedding"; an empty, non-nil embedding is wrong-dim
		// (docs/spec/inference-input-contract.toml [speaker_embedding.api]).
		{"no embedding given (nil)", 192, true, -1, false},
		{"empty embedding given", 192, true, 0, true},
		{"graph without speaker_embedding", 0, false, 7, false},
		{"graph without speaker_embedding, empty given", 0, false, 0, false},
	} {
		e := &OnnxEngine{
			capabilities:        ModelCapabilities{HasSpeakerEmbedding: tc.hasInput},
			speakerEmbeddingDim: tc.declared,
		}
		var emb []float32
		if tc.got >= 0 {
			emb = make([]float32, tc.got)
		}
		err := e.checkSpeakerEmbeddingDim(emb)
		if (err != nil) != tc.wantErr {
			t.Errorf("%s: err = %v, want error %v", tc.name, err, tc.wantErr)
			continue
		}
		if err != nil && !strings.HasPrefix(err.Error(), prefix) {
			t.Errorf("%s: error %q does not start with %q", tc.name, err, prefix)
		}
	}
}

func TestModelCapabilities_HasSpeakerEmbeddingField(t *testing.T) {
	// Field-existence regression guard: if HasSpeakerEmbedding is
	// accidentally renamed/removed, this compile-time reference catches it.
	caps := ModelCapabilities{HasSpeakerEmbedding: true}
	if !caps.HasSpeakerEmbedding {
		t.Error("HasSpeakerEmbedding field must be settable and readable")
	}
}
