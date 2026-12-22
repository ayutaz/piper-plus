package piperplus

// How config.json is interpreted (Issues #1071, #1082): the scales
// precedence, phoneme_type and the speaker_embedding width. The cases come
// from the fixture shared by every runtime,
// tests/fixtures/config/config_interpretation_cases.json
// (docs/spec/inference-input-contract.toml).

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/ayutaz/piper-plus/src/go/phonemize"
)

const configInterpretationFixture = "tests/fixtures/config/config_interpretation_cases.json"

type configInterpretationCases struct {
	Scales struct {
		Fallback map[string]float64 `json:"fallback"`
		Cases    []struct {
			Name            string              `json:"name"`
			ConfigInference *map[string]float64 `json:"config_inference"`
			Explicit        map[string]float64  `json:"explicit"`
			Expected        map[string]float64  `json:"expected"`
		} `json:"cases"`
	} `json:"scales"`
	PhonemeType struct {
		Default     string   `json:"default"`
		Accepted    []string `json:"accepted"`
		ErrorPrefix string   `json:"error_prefix"`
		ErrorCode   string   `json:"error_code"`
		Cases       []struct {
			Name          string `json:"name"`
			Present       bool   `json:"present"`
			Value         string `json:"value"`
			ExpectedKind  string `json:"expected_kind"`
			ExpectedError string `json:"expected_error"`
		} `json:"cases"`
	} `json:"phoneme_type"`
	SpeakerEmbeddingDim struct {
		ConfigKey   string `json:"config_key"`
		ErrorPrefix string `json:"error_prefix"`
		Cases       []struct {
			Name          string          `json:"name"`
			GraphDim      json.RawMessage `json:"graph_dim"`
			ConfigDim     *int            `json:"config_dim"`
			Expected      *int64          `json:"expected"`
			ExpectedError string          `json:"expected_error"`
		} `json:"cases"`
	} `json:"speaker_embedding_dim"`
}

func loadConfigInterpretationCases(t *testing.T) configInterpretationCases {
	t.Helper()
	_, file, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("runtime.Caller failed")
	}
	root := filepath.Clean(filepath.Join(filepath.Dir(file), "..", "..", ".."))
	data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(configInterpretationFixture)))
	if err != nil {
		t.Fatalf("read %s: %v", configInterpretationFixture, err)
	}
	var cases configInterpretationCases
	if err := json.Unmarshal(data, &cases); err != nil {
		t.Fatalf("parse %s: %v", configInterpretationFixture, err)
	}
	if len(cases.Scales.Cases) == 0 || len(cases.PhonemeType.Cases) == 0 || len(cases.SpeakerEmbeddingDim.Cases) == 0 {
		t.Fatalf("%s has an empty case list", configInterpretationFixture)
	}
	return cases
}

// writeInterpretationConfig writes a minimal single-language config.json
// with the given extra top-level keys and returns its path.
func writeInterpretationConfig(t *testing.T, extra map[string]any) string {
	t.Helper()
	cfg := map[string]any{
		"audio":          map[string]any{"sample_rate": 22050},
		"phoneme_id_map": map[string][]int64{"_": {0}, "^": {1}, "$": {2}},
		"num_symbols":    3,
		"num_speakers":   1,
	}
	for k, v := range extra {
		cfg[k] = v
	}
	data, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "config.json")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func approxEqual32(a float32, b float64) bool {
	return math.Abs(float64(a)-b) <= 1e-6
}

// TestConfigInterpretation_Scales resolves the scales of every fixture case
// through LoadConfig and ResolveSynthesisOptions, the function Synthesize,
// SynthesizeStream, the HTTP server and the CLI go through.
func TestConfigInterpretation_Scales(t *testing.T) {
	cases := loadConfigInterpretationCases(t)
	fb := cases.Scales.Fallback
	if !approxEqual32(DefaultNoiseScale, fb["noise_scale"]) ||
		!approxEqual32(DefaultLengthScale, fb["length_scale"]) ||
		!approxEqual32(DefaultNoiseW, fb["noise_w"]) {
		t.Fatalf("fallback = %v/%v/%v, fixture %v", DefaultNoiseScale, DefaultLengthScale, DefaultNoiseW, fb)
	}
	for _, tc := range cases.Scales.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			extra := map[string]any{}
			if tc.ConfigInference != nil {
				extra["inference"] = *tc.ConfigInference
			}
			cfg, err := LoadConfig(writeInterpretationConfig(t, extra))
			if err != nil {
				t.Fatalf("LoadConfig: %v", err)
			}
			var opts []SynthesisOption
			if v, ok := tc.Explicit["noise_scale"]; ok {
				opts = append(opts, WithNoiseScale(float32(v)))
			}
			if v, ok := tc.Explicit["length_scale"]; ok {
				opts = append(opts, WithLengthScale(float32(v)))
			}
			if v, ok := tc.Explicit["noise_w"]; ok {
				opts = append(opts, WithNoiseW(float32(v)))
			}
			check := func(what string, so SynthesisOptions) {
				t.Helper()
				got := map[string]float32{"noise_scale": so.NoiseScale, "length_scale": so.LengthScale, "noise_w": so.NoiseW}
				for key, want := range tc.Expected {
					if !approxEqual32(got[key], want) {
						t.Errorf("%s: %s = %v, want %v", what, key, got[key], want)
					}
				}
			}
			check("API options", ResolveSynthesisOptions(cfg, opts...))

			// The HTTP server: a JSON body with only the given fields.
			body, err := json.Marshal(tc.Explicit)
			if err != nil {
				t.Fatal(err)
			}
			var httpReq synthesizeRequest
			if err := json.Unmarshal(body, &httpReq); err != nil {
				t.Fatalf("decode %s: %v", body, err)
			}
			check("HTTP request", ResolveSynthesisOptions(cfg, httpReq.synthesisOptions()...))
		})
	}
}

// TestConfigInterpretation_PhonemeType loads every fixture case with
// LoadConfig and builds the phonemizer LoadVoice would build.
func TestConfigInterpretation_PhonemeType(t *testing.T) {
	cases := loadConfigInterpretationCases(t)
	for _, tc := range cases.PhonemeType.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			extra := map[string]any{}
			if tc.Present {
				extra["phoneme_type"] = tc.Value
			}
			cfg, err := LoadConfig(writeInterpretationConfig(t, extra))
			if tc.ExpectedError != "" {
				if err == nil {
					t.Fatalf("LoadConfig accepted phoneme_type %q (type %q)", tc.Value, cfg.PhonemeType)
				}
				msg := err.Error()
				if !strings.Contains(msg, cases.PhonemeType.ErrorPrefix+tc.ExpectedError) {
					t.Fatalf("error %q does not contain %q", msg, cases.PhonemeType.ErrorPrefix+tc.ExpectedError)
				}
				if !errors.Is(err, ErrUnsupportedPhonemeType) {
					t.Errorf("error %v is not ErrUnsupportedPhonemeType", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("LoadConfig: %v", err)
			}
			ph, err := createPhonemizer(cfg, nil)
			switch tc.ExpectedKind {
			case "multilingual":
				if err != nil {
					t.Fatalf("createPhonemizer: %v", err)
				}
				if _, ok := ph.(*phonemize.MultilingualPhonemizer); !ok {
					t.Errorf("phonemizer = %T, want *phonemize.MultilingualPhonemizer", ph)
				}
			case "openjtalk":
				// Without the openjtalk build tag the Japanese engine is
				// absent, and the error names it; with it, the dictionary
				// path is nil here. Either way the Japanese G2P was chosen.
				if err == nil {
					if _, ok := ph.(*phonemize.JapanesePhonemizer); !ok {
						t.Errorf("phonemizer = %T, want *phonemize.JapanesePhonemizer", ph)
					}
				} else if !strings.Contains(err.Error(), "OpenJTalk") && !strings.Contains(err.Error(), "japanese") {
					t.Errorf("createPhonemizer error %q does not come from the Japanese G2P", err)
				}
			default:
				t.Fatalf("unknown expected_kind %q", tc.ExpectedKind)
			}
		})
	}
}

// TestConfigInterpretation_PhonemeTypeLoadVoice: LoadVoice, the public entry
// point, fails on an unsupported phoneme_type before it opens the model.
func TestConfigInterpretation_PhonemeTypeLoadVoice(t *testing.T) {
	cases := loadConfigInterpretationCases(t)
	for _, tc := range cases.PhonemeType.Cases {
		if tc.ExpectedError == "" {
			continue
		}
		t.Run(tc.Name, func(t *testing.T) {
			cfgPath := writeInterpretationConfig(t, map[string]any{"phoneme_type": tc.Value})
			_, err := LoadVoice(context.Background(), filepath.Join(t.TempDir(), "model.onnx"), WithConfig(cfgPath))
			want := cases.PhonemeType.ErrorPrefix + tc.ExpectedError
			if err == nil || !strings.Contains(err.Error(), want) {
				t.Fatalf("LoadVoice error = %v, want one containing %q", err, want)
			}
		})
	}
}

// TestConfigInterpretation_SpeakerEmbeddingDim resolves the width of every
// fixture case with the function newOnnxEngine calls at load time.
func TestConfigInterpretation_SpeakerEmbeddingDim(t *testing.T) {
	cases := loadConfigInterpretationCases(t)
	if cases.SpeakerEmbeddingDim.ConfigKey != "speaker_embedding_dim" {
		t.Fatalf("config_key = %q", cases.SpeakerEmbeddingDim.ConfigKey)
	}
	for _, tc := range cases.SpeakerEmbeddingDim.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			hasInput := true
			var graphDim int64
			switch raw := strings.TrimSpace(string(tc.GraphDim)); raw {
			case "null":
				hasInput = false
			case `"dynamic"`:
				graphDim = -1
			default:
				if err := json.Unmarshal(tc.GraphDim, &graphDim); err != nil {
					t.Fatalf("graph_dim %s: %v", raw, err)
				}
			}
			// The config key is read by LoadConfig.
			extra := map[string]any{}
			if tc.ConfigDim != nil {
				extra["speaker_embedding_dim"] = *tc.ConfigDim
			}
			cfg, err := LoadConfig(writeInterpretationConfig(t, extra))
			if err != nil {
				t.Fatalf("LoadConfig: %v", err)
			}
			got, err := resolveSpeakerEmbeddingDim(hasInput, graphDim, cfg.SpeakerEmbeddingDim)
			if tc.ExpectedError != "" {
				want := cases.SpeakerEmbeddingDim.ErrorPrefix + tc.ExpectedError
				if err == nil || !strings.Contains(err.Error(), want) {
					t.Fatalf("error = %v (dim %d), want one containing %q", err, got, want)
				}
				var serr *SpeakerEmbeddingError
				if !errors.As(err, &serr) || serr.Code != tc.ExpectedError {
					t.Errorf("error %v is not a *SpeakerEmbeddingError with code %q", err, tc.ExpectedError)
				}
				return
			}
			if err != nil {
				t.Fatalf("resolveSpeakerEmbeddingDim: %v", err)
			}
			if tc.Expected == nil {
				if got != 0 {
					t.Errorf("dim = %d, want none (no speaker_embedding input)", got)
				}
				return
			}
			if got != *tc.Expected {
				t.Errorf("dim = %d, want %d", got, *tc.Expected)
			}
		})
	}
}
