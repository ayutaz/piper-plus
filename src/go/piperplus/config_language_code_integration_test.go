//go:build integration

package piperplus

// A phoneme_type "multilingual" config without a language_id_map is read
// over the default languages whatever its "language" block says, as Python
// PiperVoice._multilingual_languages and Rust VoiceConfig::phonemizer_languages
// read it (docs/spec/inference-input-contract.toml [phoneme_type]:
// phonemizer_depends_on = "phoneme_type"). test/models/zero-shot-test.onnx.json
// is such a config with language.code "en_US", a code no phonemizer takes:
// LoadVoice failed on it with `unsupported language "en_US"` (#1442,
// Runtime Parity Deep run 52248703971, cases zero-shot-speaker*).

import (
	"context"
	"encoding/json"
	"log/slog"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"sort"
	"strings"
	"testing"
)

func TestLoadVoice_MultilingualConfigIgnoresItsLanguageCode(t *testing.T) {
	if os.Getenv("ONNX_RUNTIME_SHARED_LIBRARY_PATH") == "" {
		t.Skip("ONNX_RUNTIME_SHARED_LIBRARY_PATH not set")
	}
	root := e2eRepoRoot(t)
	// Copied so that no ORT cache is written next to the test model.
	dir := t.TempDir()
	for _, ext := range []string{".onnx", ".onnx.json"} {
		data, err := os.ReadFile(filepath.Join(root, "test", "models", "zero-shot-test"+ext))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "zero-shot-test"+ext), data, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	model := filepath.Join(dir, "zero-shot-test.onnx")
	config, err := LoadConfig(model + ".json")
	if err != nil {
		t.Fatal(err)
	}
	if config.PhonemeType != PhonemeTypeMultilingual || config.hasLanguageIDMap() ||
		config.Language == nil || config.Language.Code != "en_US" {
		t.Fatalf("the test model's config changed: phoneme_type %q, map %v, language %+v",
			config.PhonemeType, config.LanguageIDMap, config.Language)
	}

	logger := slog.New(slog.NewTextHandler(&lockedBuffer{}, nil))
	v, err := LoadVoice(context.Background(), model, WithLogger(logger), WithNoWarmup())
	if err != nil {
		t.Fatalf("LoadVoice: %v", err)
	}
	t.Cleanup(func() { _ = v.Close() })

	want := map[string]int64{"ja": 0, "en": 0, "zh": 0, "es": 0, "fr": 0, "pt": 0}
	if got := dictionaryLanguages(v.config); !reflect.DeepEqual(got, want) {
		t.Errorf("dictionaryLanguages = %v, want the six default languages %v", got, want)
	}
	// English text is read without --language, and a Spanish code reads
	// Spanish: the phonemizer is the multilingual one, not one for "en_US".
	for _, lang := range []string{"", "es", "pt-PT"} {
		so := defaultSynthesisOptions()
		so.Language = lang
		if _, _, err := v.prepareSynthesisRequest("hola amigo", so); err != nil {
			t.Errorf("language %q: %v", lang, err)
		}
	}
}

// TestLoadVoice_DefaultLanguagesFixture loads test/models/zero-shot-test.onnx
// with each config of the fixture's default_languages section in place of
// its own phoneme_type / language / language_id_map / num_languages: the
// upstream voice shape (no phoneme_type, language.code "en_GB") among them,
// which Public Base Runtime run 52248707851 could not load (amy-low and the
// other upstream voices: `unsupported language "en_US"` / "en_GB").
func TestLoadVoice_DefaultLanguagesFixture(t *testing.T) {
	if os.Getenv("ONNX_RUNTIME_SHARED_LIBRARY_PATH") == "" {
		t.Skip("ONNX_RUNTIME_SHARED_LIBRARY_PATH not set")
	}
	root := e2eRepoRoot(t)
	model, err := os.ReadFile(filepath.Join(root, "test", "models", "zero-shot-test.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	rawConfig, err := os.ReadFile(filepath.Join(root, "test", "models", "zero-shot-test.onnx.json"))
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range loadConfigInterpretationCases(t).DefaultLanguages.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			var cfg map[string]any
			if err := json.Unmarshal(rawConfig, &cfg); err != nil {
				t.Fatal(err)
			}
			for _, key := range []string{"phoneme_type", "language", "language_id_map", "num_languages"} {
				delete(cfg, key)
			}
			for k, v := range tc.Config {
				cfg[k] = v
			}
			data, err := json.Marshal(cfg)
			if err != nil {
				t.Fatal(err)
			}
			dir := t.TempDir()
			path := filepath.Join(dir, "voice.onnx")
			if err := os.WriteFile(path, model, 0o600); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(path+".json", data, 0o600); err != nil {
				t.Fatal(err)
			}
			logger := slog.New(slog.NewTextHandler(&lockedBuffer{}, nil))
			v, err := LoadVoice(context.Background(), path, WithLogger(logger), WithNoWarmup())
			if err != nil {
				t.Fatalf("LoadVoice: %v", err)
			}
			t.Cleanup(func() { _ = v.Close() })
			got := make([]string, 0)
			if tc.Language == "" {
				for code := range dictionaryLanguages(v.config) {
					got = append(got, code)
				}
			} else if lp, ok := v.phonemizerFor(tc.Language).(interface{ LanguageCode() string }); ok {
				// The code "sv" adds Swedish to the phonemizer, not to the
				// dictionaries (Swedish needs none).
				got = strings.Split(lp.LanguageCode(), "-")
				if !slices.Contains(got, "ja") {
					got = append(got, "ja") // skipped without the OpenJTalk engine
				}
			}
			sort.Strings(got)
			if !reflect.DeepEqual(got, tc.ExpectedLanguages) {
				t.Errorf("languages %v, want %v", got, tc.ExpectedLanguages)
			}
			so := defaultSynthesisOptions()
			so.Language = tc.Language
			if _, _, err := v.prepareSynthesisRequest("hello", so); err != nil {
				t.Errorf("text: %v", err)
			}
		})
	}
}
