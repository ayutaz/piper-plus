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
	"io"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"sort"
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
			Name    string `json:"name"`
			Present bool   `json:"present"`
			// Value is the raw JSON value: a string, or null / a number
			// for the cases that are not a string.
			Value json.RawMessage `json:"value"`
			// Config holds other config keys written with phoneme_type
			// (num_languages, language_id_map); expected_kind does not
			// depend on them.
			Config        map[string]any `json:"config"`
			ExpectedKind  string         `json:"expected_kind"`
			ExpectedError string         `json:"expected_error"`
		} `json:"cases"`
	} `json:"phoneme_type"`
	SpeakerEmbeddingDim struct {
		ConfigKey   string `json:"config_key"`
		ErrorPrefix string `json:"error_prefix"`
		Cases       []struct {
			Name     string          `json:"name"`
			GraphDim json.RawMessage `json:"graph_dim"`
			// ConfigDim is the raw JSON value; null means the key is absent.
			ConfigDim     json.RawMessage `json:"config_dim"`
			Expected      *int64          `json:"expected"`
			ExpectedError string          `json:"expected_error"`
		} `json:"cases"`
	} `json:"speaker_embedding_dim"`
	DefaultLanguages struct {
		Cases []struct {
			Name   string         `json:"name"`
			Config map[string]any `json:"config"`
			// Language is the code given with the text ("" = none).
			Language          string   `json:"language"`
			ExpectedLanguages []string `json:"expected_languages"`
			LatinLanguage     string   `json:"latin_language"`
		} `json:"cases"`
		SwedishText latinText            `json:"swedish_text"`
		LatinTexts  map[string]latinText `json:"latin_texts"`
	} `json:"default_languages"`
}

// latinText is a word of default_languages and its phonemes under one
// rule-based Latin G2P.
type latinText struct {
	Text     string   `json:"text"`
	Phonemes []string `json:"phonemes"`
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
	if len(cases.Scales.Cases) == 0 || len(cases.PhonemeType.Cases) == 0 || len(cases.SpeakerEmbeddingDim.Cases) == 0 ||
		len(cases.DefaultLanguages.Cases) == 0 {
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
			for k, v := range tc.Config {
				extra[k] = v
			}
			if tc.Present {
				extra["phoneme_type"] = tc.Value
			}
			cfg, err := LoadConfig(writeInterpretationConfig(t, extra))
			if tc.ExpectedError != "" {
				if err == nil {
					t.Fatalf("LoadConfig accepted phoneme_type %s (type %q)", tc.Value, cfg.PhonemeType)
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
			// Deprecated NeedsProsody: true for every config LoadConfig accepts.
			if !cfg.NeedsProsody() {
				t.Errorf("NeedsProsody() = false for phoneme_type %s", tc.Value)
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
			checkPhonemeTypeLayout(t, cfg, tc.ExpectedKind)
		})
	}
}

// checkPhonemeTypeLayout frames text and [[ phonemes ]] input through
// prepareSynthesisRequest, the path Synthesize takes, for a voice with cfg:
// "openjtalk" gets BOS, id..., EOS with no PAD whatever num_languages /
// language_id_map say; "multilingual" gets the PostProcessIDs layout. The
// G2P is a stub (the Japanese one needs the openjtalk build tag); the ID
// map gains the phonemes the stub and the [[ ]] input use.
func checkPhonemeTypeLayout(t *testing.T, cfg *VoiceConfig, kind string) {
	t.Helper()
	layoutCfg := *cfg
	layoutCfg.PhonemeIDMap = newInlineTestVoice(false).config.PhonemeIDMap
	openjtalk := kind == "openjtalk"
	v := &Voice{config: &layoutCfg, phonemizer: inlineStubPhonemizer{ja: openjtalk}}

	wantLayout := inlineLayoutPadded
	if openjtalk {
		wantLayout = inlineLayoutOpenJTalk
	}
	if got := v.inlineLayout(); got != wantLayout {
		t.Errorf("inlineLayout() = %v, want %v (num_languages %d)", got, wantLayout, cfg.NumLanguages)
	}

	cases := []struct {
		text                string
		wantOJT, wantPadded []int64
	}{
		{"[[ o i ]]", []int64{1, 11, 8, 2}, []int64{1, 0, 11, 0, 8, 0, 2}},
		{"ka", []int64{1, 12, 7, 2}, []int64{1, 0, 12, 0, 7, 0, 2}},
		{"ka?", []int64{1, 12, 7, 3}, []int64{1, 0, 12, 0, 7, 0, 3}},
	}
	for _, c := range cases {
		req, _, err := v.prepareSynthesisRequest(c.text, defaultSynthesisOptions())
		if err != nil {
			t.Errorf("prepareSynthesisRequest(%q): %v", c.text, err)
			continue
		}
		want := c.wantPadded
		if openjtalk {
			want = c.wantOJT
		}
		if !reflect.DeepEqual(req.PhonemeIDs, want) {
			t.Errorf("prepareSynthesisRequest(%q) ids = %v, want %v (num_languages %d)",
				c.text, req.PhonemeIDs, want, cfg.NumLanguages)
		}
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
			// The config key is written as the fixture gives it (an integer,
			// a fraction, a string, a boolean), and LoadConfig reads it: a
			// value that is not a JSON integer is invalid-config-dim when
			// the width is resolved, not a JSON type error at LoadConfig.
			extra := map[string]any{}
			if raw := strings.TrimSpace(string(tc.ConfigDim)); raw != "" && raw != "null" {
				extra["speaker_embedding_dim"] = tc.ConfigDim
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

// TestParseConfigSpeakerEmbeddingDim: only a positive JSON integer is a
// width; JSON null is an absent key (as Python's config.get). The values
// beyond the fixture follow Python's json.loads: 192.0 and 1e2 are floats.
func TestParseConfigSpeakerEmbeddingDim(t *testing.T) {
	for _, tc := range []struct {
		raw     string
		want    int64
		present bool
		invalid bool
	}{
		{"", 0, false, false},
		{"null", 0, false, false},
		{"192", 192, true, false},
		{"256", 256, true, false},
		{"0", 0, true, true},
		{"-0", 0, true, true},
		{"-1", 0, true, true},
		{"192.0", 0, true, true},
		{"192.5", 0, true, true},
		{"1e2", 0, true, true},
		{"0192", 0, true, true},
		{`"192"`, 0, true, true},
		{"true", 0, true, true},
		{"[192]", 0, true, true},
		{"99999999999999999999", 0, true, true},
		// Wider than int32: rejected at parse, so the width always fits an int.
		{"2147483648", 0, true, true},
		{"1099511627776", 0, true, true},
	} {
		t.Run(tc.raw, func(t *testing.T) {
			var raw json.RawMessage
			if tc.raw != "" {
				raw = json.RawMessage(tc.raw)
			}
			got, present, err := parseConfigSpeakerEmbeddingDim(raw)
			if present != tc.present {
				t.Errorf("present = %v, want %v", present, tc.present)
			}
			if tc.invalid {
				var serr *SpeakerEmbeddingError
				if !errors.As(err, &serr) || serr.Code != SpeakerEmbeddingErrInvalidConfigDim ||
					!strings.Contains(err.Error(), "piper-plus: speaker_embedding: invalid-config-dim") {
					t.Fatalf("error = %v, want invalid-config-dim", err)
				}
				return
			}
			if err != nil || got != tc.want {
				t.Fatalf("got %d, %v; want %d", got, err, tc.want)
			}
		})
	}
}

// TestLoadConfig_SpeakerEmbeddingDimNullIsAbsent: "speaker_embedding_dim":
// null loads like an absent key, so a dynamic graph is dim-unknown.
func TestLoadConfig_SpeakerEmbeddingDimNullIsAbsent(t *testing.T) {
	cfg, err := LoadConfig(writeInterpretationConfig(t, map[string]any{"speaker_embedding_dim": nil}))
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	_, err = resolveSpeakerEmbeddingDim(true, -1, cfg.SpeakerEmbeddingDim)
	var serr *SpeakerEmbeddingError
	if !errors.As(err, &serr) || serr.Code != SpeakerEmbeddingErrDimUnknown {
		t.Fatalf("error = %v, want dim-unknown", err)
	}
}

// TestDictionaryLanguages_OpenJTalkMultiLanguage: an openjtalk config reads
// all text with the Japanese G2P, so LoadVoice loads the OpenJTalk
// dictionary even when num_languages > 1 and language_id_map has no "ja".
func TestDictionaryLanguages_OpenJTalkMultiLanguage(t *testing.T) {
	cfg := &VoiceConfig{
		PhonemeType:   PhonemeTypeOpenJTalk,
		NumLanguages:  2,
		LanguageIDMap: map[string]int64{"en": 0, "zh": 1},
	}
	if _, ok := dictionaryLanguages(cfg)["ja"]; !ok {
		t.Errorf("dictionaryLanguages(%v) = %v, want one with ja", cfg.LanguageIDMap, dictionaryLanguages(cfg))
	}
}

// TestConfigInterpretation_DefaultLanguages: a config without a
// language_id_map is phonemized over the fixture's default languages
// (default_languages), the same set as Python
// PiperVoice._multilingual_languages and Rust
// VoiceConfig::phonemizer_languages, whatever its language block says. A
// code keeps the set ("sv" adds Swedish on "multilingual", "pt-PT" reads pt
// as European) and reads Latin-script text with its rules (latin_texts);
// "bilingual" reads it as English. An upstream voice's "en_GB" / "en_US"
// stopped LoadVoice with `unsupported language` from #1418 to #1442.
func TestConfigInterpretation_DefaultLanguages(t *testing.T) {
	cases := loadConfigInterpretationCases(t)
	section := cases.DefaultLanguages
	if !reflect.DeepEqual(section.LatinTexts["sv"], section.SwedishText) {
		t.Fatalf("latin_texts.sv %v differs from swedish_text %v", section.LatinTexts["sv"], section.SwedishText)
	}
	for _, tc := range section.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			cfg, err := LoadConfig(writeInterpretationConfig(t, tc.Config))
			if err != nil {
				t.Fatalf("LoadConfig: %v", err)
			}
			idMap := map[string][]int64{"_": {0}, "^": {1}, "$": {2}, " ": {3}}
			for _, lt := range section.LatinTexts {
				for _, tok := range lt.Phonemes {
					if _, ok := idMap[tok]; !ok {
						idMap[tok] = []int64{int64(len(idMap))}
					}
				}
			}
			cfg.PhonemeIDMap = idMap
			v := newCodeTestVoice(t, cfg, slog.New(slog.NewTextHandler(io.Discard, nil)))
			checkDefaultLanguagesCase(t, v, tc.Language, tc.ExpectedLanguages)
			read := func(text string) []string {
				t.Helper()
				so := defaultSynthesisOptions()
				so.Language = tc.Language
				req, _, err := v.prepareSynthesisRequest(text, so)
				if err != nil {
					t.Fatalf("%q with language %q: %v", text, tc.Language, err)
				}
				return requestTokens(t, req.PhonemeIDs, idMap)
			}
			if lt, ok := section.LatinTexts[tc.LatinLanguage]; ok {
				if got := read(lt.Text); !reflect.DeepEqual(got, lt.Phonemes) {
					t.Errorf("%q with language %q: %q, want the %s reading %q", lt.Text, tc.Language, got, tc.LatinLanguage, lt.Phonemes)
				}
			}
			if lt, ok := section.LatinTexts[tc.Language]; ok && tc.LatinLanguage != tc.Language {
				if got := read(lt.Text); reflect.DeepEqual(got, lt.Phonemes) {
					t.Errorf("%q with language %q: read with the %s rules %q; latin_language is %q", lt.Text, tc.Language, tc.Language, got, tc.LatinLanguage)
				}
			}
			if tc.LatinLanguage != "sv" {
				if got := read(section.SwedishText.Text); reflect.DeepEqual(got, section.SwedishText.Phonemes) {
					t.Errorf("%q with language %q: read as Swedish %q", section.SwedishText.Text, tc.Language, got)
				}
			}
		})
	}
}

// checkDefaultLanguagesCase compares the languages v reads text given
// language in with expected: pt read as European Portuguese (pt-PT / pt-pt)
// is "pt-PT" there, as Python lists it.
func checkDefaultLanguagesCase(t *testing.T, v *Voice, language string, expected []string) {
	t.Helper()
	ph := v.phonemizerFor(language)
	var got []string
	if lp, ok := ph.(interface{ LanguageCode() string }); ok {
		got = strings.Split(lp.LanguageCode(), "-")
	}
	if !slices.Contains(got, "ja") {
		// A Japanese phonemizer that cannot be built here (no CGo OpenJTalk
		// engine, or no dictionary under the openjtalk tag) is skipped
		// (languagePhonemizers); dictionaryLanguages below still has "ja".
		got = append(got, "ja")
	}
	if ptDialectOf(language) == ptDialectEU && v.ptDialects[ptDialectEU] == ph {
		for i, code := range got {
			if code == "pt" {
				got[i] = "pt-PT"
			}
		}
	}
	sort.Strings(got)
	if !reflect.DeepEqual(got, expected) {
		t.Errorf("languages %v, want %v", got, expected)
	}
	if language == "" {
		dict := make([]string, 0)
		for code := range dictionaryLanguages(v.config) {
			dict = append(dict, code)
		}
		sort.Strings(dict)
		if !reflect.DeepEqual(dict, expected) {
			t.Errorf("dictionary languages %v, want %v", dict, expected)
		}
	}
}
