package piperplus

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// ---------------------------------------------------------------------------
// LoadConfig tests
// ---------------------------------------------------------------------------

func TestLoadConfig_ValidMultilingual(t *testing.T) {
	cfg, err := LoadConfig(filepath.Join("testdata", "valid_multilingual_config.json"))
	if err != nil {
		t.Fatalf("LoadConfig returned unexpected error: %v", err)
	}

	if cfg.NumLanguages != 6 {
		t.Errorf("NumLanguages = %d, want 6", cfg.NumLanguages)
	}
	if cfg.NumSpeakers != 1 {
		t.Errorf("NumSpeakers = %d, want 1", cfg.NumSpeakers)
	}
	if cfg.NumSymbols != 173 {
		t.Errorf("NumSymbols = %d, want 173", cfg.NumSymbols)
	}
	if cfg.Audio.SampleRate != 22050 {
		t.Errorf("Audio.SampleRate = %d, want 22050", cfg.Audio.SampleRate)
	}
	if cfg.PhonemeType != PhonemeTypeMultilingual {
		t.Errorf("PhonemeType = %q, want %q", cfg.PhonemeType, PhonemeTypeMultilingual)
	}

	// Float comparison with epsilon.
	const eps = 0.001
	if math.Abs(float64(cfg.Inference.NoiseScale)-0.4) > eps {
		t.Errorf("Inference.NoiseScale = %f, want ~0.4", cfg.Inference.NoiseScale)
	}

	// PhonemeIDMap spot checks.
	if ids, ok := cfg.PhonemeIDMap["_"]; !ok || len(ids) != 1 || ids[0] != 0 {
		t.Errorf("PhonemeIDMap[\"_\"] = %v, want [0]", ids)
	}
	if ids, ok := cfg.PhonemeIDMap["^"]; !ok || len(ids) != 1 || ids[0] != 1 {
		t.Errorf("PhonemeIDMap[\"^\"] = %v, want [1]", ids)
	}

	// LanguageIDMap spot checks.
	if id, ok := cfg.LanguageIDMap["ja"]; !ok || id != 0 {
		t.Errorf("LanguageIDMap[\"ja\"] = %d, want 0", id)
	}
	if id, ok := cfg.LanguageIDMap["en"]; !ok || id != 1 {
		t.Errorf("LanguageIDMap[\"en\"] = %d, want 1", id)
	}
}

func TestLoadConfig_MinimalConfig(t *testing.T) {
	cfg, err := LoadConfig(filepath.Join("testdata", "minimal_config.json"))
	if err != nil {
		t.Fatalf("LoadConfig returned unexpected error: %v", err)
	}

	// Defaults should be applied for fields not present in JSON.
	if cfg.NumSpeakers != 1 {
		t.Errorf("NumSpeakers = %d, want 1 (default)", cfg.NumSpeakers)
	}
	if cfg.NumLanguages != 1 {
		t.Errorf("NumLanguages = %d, want 1 (default)", cfg.NumLanguages)
	}
	// An absent phoneme_type means multilingual (#1082).
	if cfg.PhonemeType != PhonemeTypeMultilingual {
		t.Errorf("PhonemeType = %q, want %q (default)", cfg.PhonemeType, PhonemeTypeMultilingual)
	}
}

func TestLoadConfig_InvalidEmptyPhonemeMap(t *testing.T) {
	_, err := LoadConfig(filepath.Join("testdata", "invalid_empty_phoneme_map.json"))
	if err == nil {
		t.Fatal("LoadConfig should return an error for empty phoneme_id_map")
	}

	var cfgErr *ConfigError
	if !errors.As(err, &cfgErr) {
		t.Errorf("error type = %T, want *ConfigError", err)
	}
}

func TestLoadConfig_InvalidJSON(t *testing.T) {
	_, err := LoadConfig(filepath.Join("testdata", "invalid_json.json"))
	if err == nil {
		t.Fatal("LoadConfig should return an error for malformed JSON")
	}

	var cfgErr *ConfigError
	if !errors.As(err, &cfgErr) {
		t.Errorf("error type = %T, want *ConfigError", err)
	}
}

func TestLoadConfig_NonExistentFile(t *testing.T) {
	_, err := LoadConfig(filepath.Join("testdata", "does_not_exist.json"))
	if err == nil {
		t.Fatal("LoadConfig should return an error for non-existent file")
	}

	var cfgErr *ConfigError
	if !errors.As(err, &cfgErr) {
		t.Errorf("error type = %T, want *ConfigError", err)
	}
}

func TestLoadConfig_InvalidMissingAudio(t *testing.T) {
	_, err := LoadConfig(filepath.Join("testdata", "invalid_missing_audio.json"))
	if err == nil {
		t.Fatal("LoadConfig should return an error when audio.sample_rate == 0")
	}

	var cfgErr *ConfigError
	if !errors.As(err, &cfgErr) {
		t.Errorf("error type = %T, want *ConfigError", err)
	}
}

// num_speakers 0 and num_languages 0 load (docs/spec/cli-flag-contract.toml
// [language_resolution] config_counts = "never-reject"; cases
// num-speakers-zero-id-1 / no-map-num-languages-zero-id-0 of
// tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json): the graph says
// which inputs the model takes. The testdata files keep their old names.
func TestLoadConfig_ZeroSpeakersLoads(t *testing.T) {
	cfg, err := LoadConfig(filepath.Join("testdata", "invalid_zero_speakers.json"))
	if err != nil {
		t.Fatalf("LoadConfig with num_speakers 0: %v", err)
	}
	if cfg.NumSpeakers != 0 || cfg.IsMultiSpeaker() {
		t.Errorf("num_speakers = %d, multi-speaker %v; want 0, false", cfg.NumSpeakers, cfg.IsMultiSpeaker())
	}
}

func TestLoadConfig_ZeroLanguagesLoads(t *testing.T) {
	cfg, err := LoadConfig(filepath.Join("testdata", "invalid_zero_languages.json"))
	if err != nil {
		t.Fatalf("LoadConfig with num_languages 0: %v", err)
	}
	if cfg.NumLanguages != 0 || cfg.IsMultilingual() {
		t.Errorf("num_languages = %d, multilingual %v; want 0, false", cfg.NumLanguages, cfg.IsMultilingual())
	}
	// No map and num_languages 0: no language set, a language_id is dropped.
	if send, err := cfg.CheckLanguageID(1); send || err != nil {
		t.Errorf("CheckLanguageID(1) = %v, %v; want false, nil", send, err)
	}
}

// A count that disagrees with the map loads too: nothing reads num_speakers
// / num_languages as a size to allocate, and the graph decides the inputs.
// A negative count is not a count: it is out-of-range (B-7,
// inference-input-contract.toml [config_file.wrong_dtype] min = 0; case
// config-num-speakers-negative of invalid_input_cases.json).
func TestLoadConfig_CountsNeverReject(t *testing.T) {
	dir := t.TempDir()
	for name, body := range map[string]string{
		"map-two-nl-one":    `"num_languages": 1, "language_id_map": {"ja": 0, "en": 1}`,
		"map-two-nl-absent": `"language_id_map": {"ja": 0, "en": 1}`,
		"map-two-nl-three":  `"num_languages": 3, "language_id_map": {"ja": 0, "en": 1}`,
		"empty-map":         `"num_languages": 1, "language_id_map": {}`,
	} {
		path := filepath.Join(dir, name+".json")
		data := `{"audio": {"sample_rate": 22050}, "phoneme_id_map": {"_": [0], "^": [1], "$": [2]}, ` + body + `}`
		if err := os.WriteFile(path, []byte(data), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := LoadConfig(path); err != nil {
			t.Errorf("%s: LoadConfig: %v", name, err)
		}
	}
	for key, body := range map[string]string{
		"num_speakers":  `"num_speakers": -1`,
		"num_languages": `"num_languages": -1`,
	} {
		path := filepath.Join(dir, key+"-minus-one.json")
		data := `{"audio": {"sample_rate": 22050}, "phoneme_id_map": {"_": [0], "^": [1], "$": [2]}, ` + body + `}`
		if err := os.WriteFile(path, []byte(data), 0o600); err != nil {
			t.Fatal(err)
		}
		_, err := LoadConfig(path)
		want := "piper-plus: config: out-of-range (" + key + " is -1, expected 0 to 2147483647) [" + path + "]"
		if err == nil || err.Error() != want {
			t.Errorf("%s -1: LoadConfig error %v, want %q", key, err, want)
		}
	}
}

// A language_id_map with two or more languages makes the model multilingual
// whatever num_languages says (absent is read as 1); without a map (an
// empty one included) num_languages > 1 does.
func TestIsMultilingual_LanguageSet(t *testing.T) {
	two := map[string]int64{"ja": 0, "en": 1}
	for _, tc := range []struct {
		name string
		cfg  VoiceConfig
		want bool
	}{
		{"map-two-nl-one", VoiceConfig{NumLanguages: 1, LanguageIDMap: two}, true},
		{"map-two-nl-zero", VoiceConfig{NumLanguages: 0, LanguageIDMap: two}, true},
		{"map-one-nl-three", VoiceConfig{NumLanguages: 3, LanguageIDMap: map[string]int64{"ja": 0}}, false},
		{"empty-map-nl-two", VoiceConfig{NumLanguages: 2, LanguageIDMap: map[string]int64{}}, true},
		{"empty-map-nl-one", VoiceConfig{NumLanguages: 1, LanguageIDMap: map[string]int64{}}, false},
		{"no-map-nl-two", VoiceConfig{NumLanguages: 2}, true},
		{"no-map-nl-one", VoiceConfig{NumLanguages: 1}, false},
	} {
		if got := tc.cfg.IsMultilingual(); got != tc.want {
			t.Errorf("%s: IsMultilingual = %v, want %v", tc.name, got, tc.want)
		}
	}
}

// num_languages > 1 without a language_id_map loads: the model takes the
// numeric language IDs 0..num_languages-1 (CheckLanguageID,
// tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json). The testdata
// file keeps its old name.
func TestLoadConfig_MultilingualNoLangMapLoads(t *testing.T) {
	cfg, err := LoadConfig(filepath.Join("testdata", "invalid_multilingual_no_lang_map.json"))
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if cfg.NumLanguages != 6 || len(cfg.LanguageIDMap) != 0 {
		t.Errorf("num_languages %d, language_id_map %v; want 6 and none", cfg.NumLanguages, cfg.LanguageIDMap)
	}
	if send, err := cfg.CheckLanguageID(5); !send || err != nil {
		t.Errorf("CheckLanguageID(5) = %v, %v; want sent", send, err)
	}
	if _, err := cfg.CheckLanguageID(6); err == nil {
		t.Error("CheckLanguageID(6) did not fail")
	}
}

func TestLoadConfig_MultiSpeakerNamesAreOptional(t *testing.T) {
	cfg, err := LoadConfig(filepath.Join("testdata", "valid_multispeaker_no_speaker_map.json"))
	if err != nil {
		t.Fatalf("numeric speaker IDs do not require names: %v", err)
	}
	if cfg.NumSpeakers != 10 || len(cfg.SpeakerIDMap) != 0 {
		t.Fatalf("speaker metadata changed: count=%d names=%v", cfg.NumSpeakers, cfg.SpeakerIDMap)
	}
}

func TestLoadConfig_ZeroShotTrainingSpeakersWithoutNames(t *testing.T) {
	// zs-v1 keeps the 571 training speakers in metadata, but the ONNX graph
	// takes speaker_embedding rather than sid. Names are not inference inputs.
	path := filepath.Join(t.TempDir(), "base.onnx.json")
	data := []byte(`{
		"audio": {"sample_rate": 22050},
		"phoneme_type": "multilingual",
		"phoneme_id_map": {"_": [0], "^": [1], "$": [2]},
		"num_speakers": 571,
		"num_languages": 6,
		"language_id_map": {"ja": 0, "en": 1, "zh": 2, "es": 3, "fr": 4, "pt": 5}
	}`)
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	cfg, err := LoadConfig(path)
	if err != nil {
		t.Fatalf("zero-shot base config must load without speaker names: %v", err)
	}
	if cfg.NumSpeakers != 571 || cfg.NumLanguages != 6 || len(cfg.SpeakerIDMap) != 0 {
		t.Fatalf("training metadata changed: %+v", cfg)
	}
}

// writeInferenceConfig writes a minimal valid config whose "inference" section
// is the given JSON object and returns its path.
func writeInferenceConfig(t *testing.T, inference string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "model.onnx.json")
	data := []byte(`{
		"audio": {"sample_rate": 22050},
		"inference": ` + inference + `,
		"phoneme_id_map": {"_": [0], "^": [1], "$": [2]}
	}`)
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

// The training side (piper_train.preprocess) and the other runtimes use the
// key "noise_w" (#1072). Go read "noise_scale_w" instead, so the config value
// was ignored and the 0.5 default was used.
func TestLoadConfig_InferenceNoiseWKey(t *testing.T) {
	cfg, err := LoadConfig(writeInferenceConfig(t, `{"noise_scale": 0.4, "length_scale": 1.0, "noise_w": 0.8}`))
	if err != nil {
		t.Fatalf("LoadConfig returned unexpected error: %v", err)
	}
	if math.Abs(float64(cfg.Inference.NoiseW)-0.8) > 1e-6 {
		t.Errorf("Inference.NoiseW = %f, want 0.8 (from \"noise_w\")", cfg.Inference.NoiseW)
	}
}

func TestLoadConfig_InferenceNoiseWExplicitZero(t *testing.T) {
	cfg, err := LoadConfig(writeInferenceConfig(t, `{"noise_w": 0}`))
	if err != nil {
		t.Fatalf("LoadConfig returned unexpected error: %v", err)
	}
	if cfg.Inference.NoiseW != 0 {
		t.Errorf("Inference.NoiseW = %f, want 0 (explicit \"noise_w\": 0)", cfg.Inference.NoiseW)
	}
}

// Configs written by earlier Go testdata / scripts use "noise_scale_w". It is
// still read for compatibility, as the Python runtime does.
func TestLoadConfig_InferenceLegacyNoiseScaleWKey(t *testing.T) {
	cfg, err := LoadConfig(filepath.Join("testdata", "legacy_noise_scale_w_config.json"))
	if err != nil {
		t.Fatalf("LoadConfig returned unexpected error: %v", err)
	}
	if math.Abs(float64(cfg.Inference.NoiseW)-0.7) > 1e-6 {
		t.Errorf("Inference.NoiseW = %f, want 0.7 (from legacy \"noise_scale_w\")", cfg.Inference.NoiseW)
	}
}

func TestLoadConfig_InferenceNoiseWWinsOverLegacyKey(t *testing.T) {
	cfg, err := LoadConfig(writeInferenceConfig(t, `{"noise_scale_w": 0.3, "noise_w": 0.8}`))
	if err != nil {
		t.Fatalf("LoadConfig returned unexpected error: %v", err)
	}
	if math.Abs(float64(cfg.Inference.NoiseW)-0.8) > 1e-6 {
		t.Errorf("Inference.NoiseW = %f, want 0.8 (\"noise_w\" wins over \"noise_scale_w\")", cfg.Inference.NoiseW)
	}
}

func TestLoadConfig_InferenceNoiseWDefault(t *testing.T) {
	cfg, err := LoadConfig(writeInferenceConfig(t, `{"noise_scale": 0.6}`))
	if err != nil {
		t.Fatalf("LoadConfig returned unexpected error: %v", err)
	}
	if math.Abs(float64(cfg.Inference.NoiseW)-0.5) > 1e-6 {
		t.Errorf("Inference.NoiseW = %f, want 0.5 (default)", cfg.Inference.NoiseW)
	}
	if math.Abs(float64(cfg.Inference.NoiseScale)-0.6) > 1e-6 {
		t.Errorf("Inference.NoiseScale = %f, want 0.6", cfg.Inference.NoiseScale)
	}
	if cfg.Inference.LengthScale != 1.0 {
		t.Errorf("Inference.LengthScale = %f, want 1.0 (default)", cfg.Inference.LengthScale)
	}
}

// ---------------------------------------------------------------------------
// FindConfigPath tests
// ---------------------------------------------------------------------------

func TestFindConfigPath_ExplicitPath(t *testing.T) {
	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "my_config.json")
	if err := os.WriteFile(cfgPath, []byte(`{}`), 0o644); err != nil {
		t.Fatalf("failed to create temp config: %v", err)
	}

	got, err := FindConfigPath(cfgPath, "")
	if err != nil {
		t.Fatalf("FindConfigPath returned unexpected error: %v", err)
	}
	if got != cfgPath {
		t.Errorf("FindConfigPath = %q, want %q", got, cfgPath)
	}
}

func TestFindConfigPath_Sidecar(t *testing.T) {
	dir := t.TempDir()
	modelPath := filepath.Join(dir, "model.onnx")
	sidecar := modelPath + ".json"

	// Create the sidecar file.
	if err := os.WriteFile(sidecar, []byte(`{}`), 0o644); err != nil {
		t.Fatalf("failed to create sidecar: %v", err)
	}

	got, err := FindConfigPath("", modelPath)
	if err != nil {
		t.Fatalf("FindConfigPath returned unexpected error: %v", err)
	}
	if got != sidecar {
		t.Errorf("FindConfigPath = %q, want %q", got, sidecar)
	}
}

func TestFindConfigPath_DirConfig(t *testing.T) {
	dir := t.TempDir()
	modelPath := filepath.Join(dir, "model.onnx")
	dirConfig := filepath.Join(dir, "config.json")

	// Create config.json in the model directory (no sidecar).
	if err := os.WriteFile(dirConfig, []byte(`{}`), 0o644); err != nil {
		t.Fatalf("failed to create dir config: %v", err)
	}

	got, err := FindConfigPath("", modelPath)
	if err != nil {
		t.Fatalf("FindConfigPath returned unexpected error: %v", err)
	}
	if got != dirConfig {
		t.Errorf("FindConfigPath = %q, want %q", got, dirConfig)
	}
}

func TestFindConfigPath_NotFound(t *testing.T) {
	dir := t.TempDir()
	modelPath := filepath.Join(dir, "model.onnx")

	_, err := FindConfigPath("", modelPath)
	if err == nil {
		t.Fatal("FindConfigPath should return an error when no config is found")
	}

	var cfgErr *ConfigError
	if !errors.As(err, &cfgErr) {
		t.Errorf("error type = %T, want *ConfigError", err)
	}
}

func TestFindConfigPath_EnvVarFileNotFound(t *testing.T) {
	// When PIPER_PLUS_DEFAULT_CONFIG is explicitly set but the file doesn't exist,
	// FindConfigPath should return an error instead of silently falling through.
	t.Setenv("PIPER_PLUS_DEFAULT_CONFIG", "/nonexistent/path/config.json")

	dir := t.TempDir()
	modelPath := filepath.Join(dir, "model.onnx")
	_, err := FindConfigPath("", modelPath)
	if err == nil {
		t.Fatal("FindConfigPath should return an error when PIPER_PLUS_DEFAULT_CONFIG points to a non-existent file")
	}

	var cfgErr *ConfigError
	if !errors.As(err, &cfgErr) {
		t.Errorf("error type = %T, want *ConfigError", err)
	}
}

func TestFindConfigPath_EnvVar(t *testing.T) {
	dir := t.TempDir()
	envConfig := filepath.Join(dir, "env_config.json")
	if err := os.WriteFile(envConfig, []byte(`{}`), 0o644); err != nil {
		t.Fatalf("failed to create env config: %v", err)
	}

	// t.Setenv automatically restores the original value after the test.
	t.Setenv("PIPER_PLUS_DEFAULT_CONFIG", envConfig)

	modelPath := filepath.Join(dir, "model.onnx")
	got, err := FindConfigPath("", modelPath)
	if err != nil {
		t.Fatalf("FindConfigPath returned unexpected error: %v", err)
	}
	if got != envConfig {
		t.Errorf("FindConfigPath = %q, want %q", got, envConfig)
	}
}

// ---------------------------------------------------------------------------
// VoiceConfig helper method tests
// ---------------------------------------------------------------------------

func TestVoiceConfig_HelperMethods(t *testing.T) {
	tests := []struct {
		name         string
		cfg          VoiceConfig
		multiSpeaker bool
		multilingual bool
		needsSID     bool
		needsLID     bool
		needsProsody bool
	}{
		{
			name:         "single speaker, single language, multilingual type",
			cfg:          VoiceConfig{NumSpeakers: 1, NumLanguages: 1, PhonemeType: PhonemeTypeMultilingual},
			multiSpeaker: false, multilingual: false,
			needsSID: false, needsLID: false, needsProsody: true,
		},
		{
			name:         "multi speaker, single language, multilingual type",
			cfg:          VoiceConfig{NumSpeakers: 10, NumLanguages: 1, PhonemeType: PhonemeTypeMultilingual},
			multiSpeaker: true, multilingual: false,
			needsSID: true, needsLID: false, needsProsody: true,
		},
		{
			name:         "single speaker, multilingual, multilingual type",
			cfg:          VoiceConfig{NumSpeakers: 1, NumLanguages: 6, PhonemeType: PhonemeTypeMultilingual},
			multiSpeaker: false, multilingual: true,
			needsSID: true, needsLID: true, needsProsody: true,
		},
		{
			name:         "multi speaker, multilingual, bilingual type",
			cfg:          VoiceConfig{NumSpeakers: 330, NumLanguages: 2, PhonemeType: PhonemeTypeBilingual},
			multiSpeaker: true, multilingual: true,
			needsSID: true, needsLID: true, needsProsody: true,
		},
		{
			name:         "single speaker, single language, openjtalk type",
			cfg:          VoiceConfig{NumSpeakers: 1, NumLanguages: 1, PhonemeType: PhonemeTypeOpenJTalk},
			multiSpeaker: false, multilingual: false,
			needsSID: false, needsLID: false, needsProsody: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.cfg.IsMultiSpeaker(); got != tt.multiSpeaker {
				t.Errorf("IsMultiSpeaker() = %v, want %v", got, tt.multiSpeaker)
			}
			if got := tt.cfg.IsMultilingual(); got != tt.multilingual {
				t.Errorf("IsMultilingual() = %v, want %v", got, tt.multilingual)
			}
			if got := tt.cfg.NeedsSID(); got != tt.needsSID {
				t.Errorf("NeedsSID() = %v, want %v", got, tt.needsSID)
			}
			if got := tt.cfg.NeedsLID(); got != tt.needsLID {
				t.Errorf("NeedsLID() = %v, want %v", got, tt.needsLID)
			}
			if got := tt.cfg.NeedsProsody(); got != tt.needsProsody {
				t.Errorf("NeedsProsody() = %v, want %v", got, tt.needsProsody)
			}
		})
	}
}
