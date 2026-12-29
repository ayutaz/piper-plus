package piperplus

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"unicode/utf8"
)

// PhonemeType represents the phonemization method.
//
// config.json's "phoneme_type" defaults to PhonemeTypeMultilingual when the
// key is absent. LoadConfig accepts only the exact lowercase values
// "openjtalk", "bilingual" and "multilingual" ("bilingual" is read like
// "multilingual"); any other value fails with [ErrUnsupportedPhonemeType]
// (#1082, docs/spec/inference-input-contract.toml).
type PhonemeType string

const (
	// PhonemeTypeEspeak names the upstream Piper "espeak" phoneme type.
	//
	// Deprecated: piper-plus does NOT depend on espeak-ng (GPL-free design — see
	// CONTRIBUTING.md "espeak-ng Policy"), and LoadConfig rejects a config
	// with phoneme_type="espeak" ([ErrUnsupportedPhonemeType]). Use
	// PhonemeTypeOpenJTalk or PhonemeTypeMultilingual.
	PhonemeTypeEspeak    PhonemeType = "espeak"
	PhonemeTypeOpenJTalk PhonemeType = "openjtalk"
	// PhonemeTypeBilingual is retained for legacy v3/v4 JA+EN datasets and is
	// read like PhonemeTypeMultilingual.
	//
	// Deprecated: bilingual mode was replaced by 6-language multilingual training
	// in v1.7 (PR #218). New models should use PhonemeTypeMultilingual.
	PhonemeTypeBilingual    PhonemeType = "bilingual"
	PhonemeTypeMultilingual PhonemeType = "multilingual"
	// PhonemeTypeText names the upstream Piper "text" phoneme type.
	//
	// Deprecated: LoadConfig rejects a config with phoneme_type="text"
	// ([ErrUnsupportedPhonemeType]); pre-computed phoneme IDs are fed with
	// Voice.SynthesizeFromIDs on a voice of a supported phoneme type.
	PhonemeTypeText PhonemeType = "text"
)

// ErrUnsupportedPhonemeType is returned (wrapped in a *ConfigError) by
// LoadConfig and LoadVoice when config.json's phoneme_type is not one of
// "openjtalk", "bilingual" or "multilingual".
var ErrUnsupportedPhonemeType = errors.New("piper-plus: config: unsupported-phoneme-type")

// VoiceConfig mirrors the piper-plus config.json structure.
type VoiceConfig struct {
	Dataset           string              `json:"dataset,omitempty"`
	Audio             AudioConfig         `json:"audio"`
	Espeak            *EspeakConfig       `json:"espeak,omitempty"`
	Language          *LanguageConfig     `json:"language,omitempty"`
	Inference         InferenceConfig     `json:"inference"`
	PhonemeType       PhonemeType         `json:"phoneme_type,omitempty"`
	PhonemeMap        map[string][]string `json:"phoneme_map,omitempty"`
	PhonemeIDMap      map[string][]int64  `json:"phoneme_id_map"`
	PhonemeIDAliases  map[string]string   `json:"phoneme_id_aliases,omitempty"` // alias key -> canonical key (docs/spec/phoneme-alias-contract.toml); nil when absent
	NumSymbols        int                 `json:"num_symbols"`
	NumSpeakers       int                 `json:"num_speakers"`
	SpeakerIDMap      map[string]int64    `json:"speaker_id_map,omitempty"` // optional display names
	PiperVersion      string              `json:"piper_version,omitempty"`
	NumLanguages      int                 `json:"num_languages"`
	LanguageIDMap     map[string]int64    `json:"language_id_map,omitempty"`
	ProsodyNumSymbols int                 `json:"prosody_num_symbols,omitempty"`
	ProsodyIDMap      map[string][]int64  `json:"prosody_id_map,omitempty"`
	// SpeakerEmbeddingDim is the raw JSON value of the optional top-level
	// "speaker_embedding_dim": the width of the model's speaker_embedding
	// input. nil (or JSON null) when the key is absent. It is kept raw so a
	// value that is not a JSON integer (192.5, "192", true) fails as
	// invalid-config-dim ([SpeakerEmbeddingError]) when the voice is loaded,
	// not as a JSON type error, and only for a model with a speaker_embedding
	// input. The width the graph declares wins and is checked against it; a
	// graph with a dynamic width needs it (#1082).
	SpeakerEmbeddingDim json.RawMessage `json:"speaker_embedding_dim,omitempty"`
}

// AudioConfig holds audio output parameters.
type AudioConfig struct {
	SampleRate int    `json:"sample_rate"`
	Quality    string `json:"quality,omitempty"`
	HopSize    int    `json:"hop_size,omitempty"`
}

// ResolvedHopSize is the hop length the trims and the timing use:
// HopSize when it is positive, else DefaultHopLength (256). A missing, zero
// or negative audio.hop_size falls back to the default in every runtime
// (docs/spec/short-text-contract.toml [trim] default_hop_size, shared cases
// trim.hop_size_cases of tests/fixtures/short_text/contract.json).
func (a AudioConfig) ResolvedHopSize() int {
	if a.HopSize > 0 {
		return a.HopSize
	}
	return defaultHopSize
}

// InferenceConfig holds noise/length scale parameters for synthesis. They
// sit between the caller's explicit values and the fallback scales; see
// [ResolveSynthesisOptions].
//
// NoiseW is read from "noise_w", the key the training side
// (piper_train.preprocess) writes and the other runtimes read. The older
// "noise_scale_w" key is still accepted for compatibility with configs written
// for earlier Go releases; when both are present, "noise_w" wins (#1072).
type InferenceConfig struct {
	NoiseScale  float32 `json:"noise_scale"`
	LengthScale float32 `json:"length_scale"`
	NoiseW      float32 `json:"noise_w"`
}

// UnmarshalJSON decodes the "inference" section. Fields that are absent keep
// their current values, so defaults set before decoding are preserved.
func (c *InferenceConfig) UnmarshalJSON(data []byte) error {
	type plain InferenceConfig
	aux := struct {
		*plain
		// These shadow plain.NoiseW so that presence can be detected.
		NoiseW       *float32 `json:"noise_w"`
		LegacyNoiseW *float32 `json:"noise_scale_w"`
	}{plain: (*plain)(c)}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	switch {
	case aux.NoiseW != nil:
		c.NoiseW = *aux.NoiseW
	case aux.LegacyNoiseW != nil:
		c.NoiseW = *aux.LegacyNoiseW
	}
	return nil
}

// EspeakConfig holds espeak-ng voice configuration.
type EspeakConfig struct {
	Voice string `json:"voice,omitempty"`
}

// LanguageConfig holds language metadata.
type LanguageConfig struct {
	Code string `json:"code,omitempty"`
}

// LoadConfig reads a config.json file from path, applies defaults, and validates it.
//
// A path with no file is a *ConfigError with code ConfigErrMissing, one that
// exists but cannot be read (a directory, no permission) ConfigErrUnreadable,
// a file that is not UTF-8 JSON with an object at the top level
// ConfigErrInvalidJSON and a config without phoneme_id_map
// ConfigErrMissingField; their message is
// "piper-plus: config: <code> (<path>: <reason>)"
// (docs/spec/inference-input-contract.toml [config_file]).
//
// A value of a checked key with the wrong JSON type is ConfigErrWrongDtype
// and an integer outside its range ConfigErrOutOfRange, with the message
// "piper-plus: config: wrong-dtype (<keypath> is <type>, expected <type>) [<path>]"
// / "piper-plus: config: out-of-range (<keypath> is <value>, expected <range>) [<path>]"
// (errors.Is matches [ErrConfigWrongDtype] / [ErrConfigOutOfRange];
// [config_file.wrong_dtype]). Keys match exactly ("Num_Speakers" is not
// num_speakers), a checked key whose value is null is the absent key, and
// the keys the contract does not check (dataset, espeak, language,
// piper_version, prosody_*, audio.quality, unknown keys) never stop the
// config, whatever their type.
//
// A "phoneme_id_aliases" value that is not an object of string -> string,
// names a key missing from phoneme_id_map or gives an alias other ids than
// its canonical key is ConfigErrPhonemeIDAliases, with the message
// "piper-plus: config: phoneme_id_aliases: <what is wrong> [<path>]"
// (docs/spec/phoneme-alias-contract.toml [config]); null is the absent key.
func LoadConfig(path string) (*VoiceConfig, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, &ConfigError{Path: path, Err: err, Code: configReadErrorCode(err)}
	}

	cfg := &VoiceConfig{
		Audio: AudioConfig{
			SampleRate: 22050,
		},
		NumSpeakers:  1,
		NumLanguages: 1,
		// Absent phoneme_type means multilingual (#1082).
		PhonemeType: PhonemeTypeMultilingual,
		// Absent inference keys take the fallback scales (#1071).
		Inference: InferenceConfig{
			NoiseScale:  DefaultNoiseScale,
			LengthScale: DefaultLengthScale,
			NoiseW:      DefaultNoiseW,
		},
	}

	if !utf8.Valid(data) {
		return nil, &ConfigError{Path: path, Err: errors.New("invalid JSON: the file is not UTF-8"), Code: ConfigErrInvalidJSON}
	}
	top, err := decodeConfigJSON(data)
	if err != nil {
		return nil, &ConfigError{Path: path, Err: fmt.Errorf("invalid JSON: %w", err), Code: ConfigErrInvalidJSON}
	}
	// The types first: before phoneme_type and before missing-field
	// (#1082 keeps phoneme_type's own code).
	if err := checkConfigDtypes(top); err != nil {
		ce := &ConfigError{Path: path, Err: err}
		var ve *configValueError
		if errors.As(err, &ve) {
			ce.Code = ve.code
		}
		return nil, ce
	}

	// phoneme_type is read raw: a value that is not a JSON string (null, a
	// number) is an unsupported phoneme type, not a JSON type error, and
	// null is not read as an absent key (#1082). The raw values are those
	// of the exact keys.
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, &ConfigError{Path: path, Err: fmt.Errorf("invalid JSON: %w", err), Code: ConfigErrInvalidJSON}
	}
	if err := checkPhonemeTypeJSON(raw["phoneme_type"]); err != nil {
		return nil, &ConfigError{Path: path, Err: err}
	}

	applyConfigJSON(cfg, top)
	cfg.SpeakerEmbeddingDim = raw["speaker_embedding_dim"]

	if err := cfg.Validate(); err != nil {
		ce := &ConfigError{Path: path, Err: err}
		if errors.Is(err, errPhonemeIDMapMissing) {
			ce.Code = ConfigErrMissingField
		}
		return nil, ce
	}

	// After phoneme_id_map is known (docs/spec/phoneme-alias-contract.toml
	// [config]).
	aliases, err := parsePhonemeIDAliases(top["phoneme_id_aliases"], cfg.PhonemeIDMap)
	if err != nil {
		return nil, &ConfigError{Path: path, Err: err, Code: ConfigErrPhonemeIDAliases}
	}
	cfg.PhonemeIDAliases = aliases

	return cfg, nil
}

// errPhonemeIDMapMissing is VoiceConfig.Validate's error for a config
// without phoneme_id_map (or with an empty one).
var errPhonemeIDMapMissing = errors.New("phoneme_id_map is empty")

// configReadErrorCode is the ConfigError code of an error opening or
// reading a config path: ConfigErrMissing when no file is there,
// ConfigErrUnreadable otherwise.
func configReadErrorCode(err error) string {
	if errors.Is(err, fs.ErrNotExist) {
		return ConfigErrMissing
	}
	return ConfigErrUnreadable
}

// checkPhonemeTypeJSON rejects a phoneme_type that is present but not a
// JSON string. raw is nil when the key is absent (then the type defaults to
// multilingual); the value of a string is checked by Validate.
func checkPhonemeTypeJSON(raw json.RawMessage) error {
	if raw == nil {
		return nil
	}
	trimmed := bytes.TrimSpace(raw)
	var s string
	if len(trimmed) > 0 && trimmed[0] == '"' && json.Unmarshal(trimmed, &s) == nil {
		return nil
	}
	return fmt.Errorf("%w (phoneme_type %s is not a string; accepted: openjtalk, bilingual, multilingual)",
		ErrUnsupportedPhonemeType, trimmed)
}

// FindConfigPath resolves the config file path using the following search order:
//  1. explicitPath (if non-empty, must exist)
//  2. PIPER_PLUS_DEFAULT_CONFIG env var (if set and file exists)
//  3. {modelPath}.json (sidecar)
//  4. {modelDir}/config.json
func FindConfigPath(explicitPath, modelPath string) (string, error) {
	// 1. Explicit path — must exist.
	if explicitPath != "" {
		if _, err := os.Stat(explicitPath); err != nil {
			return "", &ConfigError{Path: explicitPath, Err: err, Code: configReadErrorCode(err)}
		}
		return explicitPath, nil
	}

	// 2. Environment variable — if explicitly set, file must exist.
	if envPath := os.Getenv("PIPER_PLUS_DEFAULT_CONFIG"); envPath != "" {
		if _, err := os.Stat(envPath); err != nil {
			return "", &ConfigError{
				Path: envPath,
				Err:  fmt.Errorf("PIPER_PLUS_DEFAULT_CONFIG set but file not found: %w", err),
				Code: configReadErrorCode(err),
			}
		}
		return envPath, nil
	}

	if modelPath != "" {
		// 3. Sidecar: model.onnx -> model.onnx.json
		sidecar := modelPath + ".json"
		if _, err := os.Stat(sidecar); err == nil {
			return sidecar, nil
		}

		// 4. Same directory: {modelDir}/config.json
		dirConfig := filepath.Join(filepath.Dir(modelPath), "config.json")
		if _, err := os.Stat(dirConfig); err == nil {
			return dirConfig, nil
		}
	}

	return "", &ConfigError{
		Path: modelPath,
		Err:  fmt.Errorf("no config found for the model: no %s.json and no config.json beside it", filepath.Base(modelPath)),
		Code: ConfigErrMissing,
	}
}

// Validate checks that required fields are present and valid. PhonemeType
// must be "openjtalk", "bilingual" or "multilingual" ([ErrUnsupportedPhonemeType]
// otherwise, also for an empty value: LoadConfig sets "multilingual" when the
// key is absent).
func (c *VoiceConfig) Validate() error {
	if len(c.PhonemeIDMap) == 0 {
		return errPhonemeIDMapMissing
	}
	if c.Audio.SampleRate <= 0 {
		return fmt.Errorf("audio.sample_rate must be > 0, got %d", c.Audio.SampleRate)
	}
	// num_speakers and num_languages never stop a config from loading
	// (docs/spec/cli-flag-contract.toml [language_resolution] config_counts):
	// 0, an absent key or a num_languages that disagrees with the
	// language_id_map all load, as in the training-side piper_train.infer_onnx.
	// The graph says which inputs the model takes (sid / lid), and the
	// languages are the language set of VoiceConfig.CheckLanguageID (the
	// map's values, else 0 to num_languages-1 when num_languages > 1); the
	// shared cases are tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json.
	switch c.PhonemeType {
	case PhonemeTypeOpenJTalk, PhonemeTypeBilingual, PhonemeTypeMultilingual:
	default:
		return fmt.Errorf("%w (phoneme_type %q; accepted: openjtalk, bilingual, multilingual)",
			ErrUnsupportedPhonemeType, c.PhonemeType)
	}
	// Speaker names are optional metadata. Numeric-ID models can omit them,
	// and zero-shot models can retain the training speaker count without a sid
	// input. newOnnxEngine detects sid/speaker_embedding from the ONNX graph.
	return nil
}

// IsMultiSpeaker reports whether the model supports multiple speakers.
func (c *VoiceConfig) IsMultiSpeaker() bool {
	return c.NumSpeakers > 1
}

// IsMultilingual reports whether the model supports multiple languages: a
// language_id_map that names two or more languages, or, without a map (an
// empty one included), num_languages > 1. With a map, num_languages is not
// read: the producer writes max(id) + 1, and a config may carry a stale
// count (docs/spec/cli-flag-contract.toml [language_resolution]
// language_set).
func (c *VoiceConfig) IsMultilingual() bool {
	if len(c.LanguageIDMap) > 0 {
		return c.hasLanguageIDMap()
	}
	return c.NumLanguages > 1
}

// hasLanguageIDMap reports whether a multilingual model names its languages
// in a language_id_map (two or more entries, whatever num_languages says).
// A multilingual model without one (num_languages > 1 only) phonemizes like
// a single-language model.
func (c *VoiceConfig) hasLanguageIDMap() bool {
	return len(c.LanguageIDMap) >= 2
}

// NeedsSID reports whether speaker ID input is required for inference.
func (c *VoiceConfig) NeedsSID() bool {
	return c.IsMultiSpeaker() || c.IsMultilingual()
}

// NeedsLID reports whether language ID input is required for inference.
func (c *VoiceConfig) NeedsLID() bool {
	return c.IsMultilingual()
}

// NeedsProsody reports whether the config's phoneme type carries prosody
// features (A1/A2/A3): true for "openjtalk", "bilingual" and
// "multilingual", false for any other value.
//
// Deprecated: since #1082 LoadConfig accepts only those three phoneme types
// and reads an absent phoneme_type as "multilingual", so NeedsProsody is
// true for every config LoadConfig returns. Whether prosody features are
// fed to the model is decided by the model graph's prosody_features input
// ([ModelCapabilities].HasProsody), not by the config.
func (c *VoiceConfig) NeedsProsody() bool {
	switch c.PhonemeType {
	case PhonemeTypeOpenJTalk, PhonemeTypeBilingual, PhonemeTypeMultilingual:
		return true
	default:
		return false
	}
}
