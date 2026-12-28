package piperplus

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// The config.json side of B-7 without ONNX Runtime: every case of
// tests/fixtures/onnx_io_kinds/invalid_input_cases.json that applies to go
// and has a config_text goes through LoadConfig (the reader LoadVoice, the
// CLI and serve use). The CLI and API runs are in the integration tests
// (invalid_input_cases_integration_test.go). The expected lines come from
// the fixture, which the training-side infer_onnx generates.

type configTextCase struct {
	ID         string   `json:"id"`
	ConfigText *string  `json:"config_text"`
	AppliesTo  []string `json:"applies_to"`
	Expect     struct {
		Exit       *int    `json:"exit"`
		Field      string  `json:"field"`
		Code       string  `json:"code"`
		LinePrefix string  `json:"line_prefix"`
		KeyPath    *string `json:"keypath"`
	} `json:"expect"`
}

func loadConfigTextCases(t *testing.T) []configTextCase {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(e2eRepoRoot(t), "tests", "fixtures", "onnx_io_kinds", "invalid_input_cases.json"))
	if err != nil {
		t.Fatal(err)
	}
	var fx struct {
		Cases    []configTextCase `json:"cases"`
		APICases []configTextCase `json:"api_cases"`
	}
	if err := json.Unmarshal(raw, &fx); err != nil {
		t.Fatal(err)
	}
	var out []configTextCase
	for _, c := range append(fx.Cases, fx.APICases...) {
		if c.ConfigText != nil && slices.Contains(c.AppliesTo, "go") {
			out = append(out, c)
		}
	}
	if len(out) == 0 {
		t.Fatal("no go case with config_text")
	}
	return out
}

func writeConfigText(t *testing.T, text string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "config.json")
	if err := os.WriteFile(path, []byte(text), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

// TestLoadConfig_ConfigTextCases: an error case of field "config" fails
// LoadConfig with a *ConfigError of the case's code whose message starts
// with line_prefix (a wrong-dtype / out-of-range case: is exactly
// line_prefix, a space and "[<path>]"); a success case loads.
func TestLoadConfig_ConfigTextCases(t *testing.T) {
	n := 0
	for _, c := range loadConfigTextCases(t) {
		if c.Expect.Field != "config" && (c.Expect.Exit == nil || *c.Expect.Exit != 0) {
			continue
		}
		n++
		t.Run(c.ID, func(t *testing.T) {
			path := writeConfigText(t, *c.ConfigText)
			cfg, err := LoadConfig(path)
			if c.Expect.LinePrefix == "" {
				if err != nil {
					t.Fatalf("LoadConfig: %v", err)
				}
				if cfg.Audio.SampleRate <= 0 || len(cfg.PhonemeIDMap) == 0 {
					t.Errorf("loaded config has sample rate %d and %d phonemes", cfg.Audio.SampleRate, len(cfg.PhonemeIDMap))
				}
				return
			}
			if err == nil {
				t.Fatalf("LoadConfig accepted the config, want an error starting with %q", c.Expect.LinePrefix)
			}
			if c.Expect.KeyPath != nil {
				if want := c.Expect.LinePrefix + " [" + path + "]"; err.Error() != want {
					t.Errorf("error %q, want %q", err, want)
				}
			} else if !strings.HasPrefix(err.Error(), c.Expect.LinePrefix) {
				t.Errorf("error %q, want one starting with %q", err, c.Expect.LinePrefix)
			}
			var ce *ConfigError
			if !errors.As(err, &ce) || ce.Code != c.Expect.Code || ce.Path != path {
				t.Errorf("error %#v, want a *ConfigError of code %q and path %q", err, c.Expect.Code, path)
			}
			if strings.Contains(err.Error(), "\n") {
				t.Errorf("error has more than one line: %q", err)
			}
		})
	}
	if n < 50 {
		t.Fatalf("%d config cases ran, want the B-7 cases (at least 50)", n)
	}
}

// baseConfigJSON is a config that loads; tests splice keys into it.
const baseConfigJSON = `"audio":{"sample_rate":22050},"phoneme_id_map":{"_":[0],"^":[1],"$":[2],"a":[3]}`

func loadConfigText(t *testing.T, text string) (*VoiceConfig, string, error) {
	t.Helper()
	path := writeConfigText(t, text)
	cfg, err := LoadConfig(path)
	return cfg, path, err
}

// TestLoadConfig_WrongDtypeLines covers what the fixture leaves out: the
// escaping of a map key in the keypath, integers beyond int64, an exponent,
// nested keys, and the errors.Is sentinels.
func TestLoadConfig_WrongDtypeLines(t *testing.T) {
	cases := []struct {
		name, extra, want string
		sentinel          error
	}{
		{
			"key with quote and backslash", `"language_id_map":{"a\"b\\c":"0"}`,
			`piper-plus: config: wrong-dtype (language_id_map["a\"b\\c"] is string, expected integer)`, ErrConfigWrongDtype,
		},
		{
			"key with control characters", `"language_id_map":{"\n\t\u0001\u001f":true}`,
			`piper-plus: config: wrong-dtype (language_id_map["\n\t\u0001\u001f"] is boolean, expected integer)`, ErrConfigWrongDtype,
		},
		{
			"non-ASCII key as it is", `"speaker_id_map":{"話者\u2028":1.5}`,
			"piper-plus: config: wrong-dtype (speaker_id_map[\"話者\u2028\"] is number, expected integer)", ErrConfigWrongDtype,
		},
		{
			"exponent is a number", `"num_speakers":1e2`,
			`piper-plus: config: wrong-dtype (num_speakers is number, expected integer)`, ErrConfigWrongDtype,
		},
		{
			"integer beyond int64", `"num_symbols":100000000000000000000000000000`,
			`piper-plus: config: out-of-range (num_symbols is 100000000000000000000000000000, expected 0 to 2147483647)`, ErrConfigOutOfRange,
		},
		{
			"negative beyond int64", `"num_languages":-100000000000000000000000000000`,
			`piper-plus: config: out-of-range (num_languages is -100000000000000000000000000000, expected 0 to 2147483647)`, ErrConfigOutOfRange,
		},
		{
			"hop size above int32", `"audio":{"sample_rate":22050,"hop_size":2147483648}`,
			`piper-plus: config: out-of-range (audio.hop_size is 2147483648, expected at most 2147483647)`, ErrConfigOutOfRange,
		},
		{
			"null map value", `"speaker_id_map":{"a":null}`,
			`piper-plus: config: wrong-dtype (speaker_id_map["a"] is null, expected integer)`, ErrConfigWrongDtype,
		},
		{
			"phoneme_map element", `"phoneme_map":{"a":["b",1]}`,
			`piper-plus: config: wrong-dtype (phoneme_map["a"][1] is integer, expected string)`, ErrConfigWrongDtype,
		},
		{
			"phoneme_id_map negative element", `"phoneme_id_map":{"a":[-1]}`,
			`piper-plus: config: out-of-range (phoneme_id_map["a"][0] is -1, expected 0 to 2147483647)`, ErrConfigOutOfRange,
		},
		{
			"type before missing-field", `"phoneme_id_map":null,"num_speakers":"1"`,
			`piper-plus: config: wrong-dtype (num_speakers is string, expected integer)`, ErrConfigWrongDtype,
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			// The extra key comes after the base keys, so it wins over a
			// base key of the same name.
			_, path, err := loadConfigText(t, "{"+baseConfigJSON+","+c.extra+"}")
			if err == nil {
				t.Fatal("LoadConfig accepted the config")
			}
			if want := c.want + " [" + path + "]"; err.Error() != want {
				t.Errorf("error %q\n want %q", err, want)
			}
			if !errors.Is(err, c.sentinel) {
				t.Errorf("error %v is not %v", err, c.sentinel)
			}
			for _, other := range []error{ErrConfigWrongDtype, ErrConfigOutOfRange, ErrUnsupportedPhonemeType} {
				if other != c.sentinel && errors.Is(err, other) {
					t.Errorf("error %v is also %v", err, other)
				}
			}
		})
	}
}

// TestLoadConfig_InvalidJSONTopLevel: a top level that is not an object, a
// file that is not UTF-8 and data after the value are invalid-json.
func TestLoadConfig_InvalidJSONTopLevel(t *testing.T) {
	for _, text := range []string{"null", "[]", "1", `"x"`, "true", "{} {}", "{\"audio\":{\"sample_rate\":22050},\"x\":\"\xff\"}"} {
		_, path, err := loadConfigText(t, text)
		var ce *ConfigError
		if !errors.As(err, &ce) || ce.Code != ConfigErrInvalidJSON {
			t.Errorf("%q: error %v, want invalid-json", text, err)
			continue
		}
		if want := "piper-plus: config: invalid-json (" + path + ": "; !strings.HasPrefix(err.Error(), want) {
			t.Errorf("%q: error %q, want one starting with %q", text, err, want)
		}
	}
}

// TestLoadConfig_ExactKeysAndIgnoredKeys: keys match exactly (encoding/json
// would read "Num_Speakers" into num_speakers), the keys the contract does
// not check load whatever their type, and null is the absent key.
func TestLoadConfig_ExactKeysAndIgnoredKeys(t *testing.T) {
	cfg, _, err := loadConfigText(t, `{`+baseConfigJSON+`,"num_speakers":2,"Num_Speakers":5,"NUM_LANGUAGES":"x",`+
		`"Audio":{"sample_rate":"x"},"inference":{"noise_scale":0.5,"Noise_Scale":"x","NOISE_W":true},`+
		`"dataset":1,"espeak":"x","language":{"code":1},"piper_version":2,"prosody_num_symbols":"x",`+
		`"prosody_id_map":{"0":"0"},"unknown":{"a":[null]}}`)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if cfg.NumSpeakers != 2 || cfg.NumLanguages != 1 || cfg.Audio.SampleRate != 22050 {
		t.Errorf("num_speakers %d, num_languages %d, sample_rate %d; want 2, 1 (default), 22050",
			cfg.NumSpeakers, cfg.NumLanguages, cfg.Audio.SampleRate)
	}
	if cfg.Inference.NoiseScale != 0.5 || cfg.Inference.NoiseW != DefaultNoiseW {
		t.Errorf("inference %+v, want noise_scale 0.5 and the default noise_w", cfg.Inference)
	}
	if cfg.Dataset != "" || cfg.Espeak != nil || cfg.Language == nil || cfg.Language.Code != "" ||
		cfg.PiperVersion != "" || cfg.ProsodyNumSymbols != 0 || cfg.ProsodyIDMap != nil {
		t.Errorf("ignored keys of another type were read: %+v", cfg)
	}

	cfg, _, err = loadConfigText(t, `{`+baseConfigJSON+`,"dataset":"d","espeak":{"voice":"en-us"},"language":{"code":"ja-en"},`+
		`"piper_version":"1.2","prosody_num_symbols":3,"prosody_id_map":{"0":[1]},"audio":{"sample_rate":16000,"quality":"low","hop_size":-5},`+
		`"num_speakers":null,"num_languages":null,"speaker_id_map":null,"inference":{"noise_w":null,"noise_scale_w":0.9,"length_scale":2}}`)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if cfg.Dataset != "d" || cfg.Espeak == nil || cfg.Espeak.Voice != "en-us" || cfg.Language.Code != "ja-en" ||
		cfg.PiperVersion != "1.2" || cfg.ProsodyNumSymbols != 3 || len(cfg.ProsodyIDMap["0"]) != 1 {
		t.Errorf("ignored keys of their field's type were not read: %+v", cfg)
	}
	if cfg.Audio.SampleRate != 16000 || cfg.Audio.Quality != "low" || cfg.Audio.ResolvedHopSize() != defaultHopSize {
		t.Errorf("audio %+v (hop %d), want 16000 / low / the default hop", cfg.Audio, cfg.Audio.ResolvedHopSize())
	}
	if cfg.NumSpeakers != 1 || cfg.NumLanguages != 1 || cfg.SpeakerIDMap != nil {
		t.Errorf("null counts / map: %d / %d / %v, want the defaults", cfg.NumSpeakers, cfg.NumLanguages, cfg.SpeakerIDMap)
	}
	if cfg.Inference.NoiseW != 0.9 || cfg.Inference.LengthScale != 2 {
		t.Errorf("inference %+v, want noise_w from noise_scale_w (0.9) and length_scale 2", cfg.Inference)
	}
}
