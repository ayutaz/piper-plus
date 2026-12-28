package piperplus

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"math/big"
	"sort"
	"strconv"
	"strings"
)

// configIntMax is the largest integer a checked config.json key holds
// (docs/spec/inference-input-contract.toml [config_file.wrong_dtype]; the
// C# runtime reads them as Int32).
const configIntMax = math.MaxInt32

// configScaleKeys are the "inference" keys checked as numbers, in order.
var configScaleKeys = []string{"noise_scale", "length_scale", "noise_w", "noise_scale_w"}

// configValueError is the detail of a config.json value of the wrong JSON
// type (code ConfigErrWrongDtype) or an integer outside its range
// (ConfigErrOutOfRange): "<keypath> is <type>, expected <type>" /
// "<keypath> is <value>, expected <range>". The *ConfigError holding it
// prints "piper-plus: config: <code> (<detail>) [<path>]".
type configValueError struct {
	code   string
	detail string
}

func (e *configValueError) Error() string { return e.detail }

// decodeConfigJSON parses config.json. The top level must be one JSON
// object (a document that is not JSON, or whose top level is another type,
// returns an error the caller reports as ConfigErrInvalidJSON). Numbers
// are json.Number, so the source text tells 2 (an integer) from 2.0 (a
// number). The map keys are the document's keys, matched exactly later
// (encoding/json's struct decoding would match them case-insensitively).
func decodeConfigJSON(data []byte) (map[string]any, error) {
	// json.Unmarshal checks the whole document: one value, then only
	// white space.
	var probe json.RawMessage
	if err := json.Unmarshal(data, &probe); err != nil {
		return nil, err
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	var top any
	if err := dec.Decode(&top); err != nil {
		return nil, err
	}
	obj, ok := top.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("the top level is %s, expected an object", configJSONType(top))
	}
	return obj, nil
}

// configJSONType is the JSON type name of a decoded value, as the
// wrong-dtype line says it: null / boolean / integer (a number written
// without a fraction or an exponent) / number / string / array / object.
func configJSONType(v any) string {
	switch x := v.(type) {
	case nil:
		return "null"
	case bool:
		return "boolean"
	case json.Number:
		if isJSONIntegerText(string(x)) {
			return "integer"
		}
		return "number"
	case string:
		return "string"
	case []any:
		return "array"
	default:
		return "object"
	}
}

// isJSONIntegerText reports whether a JSON number is written without a
// fraction or an exponent.
func isJSONIntegerText(s string) bool {
	return !strings.ContainsAny(s, ".eE")
}

func configWrongDtype(keypath string, v any, expected string) error {
	return &configValueError{
		code:   ConfigErrWrongDtype,
		detail: fmt.Sprintf("%s is %s, expected %s", keypath, configJSONType(v), expected),
	}
}

// checkConfigInt checks an integer in [minimum, configIntMax] (no lower
// bound when hasMin is false): a boolean or a number with a fraction or an
// exponent is wrong-dtype, an integer outside the range out-of-range.
func checkConfigInt(keypath string, v any, minimum int64, hasMin bool) error {
	n, ok := v.(json.Number)
	if !ok || !isJSONIntegerText(string(n)) {
		return configWrongDtype(keypath, v, "integer")
	}
	value, ok := new(big.Int).SetString(string(n), 10)
	if !ok {
		return configWrongDtype(keypath, v, "integer")
	}
	if value.Cmp(big.NewInt(configIntMax)) <= 0 && (!hasMin || value.Cmp(big.NewInt(minimum)) >= 0) {
		return nil
	}
	expected := fmt.Sprintf("at most %d", configIntMax)
	if hasMin {
		expected = fmt.Sprintf("%d to %d", minimum, configIntMax)
	}
	return &configValueError{
		code:   ConfigErrOutOfRange,
		detail: fmt.Sprintf("%s is %s, expected %s", keypath, value.String(), expected),
	}
}

// checkConfigObject is true for an object, false for null (the key is
// absent), wrong-dtype for anything else.
func checkConfigObject(keypath string, v any) (map[string]any, bool, error) {
	if v == nil {
		return nil, false, nil
	}
	obj, ok := v.(map[string]any)
	if !ok {
		return nil, false, configWrongDtype(keypath, v, "object")
	}
	return obj, true, nil
}

// configMapKeyPath is parent["key"]: the map key as a JSON string, with
// only `"`, `\` and U+0000 to U+001F escaped (\b \f \n \r \t, else \u00xx
// in lowercase hex); every other character as it is.
func configMapKeyPath(parent, key string) string {
	var b strings.Builder
	b.WriteString(parent)
	b.WriteString(`["`)
	for _, r := range key {
		switch r {
		case '"':
			b.WriteString(`\"`)
		case '\\':
			b.WriteString(`\\`)
		case '\b':
			b.WriteString(`\b`)
		case '\f':
			b.WriteString(`\f`)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		default:
			if r < 0x20 {
				fmt.Fprintf(&b, `\u%04x`, r)
			} else {
				b.WriteRune(r)
			}
		}
	}
	b.WriteString(`"]`)
	return b.String()
}

// sortedKeys are the keys of m in order, so the first wrong value reported
// does not depend on Go's map order (the contract leaves the order inside
// a map open).
func sortedKeys(m map[string]any) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

// checkConfigDtypes refuses a config.json value of the wrong JSON type
// (docs/spec/inference-input-contract.toml [config_file.wrong_dtype]; the
// canonical reader is piper_train.ort_utils.check_config_dtypes). The keys
// some runtime synthesizes with are checked in this order and the first
// wrong one is returned (a *configValueError):
//
//   - audio: an object; audio.sample_rate an integer >= 1, audio.hop_size an
//     integer (0 and below fall back to 256);
//   - inference: an object; noise_scale / length_scale / noise_w /
//     noise_scale_w numbers (an integer is a number);
//   - num_speakers / num_languages / num_symbols: integers >= 0;
//   - speaker_id_map / language_id_map: objects of integers >= 0;
//   - phoneme_id_map: an object of arrays of integers >= 0;
//   - phoneme_map: an object of arrays of strings.
//
// Every integer is at most 2^31 - 1. A boolean is never a number, and a
// number written with a fraction or an exponent (2.0) is not an integer. A
// checked key whose value is null is the absent key; a null map value or
// array element is wrong-dtype. The other keys (dataset, espeak, language,
// piper_version, prosody_*, audio.quality, unknown keys) are not looked at,
// whatever their type, and keys match exactly (Num_Speakers is another
// key). phoneme_type and speaker_embedding_dim keep their own codes.
func checkConfigDtypes(config map[string]any) error {
	audio, ok, err := checkConfigObject("audio", config["audio"])
	if err != nil {
		return err
	}
	if ok {
		if v := audio["sample_rate"]; v != nil {
			if err := checkConfigInt("audio.sample_rate", v, 1, true); err != nil {
				return err
			}
		}
		if v := audio["hop_size"]; v != nil {
			if err := checkConfigInt("audio.hop_size", v, 0, false); err != nil {
				return err
			}
		}
	}
	inference, ok, err := checkConfigObject("inference", config["inference"])
	if err != nil {
		return err
	}
	if ok {
		for _, key := range configScaleKeys {
			v := inference[key]
			if v == nil {
				continue
			}
			if _, isNumber := v.(json.Number); !isNumber {
				return configWrongDtype("inference."+key, v, "number")
			}
		}
	}
	for _, key := range []string{"num_speakers", "num_languages", "num_symbols"} {
		if v := config[key]; v != nil {
			if err := checkConfigInt(key, v, 0, true); err != nil {
				return err
			}
		}
	}
	for _, key := range []string{"speaker_id_map", "language_id_map"} {
		idMap, ok, err := checkConfigObject(key, config[key])
		if err != nil {
			return err
		}
		if !ok {
			continue
		}
		for _, name := range sortedKeys(idMap) {
			if err := checkConfigInt(configMapKeyPath(key, name), idMap[name], 0, true); err != nil {
				return err
			}
		}
	}
	for _, table := range []struct{ key, element string }{
		{"phoneme_id_map", "integer"},
		{"phoneme_map", "string"},
	} {
		m, ok, err := checkConfigObject(table.key, config[table.key])
		if err != nil {
			return err
		}
		if !ok {
			continue
		}
		for _, name := range sortedKeys(m) {
			path := configMapKeyPath(table.key, name)
			values, isArray := m[name].([]any)
			if !isArray {
				return configWrongDtype(path, m[name], "array")
			}
			for i, v := range values {
				elem := fmt.Sprintf("%s[%d]", path, i)
				if table.element == "integer" {
					if err := checkConfigInt(elem, v, 0, true); err != nil {
						return err
					}
				} else if _, isString := v.(string); !isString {
					return configWrongDtype(elem, v, "string")
				}
			}
		}
	}
	return nil
}

// configInt is a JSON integer that fits int64 (false for any other value).
// checkConfigDtypes keeps the checked integers within [0, 2^31 - 1]
// (audio.hop_size has no lower bound).
func configInt(v any) (int64, bool) {
	n, ok := v.(json.Number)
	if !ok || !isJSONIntegerText(string(n)) {
		return 0, false
	}
	i, err := strconv.ParseInt(string(n), 10, 64)
	return i, err == nil
}

// configFloat32 is a JSON number as a float32 (false for any other value).
// A value beyond float32 is infinite; the scale range check refuses it at
// synthesis.
func configFloat32(v any) (float32, bool) {
	n, ok := v.(json.Number)
	if !ok {
		return 0, false
	}
	// A json.Number is well formed: the only error is ErrRange, with ±Inf
	// or 0 as the value.
	f, _ := strconv.ParseFloat(string(n), 64)
	return float32(f), true
}

// configIDLists is m as phoneme-style id lists when every value is an
// array of JSON integers that fit int64 (false otherwise).
func configIDLists(m map[string]any) (map[string][]int64, bool) {
	out := make(map[string][]int64, len(m))
	for k, v := range m {
		values, ok := v.([]any)
		if !ok {
			return nil, false
		}
		ids := make([]int64, 0, len(values))
		for _, e := range values {
			i, ok := configInt(e)
			if !ok {
				return nil, false
			}
			ids = append(ids, i)
		}
		out[k] = ids
	}
	return out, true
}

// applyConfigJSON fills cfg (holding the defaults) from a config.json
// object that passed checkConfigDtypes. Only the exact keys are read; a
// null value keeps the default. A key the contract does not check
// (dataset, espeak, language, piper_version, prosody_*, audio.quality) is
// read when it has the type of its field and left out otherwise.
func applyConfigJSON(cfg *VoiceConfig, top map[string]any) {
	if s, ok := top["dataset"].(string); ok {
		cfg.Dataset = s
	}
	if audio, ok := top["audio"].(map[string]any); ok {
		if i, ok := configInt(audio["sample_rate"]); ok && i >= math.MinInt32 && i <= math.MaxInt32 {
			cfg.Audio.SampleRate = int(i)
		}
		if s, ok := audio["quality"].(string); ok {
			cfg.Audio.Quality = s
		}
		if hop := audio["hop_size"]; hop != nil {
			// At most 2^31 - 1 (checked); an integer below int64 is one of
			// the "0 and below" values that fall back to 256.
			if i, ok := configInt(hop); ok && i <= math.MaxInt32 {
				cfg.Audio.HopSize = int(max(i, -1))
			} else {
				cfg.Audio.HopSize = 0
			}
		}
	}
	if espeak, ok := top["espeak"].(map[string]any); ok {
		cfg.Espeak = &EspeakConfig{}
		if s, ok := espeak["voice"].(string); ok {
			cfg.Espeak.Voice = s
		}
	}
	if language, ok := top["language"].(map[string]any); ok {
		cfg.Language = &LanguageConfig{}
		if s, ok := language["code"].(string); ok {
			cfg.Language.Code = s
		}
	}
	if inference, ok := top["inference"].(map[string]any); ok {
		if f, ok := configFloat32(inference["noise_scale"]); ok {
			cfg.Inference.NoiseScale = f
		}
		if f, ok := configFloat32(inference["length_scale"]); ok {
			cfg.Inference.LengthScale = f
		}
		// "noise_w" wins over the older "noise_scale_w" (#1072).
		if f, ok := configFloat32(inference["noise_w"]); ok {
			cfg.Inference.NoiseW = f
		} else if f, ok := configFloat32(inference["noise_scale_w"]); ok {
			cfg.Inference.NoiseW = f
		}
	}
	if s, ok := top["phoneme_type"].(string); ok {
		cfg.PhonemeType = PhonemeType(s)
	}
	if m, ok := top["phoneme_map"].(map[string]any); ok {
		cfg.PhonemeMap = make(map[string][]string, len(m))
		for k, v := range m {
			values, _ := v.([]any)
			list := make([]string, 0, len(values))
			for _, e := range values {
				s, _ := e.(string)
				list = append(list, s)
			}
			cfg.PhonemeMap[k] = list
		}
	}
	if m, ok := top["phoneme_id_map"].(map[string]any); ok {
		cfg.PhonemeIDMap, _ = configIDLists(m)
	}
	for key, dst := range map[string]*int{
		"num_symbols":   &cfg.NumSymbols,
		"num_speakers":  &cfg.NumSpeakers,
		"num_languages": &cfg.NumLanguages,
	} {
		if i, ok := configInt(top[key]); ok && i >= math.MinInt32 && i <= math.MaxInt32 {
			*dst = int(i)
		}
	}
	for key, dst := range map[string]*map[string]int64{
		"speaker_id_map":  &cfg.SpeakerIDMap,
		"language_id_map": &cfg.LanguageIDMap,
	} {
		m, ok := top[key].(map[string]any)
		if !ok {
			continue
		}
		*dst = make(map[string]int64, len(m))
		for k, v := range m {
			i, _ := configInt(v)
			(*dst)[k] = i
		}
	}
	if s, ok := top["piper_version"].(string); ok {
		cfg.PiperVersion = s
	}
	if i, ok := configInt(top["prosody_num_symbols"]); ok && i >= math.MinInt32 && i <= math.MaxInt32 {
		cfg.ProsodyNumSymbols = int(i)
	}
	if m, ok := top["prosody_id_map"].(map[string]any); ok {
		if lists, ok := configIDLists(m); ok {
			cfg.ProsodyIDMap = lists
		}
	}
}
