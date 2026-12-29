//go:build integration

package piperplus

// Phoneme alias contract (docs/spec/phoneme-alias-contract.toml, shared
// cases tests/fixtures/phoneme_aliases/cases.json generated from the
// training side). A config's phoneme_id_aliases names phoneme_id_map keys
// that point at the ids of a canonical key (the word-boundary space -> `#`,
// `, . ! ; : —` -> `_`, ...). The test model's config gets the fixture's
// phoneme_id_map and phoneme_id_aliases and goes through LoadVoice, the
// text path Synthesize takes, the timing names the CLI writes and phoneme
// silence.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strconv"
	"strings"
	"testing"

	"github.com/ayutaz/piper-plus/src/go/phonemize"
)

const phonemeAliasFixture = "tests/fixtures/phoneme_aliases/cases.json"

type phonemeAliasCases struct {
	NumSymbols       int                `json:"num_symbols"`
	PhonemeIDAliases map[string]string  `json:"phoneme_id_aliases"`
	PhonemeIDMap     map[string][]int64 `json:"phoneme_id_map"`
	TokenCases       []struct {
		Name       string   `json:"name"`
		Tokens     []string `json:"tokens"`
		PhonemeIDs []int64  `json:"phoneme_ids"`
	} `json:"token_cases"`
	TextCases []struct {
		Language   string  `json:"language"`
		Text       string  `json:"text"`
		PhonemeIDs []int64 `json:"phoneme_ids"`
	} `json:"text_cases"`
	ReverseMapCollisions  map[string]string `json:"reverse_map_collisions"`
	PhonemeSilenceAliases []string          `json:"phoneme_silence_aliases"`
}

func loadPhonemeAliasCases(t *testing.T) *phonemeAliasCases {
	t.Helper()
	_, file, _, _ := runtime.Caller(0)
	root := filepath.Clean(filepath.Join(filepath.Dir(file), "../../.."))
	data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(phonemeAliasFixture)))
	if err != nil {
		t.Fatalf("read %s: %v", phonemeAliasFixture, err)
	}
	var cases phonemeAliasCases
	if err := json.Unmarshal(data, &cases); err != nil {
		t.Fatalf("parse %s: %v", phonemeAliasFixture, err)
	}
	if len(cases.PhonemeIDAliases) == 0 || len(cases.TokenCases) == 0 || len(cases.TextCases) == 0 ||
		len(cases.ReverseMapCollisions) == 0 || len(cases.PhonemeSilenceAliases) == 0 {
		t.Fatalf("%s: a section is empty", phonemeAliasFixture)
	}
	return &cases
}

// writeAliasConfig writes the test model's config with the fixture's
// phoneme_id_map, num_symbols and phoneme_id_aliases; mutate (when not nil)
// edits the decoded config before it is written.
func writeAliasConfig(t *testing.T, modelPath string, cases *phonemeAliasCases, mutate func(map[string]any)) string {
	t.Helper()
	data, err := os.ReadFile(modelPath + ".json")
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(data, &cfg); err != nil {
		t.Fatal(err)
	}
	cfg["phoneme_id_map"] = cases.PhonemeIDMap
	cfg["num_symbols"] = cases.NumSymbols
	cfg["phoneme_id_aliases"] = cases.PhonemeIDAliases
	if mutate != nil {
		mutate(cfg)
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

func loadAliasVoice(t *testing.T, cases *phonemeAliasCases, opts ...LoadOption) *Voice {
	t.Helper()
	modelPath := testModelPath(t)
	cfgPath := writeAliasConfig(t, modelPath, cases, nil)
	opts = append([]LoadOption{WithConfig(cfgPath), WithNoWarmup()}, opts...)
	v, err := LoadVoice(context.Background(), modelPath, opts...)
	if err != nil {
		t.Fatalf("LoadVoice with phoneme_id_aliases: %v", err)
	}
	t.Cleanup(func() { _ = v.Close() })
	return v
}

// [encoding]: tokens -> ids with the map LoadVoice read, through the
// encoder the multilingual text path uses.
func TestPhonemeAliasContract_TokenCases(t *testing.T) {
	cases := loadPhonemeAliasCases(t)
	v := loadAliasVoice(t, cases)
	for _, c := range cases.TokenCases {
		t.Run(c.Name, func(t *testing.T) {
			got, _ := paddedPhonemeIDs(&phonemize.PhonemizeResult{Tokens: c.Tokens}, v.Config().PhonemeIDMap)
			if !reflect.DeepEqual(got, c.PhonemeIDs) {
				t.Errorf("tokens %q -> %v, want %v", c.Tokens, got, c.PhonemeIDs)
			}
		})
	}
}

// [encoding]: language + text -> ids through the G2P and the request
// Synthesize builds for one text.
func TestPhonemeAliasContract_TextCases(t *testing.T) {
	cases := loadPhonemeAliasCases(t)
	v := loadAliasVoice(t, cases)
	for _, c := range cases.TextCases {
		t.Run(c.Language, func(t *testing.T) {
			so := defaultSynthesisOptions()
			so.Language = c.Language
			req, _, err := v.prepareSynthesisRequest(c.Text, so)
			if err != nil {
				t.Fatalf("prepareSynthesisRequest(%q, %s): %v", c.Text, c.Language, err)
			}
			if !reflect.DeepEqual(req.PhonemeIDs, c.PhonemeIDs) {
				t.Errorf("%s %q -> %v, want %v", c.Language, c.Text, req.PhonemeIDs, c.PhonemeIDs)
			}
		})
	}
}

// [encoding] through Synthesize: each text case is one sentence, so the
// public API runs one inference fed exactly the fixture's ids.
func TestPhonemeAliasContract_TextCasesThroughSynthesize(t *testing.T) {
	cases := loadPhonemeAliasCases(t)
	v := loadAliasVoice(t, cases)
	var fed [][]int64
	v.inferHook = func(_ context.Context, req *SynthesisRequest) (*SynthesisResult, error) {
		fed = append(fed, append([]int64(nil), req.PhonemeIDs...))
		return &SynthesisResult{Audio: make([]int16, 2048), SampleRate: v.Config().Audio.SampleRate}, nil
	}
	for _, c := range cases.TextCases {
		t.Run(c.Language, func(t *testing.T) {
			fed = nil
			if _, err := v.Synthesize(context.Background(), c.Text, WithLanguage(c.Language)); err != nil {
				t.Fatalf("Synthesize(%q, %s): %v", c.Text, c.Language, err)
			}
			if len(fed) != 1 || !reflect.DeepEqual(fed[0], c.PhonemeIDs) {
				t.Errorf("%s %q fed %v, want one inference of %v", c.Language, c.Text, fed, c.PhonemeIDs)
			}
		})
	}
}

// [reverse_map]: an id shows its canonical key, not an alias key, with the
// map the CLI hands ResolveTimingTokens.
func TestPhonemeAliasContract_ReverseMapNames(t *testing.T) {
	cases := loadPhonemeAliasCases(t)
	v := loadAliasVoice(t, cases)
	if !reflect.DeepEqual(v.Config().PhonemeIDAliases, cases.PhonemeIDAliases) {
		t.Errorf("Config().PhonemeIDAliases = %q, want %q", v.Config().PhonemeIDAliases, cases.PhonemeIDAliases)
	}
	for idText, want := range cases.ReverseMapCollisions {
		id, err := strconv.ParseInt(idText, 10, 64)
		if err != nil {
			t.Fatal(err)
		}
		tokens, resolved := ResolveTimingTokens([]int64{id}, 1, v.Config().CanonicalPhonemeIDMap(), nil)
		if !resolved || len(tokens) != 1 || tokens[0] != want {
			t.Errorf("id %d is named %q (resolved %v), want %q", id, tokens, resolved, want)
		}
	}
}

// [config] invalid: a phoneme_id_aliases that is not an object of string ->
// string, names a key missing from phoneme_id_map, gives an alias other ids
// than its canonical key, or names a canonical key that is itself an alias
// (an alias pointing at itself, a chain) stops LoadVoice.
func TestPhonemeAliasContract_InvalidConfig(t *testing.T) {
	cases := loadPhonemeAliasCases(t)
	modelPath := testModelPath(t)
	const prefix = "piper-plus: config: phoneme_id_aliases: "
	for _, c := range []struct {
		name    string
		aliases any
	}{
		{"not_an_object", []any{"#"}},
		{"string_value", "#"},
		{"value_not_a_string", map[string]any{" ": 7}},
		{"alias_not_in_map", map[string]any{"zz-not-a-key": "#"}},
		{"canonical_not_in_map", map[string]any{" ": "zz-not-a-key"}},
		{"different_ids", map[string]any{" ": "_"}},
		{"alias_of_itself", map[string]any{"#": "#"}},
		{"chain", map[string]any{",": ".", ".": "_"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			cfgPath := writeAliasConfig(t, modelPath, cases, func(cfg map[string]any) {
				cfg["phoneme_id_aliases"] = c.aliases
			})
			v, err := LoadVoice(context.Background(), modelPath, WithConfig(cfgPath), WithNoWarmup())
			if err == nil {
				_ = v.Close()
				t.Fatalf("LoadVoice accepted phoneme_id_aliases %v", c.aliases)
			}
			var ce *ConfigError
			if !errors.As(err, &ce) {
				t.Errorf("error %v (%T) is not a *ConfigError", err, err)
			}
			if !strings.HasPrefix(err.Error(), prefix) {
				t.Errorf("error %q, want it to start with %q", err, prefix)
			}
		})
	}

	// A config without the key (every published model) loads as before.
	t.Run("absent", func(t *testing.T) {
		cfgPath := writeAliasConfig(t, modelPath, cases, func(cfg map[string]any) {
			delete(cfg, "phoneme_id_aliases")
		})
		v, err := LoadVoice(context.Background(), modelPath, WithConfig(cfgPath), WithNoWarmup())
		if err != nil {
			t.Fatalf("LoadVoice without phoneme_id_aliases: %v", err)
		}
		defer v.Close()
		if len(v.Config().PhonemeIDAliases) != 0 {
			t.Errorf("PhonemeIDAliases = %q, want none", v.Config().PhonemeIDAliases)
		}
	})
}

// phonemeSilenceAliasLine is the contract's [phoneme_silence] alias_key line.
func phonemeSilenceAliasLine(key, canonical string) string {
	return fmt.Sprintf("piper-plus: phoneme-silence: '%s' is an alias of '%s' in this model", key, canonical)
}

// hasErrorLine reports whether an error of err's chain prints as line.
func hasErrorLine(err error, line string) bool {
	for e := err; e != nil; e = errors.Unwrap(e) {
		if e.Error() == line {
			return true
		}
	}
	return false
}

// [phoneme_silence]: a silence key listed in phoneme_id_aliases is refused
// before synthesis, by the per-request map (text and ids) and by the
// load-time default the CLI's --phoneme-silence sets.
func TestPhonemeAliasContract_PhonemeSilenceRefusesAliasKeys(t *testing.T) {
	cases := loadPhonemeAliasCases(t)
	v := loadAliasVoice(t, cases)
	v.inferHook = func(context.Context, *SynthesisRequest) (*SynthesisResult, error) {
		t.Error("inference ran for a phoneme silence with an alias key")
		return nil, errors.New("unexpected inference")
	}
	ctx := context.Background()
	for _, key := range cases.PhonemeSilenceAliases {
		canonical, ok := cases.PhonemeIDAliases[key]
		if !ok {
			t.Fatalf("fixture: phoneme_silence_aliases key %q is not in phoneme_id_aliases", key)
		}
		want := phonemeSilenceAliasLine(key, canonical)
		silence := map[string]float64{key: 0.2}

		_, err := v.Synthesize(ctx, "Hello, world.", WithLanguage("en"), WithPhonemeSilence(silence))
		if !hasErrorLine(err, want) {
			t.Errorf("Synthesize with phoneme silence %q: error %v, want %q", key, err, want)
		}

		req := NewSynthesisRequest([]int64{1, 0, 10, 0, 7, 0, 44, 0, 2})
		req.PhonemeSilence = silence
		_, err = v.SynthesizeFromIDs(ctx, req)
		if !hasErrorLine(err, want) {
			t.Errorf("SynthesizeFromIDs with phoneme silence %q: error %v, want %q", key, err, want)
		}
	}

	// The load-time default (WithPhonemeSilenceLoad, the CLI's
	// --phoneme-silence) is refused when the voice is loaded.
	modelPath := testModelPath(t)
	cfgPath := writeAliasConfig(t, modelPath, cases, nil)
	for _, key := range cases.PhonemeSilenceAliases {
		want := phonemeSilenceAliasLine(key, cases.PhonemeIDAliases[key])
		lv, err := LoadVoice(ctx, modelPath, WithConfig(cfgPath), WithNoWarmup(),
			WithPhonemeSilenceLoad(map[string]float64{key: 0.2}))
		if err == nil {
			_ = lv.Close()
		}
		if !hasErrorLine(err, want) {
			t.Errorf("LoadVoice with phoneme silence %q: error %v, want %q", key, err, want)
		}
	}
}

// A canonical key keeps working as a phoneme silence key.
func TestPhonemeAliasContract_PhonemeSilenceCanonicalKeyWorks(t *testing.T) {
	cases := loadPhonemeAliasCases(t)
	v := loadAliasVoice(t, cases)
	req := NewSynthesisRequest([]int64{1, 0, 10, 0, 7, 0, 44, 0, 2})
	req.PhonemeSilence = map[string]float64{"#": 0.2}
	res, err := v.SynthesizeFromIDs(context.Background(), req)
	if err != nil {
		t.Fatalf("SynthesizeFromIDs with phoneme silence on %q: %v", "#", err)
	}
	if len(res.Audio) == 0 {
		t.Error("no audio")
	}
}
