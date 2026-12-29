//go:build integration

package main

// Phoneme alias contract (docs/spec/phoneme-alias-contract.toml) through
// the CLI: --phoneme-silence refuses an alias key with one error line, and
// --output-timing names an id by its canonical key. The test model's config
// gets the phoneme_id_map and phoneme_id_aliases of
// tests/fixtures/phoneme_aliases/cases.json.

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

const phonemeAliasCasesFixture = "tests/fixtures/phoneme_aliases/cases.json"

// phonemeAliasCLIConfig writes the test model's config with the fixture's
// phoneme_id_map, num_symbols and phoneme_id_aliases and returns the model
// path, the config path and the fixture's aliases.
func phonemeAliasCLIConfig(t *testing.T) (model, config string, aliases map[string]string) {
	t.Helper()
	if os.Getenv("ONNX_RUNTIME_SHARED_LIBRARY_PATH") == "" {
		t.Skip("ONNX_RUNTIME_SHARED_LIBRARY_PATH not set")
	}
	model = os.Getenv("PIPER_PLUS_TEST_MODEL")
	if model == "" {
		t.Skip("PIPER_PLUS_TEST_MODEL not set")
	}
	data, err := os.ReadFile(repoFixturePath(t, phonemeAliasCasesFixture))
	if err != nil {
		t.Fatal(err)
	}
	var cases struct {
		NumSymbols       int                `json:"num_symbols"`
		PhonemeIDAliases map[string]string  `json:"phoneme_id_aliases"`
		PhonemeIDMap     map[string][]int64 `json:"phoneme_id_map"`
	}
	if err := json.Unmarshal(data, &cases); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(model + ".json")
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	cfg["phoneme_id_map"] = cases.PhonemeIDMap
	cfg["num_symbols"] = cases.NumSymbols
	cfg["phoneme_id_aliases"] = cases.PhonemeIDAliases
	out, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	config = filepath.Join(t.TempDir(), "config.json")
	if err := os.WriteFile(config, out, 0o600); err != nil {
		t.Fatal(err)
	}
	return model, config, cases.PhonemeIDAliases
}

// [phoneme_silence]: `,` is an alias of `_` (the PAD id), so
// --phoneme-silence ,:0.3 is refused with the contract's line and exit 1.
func TestCLI_PhonemeSilenceRefusesAliasKey(t *testing.T) {
	t.Parallel()
	model, config, aliases := phonemeAliasCLIConfig(t)
	if aliases[","] != "_" {
		t.Fatalf("fixture: ',' is an alias of %q, want '_'", aliases[","])
	}
	out := filepath.Join(t.TempDir(), "out.wav")
	res := runCLI(t, nil,
		"--model", model, "--config", config, "--no-warmup",
		"--phoneme-silence", ",:0.3",
		"--text", "Hello, world.", "--language", "en", "--output-file", out)
	requireErrorLine(t, "--phoneme-silence ,:0.3", res,
		"piper-plus: phoneme-silence: ',' is an alias of '_' in this model")
	if res.code != 1 {
		t.Errorf("exit %d, want 1", res.code)
	}
	if _, err := os.Stat(out); err == nil {
		t.Error("the WAV was written")
	}
}

// [reverse_map]: the timing file names the `#`, `j`, `y` and `ɐ̃` ids by
// their canonical keys, not by the alias keys that sort first.
func TestCLI_TimingNamesCanonicalKeys(t *testing.T) {
	t.Parallel()
	model, config, _ := phonemeAliasCLIConfig(t)
	dir := t.TempDir()
	stdin := []byte(`{"phoneme_ids": [1, 0, 10, 0, 7, 0, 51, 0, 64, 0, 153, 0, 2]}` + "\n")
	res := runCLI(t, stdin,
		"--model", model, "--config", config, "--no-warmup", "--json-input",
		"--output-dir", dir, "--output-timing", filepath.Join(dir, "timing.json"))
	if res.code != 0 {
		t.Fatalf("exit %d:\n%s", res.code, res.stderr)
	}
	files, _ := filepath.Glob(filepath.Join(dir, "timing*.json"))
	if len(files) != 1 {
		t.Fatalf("timing files %q, want one", files)
	}
	data, err := os.ReadFile(files[0])
	if err != nil {
		t.Fatal(err)
	}
	var timing struct {
		Phonemes []struct {
			Phoneme string `json:"phoneme"`
		} `json:"phonemes"`
	}
	if err := json.Unmarshal(data, &timing); err != nil {
		t.Fatalf("parse %s: %v", files[0], err)
	}
	var got []string
	for _, p := range timing.Phonemes {
		got = append(got, p.Phoneme)
	}
	if want := []string{"a", "#", "j", "y", "ɐ̃"}; !reflect.DeepEqual(got, want) {
		t.Errorf("timing names %q, want %q", got, want)
	}
}
