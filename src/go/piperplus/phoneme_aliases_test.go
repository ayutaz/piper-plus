package piperplus

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

// writeAliasLoadConfig writes the repository's test model config with the
// phoneme alias fixture's phoneme_id_map and num_symbols, and aliases as
// phoneme_id_aliases. It needs no ONNX Runtime: LoadConfig reads only JSON.
func writeAliasLoadConfig(t *testing.T, aliases any) string {
	t.Helper()
	_, file, _, _ := runtime.Caller(0)
	root := filepath.Clean(filepath.Join(filepath.Dir(file), "../../.."))
	read := func(rel string) map[string]any {
		data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
		if err != nil {
			t.Fatalf("read %s: %v", rel, err)
		}
		var v map[string]any
		if err := json.Unmarshal(data, &v); err != nil {
			t.Fatalf("parse %s: %v", rel, err)
		}
		return v
	}
	fixture := read("tests/fixtures/phoneme_aliases/cases.json")
	cfg := read("test/models/multilingual-test-medium.onnx.json")
	cfg["phoneme_id_map"] = fixture["phoneme_id_map"]
	cfg["num_symbols"] = fixture["num_symbols"]
	if aliases == nil {
		cfg["phoneme_id_aliases"] = fixture["phoneme_id_aliases"]
	} else {
		cfg["phoneme_id_aliases"] = aliases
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

// [config] invalid: a canonical key that is itself an alias (an alias
// pointing at itself, a chain) stops LoadConfig with the contract's prefix,
// while the fixture's aliases (no chain) load.
func TestLoadConfigRefusesAliasOfAlias(t *testing.T) {
	const prefix = "piper-plus: config: phoneme_id_aliases: "
	for _, c := range []struct {
		name    string
		aliases map[string]any
	}{
		{"alias_of_itself", map[string]any{"#": "#"}},
		{"chain", map[string]any{",": ".", ".": "_"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			_, err := LoadConfig(writeAliasLoadConfig(t, c.aliases))
			if err == nil {
				t.Fatalf("LoadConfig accepted phoneme_id_aliases %v", c.aliases)
			}
			var ce *ConfigError
			if !errors.As(err, &ce) || ce.Code != ConfigErrPhonemeIDAliases {
				t.Errorf("error %v (%T) is not a *ConfigError with code %q", err, err, ConfigErrPhonemeIDAliases)
			}
			msg := err.Error()
			if !strings.HasPrefix(msg, prefix) || !strings.Contains(msg, "is itself an alias") ||
				strings.Contains(msg, "\n") {
				t.Errorf("error %q, want one line starting with %q naming the alias of an alias", msg, prefix)
			}
		})
	}

	t.Run("fixture", func(t *testing.T) {
		cfg, err := LoadConfig(writeAliasLoadConfig(t, nil))
		if err != nil {
			t.Fatalf("LoadConfig with the fixture's phoneme_id_aliases: %v", err)
		}
		if len(cfg.PhonemeIDAliases) == 0 {
			t.Error("PhonemeIDAliases is empty")
		}
	})
}
