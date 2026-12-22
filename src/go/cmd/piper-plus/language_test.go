package main

// --language on the CLI (Issue #1019 / #1399): a code that is not in the
// model's language_id_map stops the CLI before synthesis with an error that
// names the code and the codes the model takes; a model without a
// language_id_map takes the code (the library warns once and goes on). The
// five Portuguese codes of docs/spec/pt-dialect-contract.toml take the ID of
// "pt".

import (
	"errors"
	"strings"
	"testing"

	"github.com/ayutaz/piper-plus/src/go/piperplus"
)

func sixLangConfig() *piperplus.VoiceConfig {
	return &piperplus.VoiceConfig{
		NumLanguages:  6,
		LanguageIDMap: map[string]int64{"ja": 0, "en": 1, "zh": 2, "es": 3, "fr": 4, "pt": 5},
	}
}

func TestCheckLanguageFlag_PtCodesTakePtID(t *testing.T) {
	cfg := sixLangConfig()
	for _, code := range []string{"pt", "pt-BR", "pt-br", "pt-PT", "pt-pt"} {
		if err := checkLanguageFlag(cfg, code); err != nil {
			t.Errorf("%q: %v", code, err)
		}
		id, ok, err := cfg.ResolveLanguageID(code)
		if err != nil || !ok || id != 5 {
			t.Errorf("ResolveLanguageID(%q) = %d, %v, %v; want 5, true, nil", code, id, ok, err)
		}
	}
}

func TestCheckLanguageFlag_NotInMap(t *testing.T) {
	cfg := sixLangConfig()
	for _, code := range []string{"de", "ko", "PT-pt", "pt_PT"} {
		err := checkLanguageFlag(cfg, code)
		if err == nil {
			t.Errorf("%q: no error", code)
			continue
		}
		if !errors.Is(err, piperplus.ErrUnsupportedLang) {
			t.Errorf("%q: %v is not ErrUnsupportedLang", code, err)
		}
		msg := err.Error()
		for _, part := range []string{`"` + code + `"`, "ja", "en", "zh", "es", "fr", "pt", "pt-PT"} {
			if !strings.Contains(msg, part) {
				t.Errorf("%q: error %q does not name %q", code, msg, part)
			}
		}
	}
}

func TestCheckLanguageFlag_NoMapGoesOn(t *testing.T) {
	cfg := &piperplus.VoiceConfig{NumLanguages: 1, Language: &piperplus.LanguageConfig{Code: "ja"}}
	for _, code := range []string{"", "ja", "de", "pt-PT"} {
		if err := checkLanguageFlag(cfg, code); err != nil {
			t.Errorf("%q: %v", code, err)
		}
		if _, ok, err := cfg.ResolveLanguageID(code); ok || err != nil {
			t.Errorf("ResolveLanguageID(%q) = _, %v, %v; want no ID and no error", code, ok, err)
		}
	}
}

func TestCheckLanguageFlag_NoCodeOnMultilingual(t *testing.T) {
	if err := checkLanguageFlag(sixLangConfig(), ""); err != nil {
		t.Errorf("no --language: %v", err)
	}
}
