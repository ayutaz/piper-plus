package piperplus

import (
	"bytes"
	"log/slog"
	"testing"
)

// TestPtDialectCodes_DefaultMultilingualLanguages: a single-language
// "multilingual" config that names no language is read over the six trained
// languages (defaultMultilingualLanguages, #1082), "pt" among them, so the
// five Portuguese codes read the fixture words in their dialect there too
// (docs/spec/pt-dialect-contract.toml [language_codes]). The model has no
// language_id_map, so no language ID is sent.
func TestPtDialectCodes_DefaultMultilingualLanguages(t *testing.T) {
	f := loadPtDialectCodeFixture(t)
	config := &VoiceConfig{
		NumLanguages: 1,
		PhonemeType:  PhonemeTypeMultilingual,
		PhonemeIDMap: ptPhonemeIDMap(f),
	}
	if defaultMultilingualLanguages(config) == nil {
		t.Fatal("config must take the default multilingual languages")
	}
	logger := slog.New(slog.NewTextHandler(&bytes.Buffer{}, nil))
	v := newCodeTestVoice(t, config, logger)
	if v.ptDialects == nil {
		t.Fatal("ptDialects is nil: pt-PT would read Brazilian")
	}
	checkPtCodesThroughRequest(t, v, f, 0)
}
