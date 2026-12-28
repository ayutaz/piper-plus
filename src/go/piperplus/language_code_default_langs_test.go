package piperplus

import (
	"bytes"
	"log/slog"
	"reflect"
	"testing"

	"github.com/ayutaz/piper-plus/src/go/phonemize"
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

// TestSwedishCode_DefaultMultilingualLanguages: on a "multilingual" config
// without a language_id_map, --language sv reads Latin text with the Swedish
// rules, as Python's PiperVoice._multilingual_languages adds "sv" to the
// default languages for that code. The config's language block plays no part
// (a code "sv" there was the only way Go read Swedish before #1442), and
// without the code the default languages, which lack "sv", read the text.
func TestSwedishCode_DefaultMultilingualLanguages(t *testing.T) {
	swedish, err := phonemize.NewSwedishPhonemizer().PhonemizeWithProsody("sjuk")
	if err != nil {
		t.Fatal(err)
	}
	idMap := map[string][]int64{"_": {0}, "^": {1}, "$": {2}, " ": {3}}
	for _, tok := range swedish.Tokens {
		if _, ok := idMap[tok]; !ok {
			idMap[tok] = []int64{int64(len(idMap))}
		}
	}
	read := func(v *Voice, code string) []string {
		t.Helper()
		so := defaultSynthesisOptions()
		so.Language = code
		req, _, err := v.prepareSynthesisRequest("sjuk", so)
		if err != nil {
			t.Fatalf("%q: %v", code, err)
		}
		return requestTokens(t, req.PhonemeIDs, idMap)
	}
	for _, lang := range []*LanguageConfig{nil, {Code: "sv"}, {Code: "en_US"}} {
		config := &VoiceConfig{NumLanguages: 1, PhonemeType: PhonemeTypeMultilingual, Language: lang, PhonemeIDMap: idMap}
		v := newCodeTestVoice(t, config, slog.New(slog.NewTextHandler(&bytes.Buffer{}, nil)))
		if got := read(v, "sv"); !reflect.DeepEqual(got, swedish.Tokens) {
			t.Errorf("language block %+v, --language sv: %q, want the Swedish %q", lang, got, swedish.Tokens)
		}
		if got := read(v, ""); reflect.DeepEqual(got, swedish.Tokens) {
			t.Errorf("language block %+v, no code: read as Swedish %q; the default languages have no sv", lang, got)
		}
	}
	// "bilingual" reads ja and en only (Python returns ["ja", "en"] first).
	bi := newCodeTestVoice(t, &VoiceConfig{NumLanguages: 1, PhonemeType: PhonemeTypeBilingual, PhonemeIDMap: idMap},
		slog.New(slog.NewTextHandler(&bytes.Buffer{}, nil)))
	if got := read(bi, "sv"); reflect.DeepEqual(got, swedish.Tokens) {
		t.Errorf("bilingual, --language sv: read as Swedish %q", got)
	}
}
