package piperplus

// Language codes on the text synthesis path (Issue #1399 / #1019).
//
// docs/spec/pt-dialect-contract.toml [language_codes]: "pt", "pt-BR" and
// "pt-br" read Portuguese as Brazilian, "pt-PT" and "pt-pt" as European, and
// all five take the language ID of "pt" in language_id_map. A code that is
// not in a model's language_id_map is an error; a model without a
// language_id_map warns once and goes on.
//
// The pt cases read tests/fixtures/g2p/pt_dialect_parity.json through
// prepareSynthesisRequest, the function Synthesize, SynthesizeStream and the
// HTTP server phonemize with. The fixture spells tʃ / dʒ in IPA; they are
// mapped to the runtime PUA with phonemize.MapSequence, as
// phonemize/pt_dialect_parity_test.go does.

import (
	"bytes"
	"errors"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/ayutaz/piper-plus/src/go/phonemize"
)

type ptDialectCodeFixture struct {
	TestCases []struct {
		Phenomenon string `json:"phenomenon"`
		Examples   []struct {
			Word string   `json:"word"`
			BR   []string `json:"br"`
			EU   []string `json:"eu"`
		} `json:"examples"`
	} `json:"test_cases"`
}

// ptDialectCodes are the five codes of the contract and the dialect each
// one reads.
var ptDialectCodes = []struct {
	code string
	eu   bool
}{
	{"pt", false},
	{"pt-BR", false},
	{"pt-br", false},
	{"pt-PT", true},
	{"pt-pt", true},
}

func loadPtDialectCodeFixture(t *testing.T) ptDialectCodeFixture {
	t.Helper()
	var f ptDialectCodeFixture
	readInlineRepoJSON(t, "tests/fixtures/g2p/pt_dialect_parity.json", &f)
	if len(f.TestCases) == 0 {
		t.Fatal("pt_dialect_parity.json has no test cases")
	}
	return f
}

// ptPhonemeIDMap gives every fixture token (BR and EU) its own ID, so the IDs
// of a request can be read back as tokens.
func ptPhonemeIDMap(f ptDialectCodeFixture) map[string][]int64 {
	m := map[string][]int64{"_": {0}, "^": {1}, "$": {2}, " ": {3}}
	next := int64(4)
	for _, tc := range f.TestCases {
		for _, ex := range tc.Examples {
			for _, seq := range [][]string{ex.BR, ex.EU} {
				for _, tok := range phonemize.MapSequence(seq) {
					key := phonemize.RegisterToken(tok)
					if _, ok := m[key]; !ok {
						m[key] = []int64{next}
						next++
					}
				}
			}
		}
	}
	return m
}

// requestTokens reads the IDs of a padded request back as tokens without the
// BOS, PAD and EOS frame.
func requestTokens(t *testing.T, ids []int64, idMap map[string][]int64) []string {
	t.Helper()
	byID := make(map[int64]string, len(idMap))
	for tok, v := range idMap {
		byID[v[0]] = tok
	}
	var out []string
	for i, id := range ids {
		tok, ok := byID[id]
		if !ok {
			t.Fatalf("ID %d is not in the map", id)
		}
		switch {
		case tok == "_":
			continue
		case i == 0 && tok == "^":
			continue
		case i == len(ids)-1 && tok == "$":
			continue
		}
		out = append(out, tok)
	}
	return out
}

// newCodeTestVoice builds a Voice for config the way LoadVoice does, without
// a model.
func newCodeTestVoice(t *testing.T, config *VoiceConfig, logger *slog.Logger) *Voice {
	t.Helper()
	ph, ptDialects, err := createPhonemizers(config, &dictData{})
	if err != nil {
		t.Fatalf("createPhonemizers: %v", err)
	}
	return &Voice{config: config, phonemizer: ph, ptDialects: ptDialects, logger: logger}
}

func checkPtCodesThroughRequest(t *testing.T, v *Voice, f ptDialectCodeFixture, wantLID int64) {
	t.Helper()
	count := 0
	for _, c := range ptDialectCodes {
		for _, tc := range f.TestCases {
			for _, ex := range tc.Examples {
				want := ex.BR
				if c.eu {
					want = ex.EU
				}
				so := defaultSynthesisOptions()
				so.Language = c.code
				req, _, err := v.prepareSynthesisRequest(ex.Word, so)
				if err != nil {
					t.Fatalf("%s %q: %v", c.code, ex.Word, err)
				}
				if req.LanguageID != wantLID {
					t.Errorf("%s %q: LanguageID = %d, want %d", c.code, ex.Word, req.LanguageID, wantLID)
				}
				got := requestTokens(t, req.PhonemeIDs, v.config.PhonemeIDMap)
				w := make([]string, 0, len(want))
				for _, tok := range phonemize.MapSequence(want) {
					w = append(w, phonemize.RegisterToken(tok))
				}
				if !reflect.DeepEqual(got, w) {
					t.Errorf("%s on %s / %q: got %q, want %q", c.code, tc.Phenomenon, ex.Word, got, w)
				}
				count++
			}
		}
	}
	if count == 0 {
		t.Fatal("fixture has no examples")
	}
}

// TestPtDialectCodes_MultilingualModel: on a model whose language_id_map has
// "pt", the five codes read the fixture words in their dialect and take the
// ID of "pt".
func TestPtDialectCodes_MultilingualModel(t *testing.T) {
	f := loadPtDialectCodeFixture(t)
	config := &VoiceConfig{
		NumLanguages:  2,
		LanguageIDMap: map[string]int64{"en": 0, "pt": 1},
		PhonemeIDMap:  ptPhonemeIDMap(f),
	}
	checkPtCodesThroughRequest(t, newCodeTestVoice(t, config, nil), f, 1)
}

// TestPtDialectCodes_SingleLanguageModel: a Portuguese model without a
// language_id_map reads the dialect the code names.
func TestPtDialectCodes_SingleLanguageModel(t *testing.T) {
	f := loadPtDialectCodeFixture(t)
	config := &VoiceConfig{
		NumLanguages: 1,
		Language:     &LanguageConfig{Code: "pt"},
		PhonemeIDMap: ptPhonemeIDMap(f),
	}
	logger := slog.New(slog.NewTextHandler(&bytes.Buffer{}, nil))
	checkPtCodesThroughRequest(t, newCodeTestVoice(t, config, logger), f, 0)
}

// TestPtDialectCodes_ConfigLanguageCode: a single-language model whose config
// names a dialect is read in that dialect when no code is given.
func TestPtDialectCodes_ConfigLanguageCode(t *testing.T) {
	f := loadPtDialectCodeFixture(t)
	for _, c := range ptDialectCodes {
		config := &VoiceConfig{
			NumLanguages: 1,
			Language:     &LanguageConfig{Code: c.code},
			PhonemeIDMap: ptPhonemeIDMap(f),
		}
		v := newCodeTestVoice(t, config, nil)
		for _, tc := range f.TestCases {
			for _, ex := range tc.Examples {
				want := ex.BR
				if c.eu {
					want = ex.EU
				}
				req, _, err := v.prepareSynthesisRequest(ex.Word, defaultSynthesisOptions())
				if err != nil {
					t.Fatalf("config %s %q: %v", c.code, ex.Word, err)
				}
				got := requestTokens(t, req.PhonemeIDs, config.PhonemeIDMap)
				w := make([]string, 0, len(want))
				for _, tok := range phonemize.MapSequence(want) {
					w = append(w, phonemize.RegisterToken(tok))
				}
				if !reflect.DeepEqual(got, w) {
					t.Errorf("config %s on %q: got %q, want %q", c.code, ex.Word, got, w)
				}
			}
		}
	}
}

// TestLanguageCode_NotInMap: a code that is not in language_id_map is an
// ErrUnsupportedLang that names the code and the codes the model takes.
// Codes outside the five of the contract ("PT-pt") are not Portuguese.
func TestLanguageCode_NotInMap(t *testing.T) {
	config := &VoiceConfig{
		NumLanguages:  2,
		LanguageIDMap: map[string]int64{"en": 0, "pt": 1},
		PhonemeIDMap:  map[string][]int64{"_": {0}, "^": {1}, "$": {2}, " ": {3}, "a": {4}},
	}
	v := newCodeTestVoice(t, config, nil)
	for _, code := range []string{"de", "PT-pt", "PT", "pt_PT", "es"} {
		so := defaultSynthesisOptions()
		so.Language = code
		_, _, err := v.prepareSynthesisRequest("a", so)
		if err == nil {
			t.Errorf("%q: no error", code)
			continue
		}
		if !errors.Is(err, ErrUnsupportedLang) {
			t.Errorf("%q: error %v is not ErrUnsupportedLang", code, err)
		}
		msg := err.Error()
		for _, part := range []string{`"` + code + `"`, "en", "pt", "pt-PT", "pt-BR"} {
			if !strings.Contains(msg, part) {
				t.Errorf("%q: error %q does not name %q", code, msg, part)
			}
		}
	}
}

// TestLanguageCode_NoMapWarnsOnce: a model without a language_id_map takes
// any code, sends language ID 0 and warns once per Voice.
func TestLanguageCode_NoMapWarnsOnce(t *testing.T) {
	config := &VoiceConfig{
		NumLanguages: 1,
		Language:     &LanguageConfig{Code: "es"},
		PhonemeIDMap: map[string][]int64{"_": {0}, "^": {1}, "$": {2}, " ": {3}},
	}
	next := int64(4)
	for _, tok := range []string{"o", "l", "a", "ˈ"} {
		config.PhonemeIDMap[tok] = []int64{next}
		next++
	}
	var buf bytes.Buffer
	v := newCodeTestVoice(t, config, slog.New(slog.NewTextHandler(&buf, nil)))
	for _, code := range []string{"de", "fr"} {
		so := defaultSynthesisOptions()
		so.Language = code
		req, _, err := v.prepareSynthesisRequest("hola", so)
		if err != nil {
			t.Fatalf("%q: %v", code, err)
		}
		if req.LanguageID != 0 {
			t.Errorf("%q: LanguageID = %d, want 0", code, req.LanguageID)
		}
	}
	if n := strings.Count(buf.String(), "level=WARN"); n != 1 {
		t.Errorf("got %d warnings, want 1:\n%s", n, buf.String())
	}
	if !strings.Contains(buf.String(), "de") {
		t.Errorf("warning does not name the code:\n%s", buf.String())
	}

	// No code, no warning.
	buf.Reset()
	v2 := newCodeTestVoice(t, config, slog.New(slog.NewTextHandler(&buf, nil)))
	if _, _, err := v2.prepareSynthesisRequest("hola", defaultSynthesisOptions()); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(buf.String(), "level=WARN") {
		t.Errorf("warned without a language code:\n%s", buf.String())
	}
}

// TestHandler_Synthesize_UnknownLanguage: the HTTP server answers a code the
// model does not take with 400, not 500.
func TestHandler_Synthesize_UnknownLanguage(t *testing.T) {
	config := &VoiceConfig{
		NumLanguages:  2,
		LanguageIDMap: map[string]int64{"en": 0, "pt": 1},
		PhonemeIDMap:  map[string][]int64{"_": {0}, "^": {1}, "$": {2}},
	}
	s := NewServer(newCodeTestVoice(t, config, nil), slog.New(slog.NewTextHandler(&bytes.Buffer{}, nil)))
	req := httptest.NewRequest(http.MethodPost, "/synthesize", strings.NewReader(`{"text":"ola","language":"de"}`))
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	s.Handler().ServeHTTP(w, req)
	if w.Code != http.StatusBadRequest {
		t.Fatalf("status = %d, want %d (%s)", w.Code, http.StatusBadRequest, w.Body.String())
	}
	if !strings.Contains(w.Body.String(), "de") {
		t.Errorf("body %q does not name the code", w.Body.String())
	}
}
