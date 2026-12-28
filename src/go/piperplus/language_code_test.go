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
	"context"
	"encoding/json"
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

// TestPtDialectCodes_ConfigLanguageCodeIsNotRead: the language block of a
// "multilingual" config without a language_id_map does not pick the
// phonemizer (Python PiperVoice._multilingual_languages and Rust
// VoiceConfig::phonemizer_languages do not read it; #1442). Without a code
// the text reads as it does on the same config with no language block, and
// the five codes still read their dialect.
func TestPtDialectCodes_ConfigLanguageCodeIsNotRead(t *testing.T) {
	f := loadPtDialectCodeFixture(t)
	idMap := ptPhonemeIDMap(f)
	plain := newCodeTestVoice(t, &VoiceConfig{
		NumLanguages: 1,
		PhonemeType:  PhonemeTypeMultilingual,
		PhonemeIDMap: idMap,
	}, nil)
	for _, c := range ptDialectCodes {
		config := &VoiceConfig{
			NumLanguages: 1,
			PhonemeType:  PhonemeTypeMultilingual,
			Language:     &LanguageConfig{Code: c.code},
			PhonemeIDMap: idMap,
		}
		v := newCodeTestVoice(t, config, slog.New(slog.NewTextHandler(&bytes.Buffer{}, nil)))
		for _, tc := range f.TestCases {
			for _, ex := range tc.Examples {
				req, _, err := v.prepareSynthesisRequest(ex.Word, defaultSynthesisOptions())
				if err != nil {
					t.Fatalf("config %s %q: %v", c.code, ex.Word, err)
				}
				want, _, err := plain.prepareSynthesisRequest(ex.Word, defaultSynthesisOptions())
				if err != nil {
					t.Fatalf("no language block %q: %v", ex.Word, err)
				}
				if !reflect.DeepEqual(req.PhonemeIDs, want.PhonemeIDs) {
					t.Errorf("config %s on %q: %v, want %v (as with no language block)",
						c.code, ex.Word, req.PhonemeIDs, want.PhonemeIDs)
				}
			}
		}
		checkPtCodesThroughRequest(t, v, f, 0)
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
// any code a phonemizer reads, sends language ID 0 and warns once per Voice
// (a code no phonemizer reads is an error: TestLanguageCode_NoMapUnknownCode).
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
	for _, code := range []string{"sv", "fr"} {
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
	if !strings.Contains(buf.String(), "sv") {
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

// TestLanguageCode_NoMapUnknownCode: on a model without a language_id_map (an
// empty map is none), a code no phonemizer of the Go runtime reads stops the
// text path with one "piper-plus: language_id: unknown-language-code" line
// before phonemizing or inference, whatever the phoneme_type
// (docs/spec/cli-flag-contract.toml [language_resolution]
// no_map_unknown_text_code), with no warning. Synthesize and the SSML path
// refuse it before any segment; the HTTP server answers 400.
func TestLanguageCode_NoMapUnknownCode(t *testing.T) {
	idMap := map[string][]int64{"_": {0}, "^": {1}, "$": {2}, " ": {3}, "o": {4}, "l": {5}, "a": {6}, "ˈ": {7}}
	inference := InferenceConfig{NoiseScale: 0.4, LengthScale: 1.0, NoiseW: 0.5}
	for name, config := range map[string]*VoiceConfig{
		"no-map":     {NumLanguages: 1, Language: &LanguageConfig{Code: "es"}, PhonemeIDMap: idMap, Inference: inference},
		"no-map-two": {NumLanguages: 2, Language: &LanguageConfig{Code: "es"}, PhonemeIDMap: idMap, Inference: inference},
		"empty-map":  {NumLanguages: 1, LanguageIDMap: map[string]int64{}, Language: &LanguageConfig{Code: "es"}, PhonemeIDMap: idMap, Inference: inference},
	} {
		var buf bytes.Buffer
		v := newCodeTestVoice(t, config, slog.New(slog.NewTextHandler(&buf, nil)))
		for _, code := range []string{"xx", "de", "ja-en"} {
			so := defaultSynthesisOptions()
			so.Language = code
			_, _, err := v.prepareSynthesisRequest("hola", so)
			if !errors.Is(err, ErrUnsupportedLang) ||
				!strings.HasPrefix(err.Error(), "piper-plus: language_id: unknown-language-code (\""+code+"\"") {
				t.Errorf("%s: %q: prepareSynthesisRequest = %v; want unknown-language-code", name, code, err)
			}
			for _, text := range []string{"hola", "<speak>hola</speak>"} {
				if _, err := v.Synthesize(context.Background(), text, WithLanguage(code)); !errors.Is(err, ErrUnsupportedLang) {
					t.Errorf("%s: %q: Synthesize(%q) = %v; want unknown-language-code", name, code, text, err)
				}
			}
		}
		if strings.Contains(buf.String(), "level=WARN") {
			t.Errorf("%s: warned for a refused code:\n%s", name, buf.String())
		}

		s := NewServer(v, slog.New(slog.NewTextHandler(&bytes.Buffer{}, nil)))
		req := httptest.NewRequest(http.MethodPost, "/synthesize", strings.NewReader(`{"text":"hola","language":"xx"}`))
		req.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		s.Handler().ServeHTTP(w, req)
		if w.Code != http.StatusBadRequest || !strings.Contains(w.Body.String(), "unknown-language-code") {
			t.Errorf("%s: HTTP language xx: status %d body %s; want 400 unknown-language-code", name, w.Code, w.Body.String())
		}
		// GET takes the code as ?lang= and goes through the same check.
		w = httptest.NewRecorder()
		s.Handler().ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/synthesize?text=hola&lang=xx", nil))
		if w.Code != http.StatusBadRequest || !strings.Contains(w.Body.String(), "unknown-language-code") {
			t.Errorf("%s: HTTP GET ?lang=xx: status %d body %s; want 400 unknown-language-code", name, w.Code, w.Body.String())
		}
	}
}

// TestHandler_Synthesize_UnknownLanguage: the HTTP server answers a code the
// model does not take with 400, not 500.
func TestHandler_Synthesize_UnknownLanguage(t *testing.T) {
	config := &VoiceConfig{
		NumLanguages:  2,
		LanguageIDMap: map[string]int64{"en": 0, "pt": 1},
		PhonemeIDMap:  map[string][]int64{"_": {0}, "^": {1}, "$": {2}},
		// The LoadConfig defaults; a zero length_scale is rejected (#1084).
		Inference: InferenceConfig{NoiseScale: 0.4, LengthScale: 1.0, NoiseW: 0.5},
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

// TestLanguageCode_WarningsGoToVoiceLogger: the warnings of the language
// code path go to the Voice's logger, so a logger that drops warnings (the
// CLI's --quiet) drops them: the warning for a code given to a model without
// a language_id_map and the one for no code on a multilingual model. An
// unmapped code is still an error.
func TestLanguageCode_WarningsGoToVoiceLogger(t *testing.T) {
	noMap := &VoiceConfig{
		NumLanguages: 1,
		PhonemeIDMap: map[string][]int64{"_": {0}, "^": {1}, "$": {2}, " ": {3}, "o": {4}, "l": {5}, "a": {6}, "ˈ": {7}},
	}
	multi := &VoiceConfig{
		NumLanguages:  2,
		LanguageIDMap: map[string]int64{"es": 0, "pt": 1},
		PhonemeIDMap:  noMap.PhonemeIDMap,
	}

	type voiceCase struct {
		name      string
		code      string
		v, qv     *Voice
		shown     *bytes.Buffer
		quietSeen *bytes.Buffer
	}
	// The voices are built first: building the default languages' phonemizers
	// of the model without a map (#1442) logs that no CMU / pinyin dictionary
	// was given, to the slog default, before any language code is read.
	var cases []voiceCase
	for _, tc := range []struct {
		name   string
		config *VoiceConfig
		code   string
	}{
		{"code on a model without a map", noMap, "es"},
		{"no code on a multilingual model", multi, ""},
	} {
		shown, quiet := &bytes.Buffer{}, &bytes.Buffer{}
		cases = append(cases, voiceCase{
			name:  tc.name,
			code:  tc.code,
			v:     newCodeTestVoice(t, tc.config, slog.New(slog.NewTextHandler(shown, nil))),
			qv:    newCodeTestVoice(t, tc.config, slog.New(slog.NewTextHandler(quiet, &slog.HandlerOptions{Level: slog.LevelError + 1}))),
			shown: shown, quietSeen: quiet,
		})
	}

	// Without the slog default: a warning written there would not be seen.
	defaultBuf := &bytes.Buffer{}
	savedDefault := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(defaultBuf, nil)))
	t.Cleanup(func() { slog.SetDefault(savedDefault) })

	for _, tc := range cases {
		so := defaultSynthesisOptions()
		so.Language = tc.code
		if _, _, err := tc.v.prepareSynthesisRequest("hola", so); err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if !strings.Contains(tc.shown.String(), "level=WARN") {
			t.Errorf("%s: the warning is not on the Voice logger:\n%s", tc.name, tc.shown.String())
		}
		if _, _, err := tc.qv.prepareSynthesisRequest("hola", so); err != nil {
			t.Fatalf("%s (quiet): %v", tc.name, err)
		}
		if tc.quietSeen.Len() != 0 {
			t.Errorf("%s: a logger that drops warnings wrote:\n%s", tc.name, tc.quietSeen.String())
		}
	}
	if defaultBuf.Len() != 0 {
		t.Errorf("warnings went to the slog default, past the Voice logger:\n%s", defaultBuf.String())
	}

	// An error is not a warning: a logger that drops everything does not hide it.
	var quiet bytes.Buffer
	qv := newCodeTestVoice(t, multi,
		slog.New(slog.NewTextHandler(&quiet, &slog.HandlerOptions{Level: slog.LevelError + 1})))
	so := defaultSynthesisOptions()
	so.Language = "de"
	if _, _, err := qv.prepareSynthesisRequest("hola", so); !errors.Is(err, ErrUnsupportedLang) {
		t.Errorf("unmapped code with a quiet logger: got %v, want ErrUnsupportedLang", err)
	}
}

// TestLanguageCode_EmptyIsUnspecified: WithLanguage("") is no language: the
// same request as no option (automatic detection on a multilingual model),
// no error, and no warning on a model without a language_id_map.
func TestLanguageCode_EmptyIsUnspecified(t *testing.T) {
	idMap := map[string][]int64{"_": {0}, "^": {1}, "$": {2}, " ": {3}, "o": {4}, "l": {5}, "a": {6}, "ˈ": {7}}
	for _, config := range []*VoiceConfig{
		{NumLanguages: 2, LanguageIDMap: map[string]int64{"es": 0, "pt": 1}, PhonemeIDMap: idMap},
		{NumLanguages: 1, Language: &LanguageConfig{Code: "es"}, PhonemeIDMap: idMap},
	} {
		var buf bytes.Buffer
		v := newCodeTestVoice(t, config, slog.New(slog.NewTextHandler(&buf, nil)))
		want, _, err := v.prepareSynthesisRequest("hola", defaultSynthesisOptions())
		if err != nil {
			t.Fatal(err)
		}
		before := strings.Count(buf.String(), "level=WARN")

		so := defaultSynthesisOptions()
		WithLanguage("")(&so)
		got, _, err := v.prepareSynthesisRequest("hola", so)
		if err != nil {
			t.Fatalf("WithLanguage(\"\"): %v", err)
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("WithLanguage(\"\") request %+v, want the request of no option %+v", got, want)
		}
		if after := strings.Count(buf.String(), "level=WARN"); after != 2*before {
			t.Errorf("WithLanguage(\"\") warned differently from no option:\n%s", buf.String())
		}
		if strings.Contains(buf.String(), "language_id_map") {
			t.Errorf("WithLanguage(\"\") warned as a code:\n%s", buf.String())
		}
	}
}

// TestLanguageCode_CombinedCodes: the library takes one language code. A
// combination such as "es-pt" or "es-pt-PT" is one code that is not in
// language_id_map, so it is ErrUnsupportedLang even when every part is in
// the map.
func TestLanguageCode_CombinedCodes(t *testing.T) {
	config := &VoiceConfig{
		NumLanguages:  2,
		LanguageIDMap: map[string]int64{"es": 0, "pt": 1},
		PhonemeIDMap:  map[string][]int64{"_": {0}, "^": {1}, "$": {2}, " ": {3}, "a": {4}},
	}
	v := newCodeTestVoice(t, config, nil)
	for _, code := range []string{"es-pt", "es-de", "es-pt-PT", "pt-PT-es"} {
		so := defaultSynthesisOptions()
		so.Language = code
		if _, _, err := v.prepareSynthesisRequest("a", so); !errors.Is(err, ErrUnsupportedLang) {
			t.Errorf("%q: got %v, want ErrUnsupportedLang", code, err)
		}
	}
}

// TestHandler_Synthesize_EmptyLanguage: the HTTP server reads "language": ""
// (POST) and ?lang= (GET) as no language: neither is a 400 nor the warning for
// a code given to a model without a language_id_map.
func TestHandler_Synthesize_EmptyLanguage(t *testing.T) {
	r := httptest.NewRequest(http.MethodGet, "/synthesize?text=hola&lang=", nil)
	req, err := parseSynthesizeQuery(r)
	if err != nil {
		t.Fatal(err)
	}
	if req.Language != "" {
		t.Errorf("?lang= read as %q", req.Language)
	}
	so := defaultSynthesisOptions()
	for _, fn := range synthesizeOptions(req) {
		fn(&so)
	}
	if so.Language != "" {
		t.Errorf("?lang= sent language %q", so.Language)
	}

	var post synthesizeRequest
	if err := json.Unmarshal([]byte(`{"text":"hola","language":""}`), &post); err != nil {
		t.Fatal(err)
	}
	so = defaultSynthesisOptions()
	for _, fn := range synthesizeOptions(post) {
		fn(&so)
	}
	if so.Language != "" {
		t.Errorf(`"language": "" sent language %q`, so.Language)
	}
}
