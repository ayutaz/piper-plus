package piperplus

// A numeric language ID given at an entry point (a JSONL language_id),
// docs/spec/cli-flag-contract.toml [language_resolution]: a model with a
// language_id_map takes the map's values (language_set; num_languages is not
// read) and refuses any other ID, a model with num_languages N > 1 and no map
// takes 0..N-1; a model with neither (an empty map is none) drops the ID
// (lid 0) with one warning per Voice. The engine does not clamp:
// SynthesizeFromIDs feeds LanguageID as it is (checked with the fixture
// models in onnx_io_kinds_integration_test.go).

import (
	"bytes"
	"context"
	"errors"
	"log/slog"
	"slices"
	"strings"
	"testing"
)

func TestCheckLanguageID(t *testing.T) {
	withMap := &VoiceConfig{NumLanguages: 2, LanguageIDMap: map[string]int64{"ja": 0, "en": 1}}
	// LoadConfig reads an absent num_languages as 1: the map's values count.
	mapNoCount := &VoiceConfig{NumLanguages: 1, LanguageIDMap: map[string]int64{"ja": 0, "en": 1, "zh": 2}}
	// A stale num_languages larger than the map is not read.
	mapStale := &VoiceConfig{NumLanguages: 3, LanguageIDMap: map[string]int64{"ja": 0, "en": 1}}
	// A sparse map (the producer writes num_languages = max(id) + 1).
	sparse := &VoiceConfig{NumLanguages: 3, LanguageIDMap: map[string]int64{"ja": 0, "en": 2}}
	emptyMap := &VoiceConfig{NumLanguages: 1, LanguageIDMap: map[string]int64{}}
	noMap := &VoiceConfig{NumLanguages: 1}
	noMapZero := &VoiceConfig{NumLanguages: 0}
	// No map, num_languages 2: 0..1 are sent, others are out-of-range.
	noMapTwo := &VoiceConfig{NumLanguages: 2}
	for _, tc := range []struct {
		name    string
		cfg     *VoiceConfig
		id      int64
		send    bool
		wantErr bool
	}{
		{"map/0", withMap, 0, true, false},
		{"map/1", withMap, 1, true, false},
		{"map/2", withMap, 2, false, true},
		{"map/4", withMap, 4, false, true},
		{"map/-1", withMap, -1, false, true},
		{"map-size/2", mapNoCount, 2, true, false},
		{"map-size/3", mapNoCount, 3, false, true},
		{"map-stale/1", mapStale, 1, true, false},
		{"map-stale/2", mapStale, 2, false, true},
		{"sparse/0", sparse, 0, true, false},
		{"sparse/1", sparse, 1, false, true},
		{"sparse/2", sparse, 2, true, false},
		{"empty-map/0", emptyMap, 0, false, false},
		{"empty-map/5", emptyMap, 5, false, false},
		{"no-map-zero/0", noMapZero, 0, false, false},
		{"no-map/0", noMap, 0, false, false},
		{"no-map/1", noMap, 1, false, false},
		{"no-map/4", noMap, 4, false, false},
		{"no-map/-1", noMap, -1, false, true},
		{"no-map-two/0", noMapTwo, 0, true, false},
		{"no-map-two/1", noMapTwo, 1, true, false},
		{"no-map-two/2", noMapTwo, 2, false, true},
		{"no-map-two/5", noMapTwo, 5, false, true},
		{"no-map-two/-1", noMapTwo, -1, false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			send, err := tc.cfg.CheckLanguageID(tc.id)
			if send != tc.send || (err != nil) != tc.wantErr {
				t.Fatalf("CheckLanguageID(%d) = %v, %v; want send %v, error %v", tc.id, send, err, tc.send, tc.wantErr)
			}
			if err == nil {
				return
			}
			var iderr *JSONLIDError
			if !errors.As(err, &iderr) || iderr.Field != "language_id" || iderr.Code != JSONLIDErrOutOfRange {
				t.Fatalf("error %#v, want a language_id out-of-range *JSONLIDError", err)
			}
			if !strings.HasPrefix(err.Error(), "piper-plus: language_id: out-of-range (") || strings.Contains(err.Error(), "\n") {
				t.Errorf("error %q is not one piper-plus: language_id: out-of-range line", err)
			}
		})
	}
	_, err := withMap.CheckLanguageID(4)
	if want := "piper-plus: language_id: out-of-range (4; the model takes 0 to 1)"; err == nil || err.Error() != want {
		t.Errorf("error = %v, want %q", err, want)
	}
	_, err = sparse.CheckLanguageID(1)
	if want := "piper-plus: language_id: out-of-range (1; the model takes 0, 2)"; err == nil || err.Error() != want {
		t.Errorf("sparse map: error = %v, want %q", err, want)
	}
	_, err = noMapTwo.CheckLanguageID(5)
	if want := "piper-plus: language_id: out-of-range (5; the model takes 0 to 1)"; err == nil || err.Error() != want {
		t.Errorf("no map, num_languages 2: error = %v, want %q", err, want)
	}
}

func TestResolveInputLanguageID(t *testing.T) {
	var buf bytes.Buffer
	logger := slog.New(slog.NewTextHandler(&buf, nil))

	withMap := &Voice{config: &VoiceConfig{NumLanguages: 2, LanguageIDMap: map[string]int64{"ja": 0, "en": 1}}, logger: logger}
	if id, err := withMap.ResolveInputLanguageID(1); err != nil || id != 1 {
		t.Errorf("map: ResolveInputLanguageID(1) = %d, %v; want 1", id, err)
	}
	if _, err := withMap.ResolveInputLanguageID(4); err == nil {
		t.Error("map: ResolveInputLanguageID(4) did not fail")
	}
	if strings.Contains(buf.String(), "level=WARN") {
		t.Errorf("map: warned:\n%s", buf.String())
	}

	noMap := &Voice{config: &VoiceConfig{NumLanguages: 1}, logger: logger}
	for _, in := range []int64{1, 4} {
		if id, err := noMap.ResolveInputLanguageID(in); err != nil || id != 0 {
			t.Errorf("no map: ResolveInputLanguageID(%d) = %d, %v; want 0", in, id, err)
		}
	}
	if n := strings.Count(buf.String(), "level=WARN"); n != 1 {
		t.Errorf("no map: got %d warnings, want 1:\n%s", n, buf.String())
	}
	if !strings.Contains(buf.String(), "language_id_map") || !strings.Contains(buf.String(), "language_id=1") {
		t.Errorf("no map: warning does not say language_id_map / language_id=1:\n%s", buf.String())
	}

	buf.Reset()
	noMapTwo := &Voice{config: &VoiceConfig{NumLanguages: 2}, logger: logger}
	if id, err := noMapTwo.ResolveInputLanguageID(1); err != nil || id != 1 {
		t.Errorf("no map, num_languages 2: ResolveInputLanguageID(1) = %d, %v; want 1", id, err)
	}
	if _, err := noMapTwo.ResolveInputLanguageID(5); err == nil {
		t.Error("no map, num_languages 2: ResolveInputLanguageID(5) did not fail")
	}
	if strings.Contains(buf.String(), "level=WARN") {
		t.Errorf("no map, num_languages 2: warned:\n%s", buf.String())
	}
}

// A JSONL phoneme_ids line's "language" (jsonl_language_code): with a map, the
// code's ID, and a code the map lacks is unknown-language-code; without one
// (an empty map is none), lid 0 with one warning per Voice, whatever the
// code (no phonemizer reads the line).
func TestResolveInputLanguageCode(t *testing.T) {
	var buf bytes.Buffer
	logger := slog.New(slog.NewTextHandler(&buf, nil))

	withMap := &Voice{config: &VoiceConfig{NumLanguages: 2, LanguageIDMap: map[string]int64{"ja": 0, "en": 1}}, logger: logger}
	if id, err := withMap.ResolveInputLanguageCode("en"); err != nil || id != 1 {
		t.Errorf("map: ResolveInputLanguageCode(en) = %d, %v; want 1", id, err)
	}
	for _, code := range []string{"xx", "ja-en", "pt-PT"} {
		_, err := withMap.ResolveInputLanguageCode(code)
		if !errors.Is(err, ErrUnsupportedLang) ||
			!strings.HasPrefix(err.Error(), "piper-plus: language_id: unknown-language-code (") {
			t.Errorf("map: ResolveInputLanguageCode(%q) = %v; want unknown-language-code", code, err)
		}
	}
	if strings.Contains(buf.String(), "level=WARN") {
		t.Errorf("map: warned:\n%s", buf.String())
	}

	for name, cfg := range map[string]*VoiceConfig{
		"no-map":    {NumLanguages: 1},
		"empty-map": {NumLanguages: 1, LanguageIDMap: map[string]int64{}},
	} {
		buf.Reset()
		v := &Voice{config: cfg, logger: logger}
		for _, code := range []string{"en", "xx"} {
			if id, err := v.ResolveInputLanguageCode(code); err != nil || id != 0 {
				t.Errorf("%s: ResolveInputLanguageCode(%q) = %d, %v; want 0, nil", name, code, id, err)
			}
		}
		if n := strings.Count(buf.String(), "level=WARN"); n != 1 || !strings.Contains(buf.String(), "language_id_map") {
			t.Errorf("%s: got %d warnings, want 1 naming language_id_map:\n%s", name, n, buf.String())
		}
	}
}

// The text path (no_map_unknown_text_code): on a model without a map a code
// no phonemizer reads is unknown-language-code; a code one reads has no ID
// and no error; with a map the map decides.
func TestResolveTextLanguageID(t *testing.T) {
	noMap := &VoiceConfig{NumLanguages: 1}
	for _, code := range []string{"xx", "de", "ja-en", "PT-pt"} {
		_, ok, err := noMap.ResolveTextLanguageID(code)
		if ok || !errors.Is(err, ErrUnsupportedLang) ||
			!strings.HasPrefix(err.Error(), "piper-plus: language_id: unknown-language-code (\""+code+"\"") ||
			strings.Contains(err.Error(), "\n") {
			t.Errorf("no map: ResolveTextLanguageID(%q) = _, %v, %v; want one unknown-language-code line", code, ok, err)
		}
	}
	for _, code := range []string{"", "ja", "en", "zh", "es", "fr", "pt", "pt-BR", "pt-br", "pt-PT", "pt-pt", "ko", "sv"} {
		if _, ok, err := noMap.ResolveTextLanguageID(code); ok || err != nil {
			t.Errorf("no map: ResolveTextLanguageID(%q) = _, %v, %v; want no ID, no error", code, ok, err)
		}
	}
	withMap := &VoiceConfig{LanguageIDMap: map[string]int64{"ja": 0, "en": 1}}
	if id, ok, err := withMap.ResolveTextLanguageID("en"); id != 1 || !ok || err != nil {
		t.Errorf("map: ResolveTextLanguageID(en) = %d, %v, %v; want 1, true, nil", id, ok, err)
	}
	if _, _, err := withMap.ResolveTextLanguageID("ko"); !errors.Is(err, ErrUnsupportedLang) {
		t.Errorf("map: ResolveTextLanguageID(ko) = %v; want unknown-language-code", err)
	}
}

// WithLanguageID on the text path (jsonl_text_line): the id is checked
// against the language set before phonemizing, fed as lid and, with a map,
// the text is read in the map's code for the id, winning over WithLanguage;
// without a map and with num_languages N > 1 the id is fed and the
// phonemizer is the run's; with N <= 1 one warning and no id.
func TestWithLanguageID_TextPath(t *testing.T) {
	idMap := map[string][]int64{"_": {0}, "^": {1}, "$": {2}, " ": {3}}
	next := int64(4)
	for _, r := range "abcdefghijklmnopqrstuvwxyzɐɑɒæɔəɛɪʊʌθðŋʃʒɾɹˈˌːçβɣʎɲ" {
		idMap[string(r)] = []int64{next}
		next++
	}
	newVoice := func(cfg *VoiceConfig, buf *bytes.Buffer) *Voice {
		cfg.PhonemeIDMap = idMap
		cfg.PhonemeType = PhonemeTypeMultilingual
		cfg.Inference = InferenceConfig{NoiseScale: 0.4, LengthScale: 1.0, NoiseW: 0.5}
		return newCodeTestVoice(t, cfg, slog.New(slog.NewTextHandler(buf, nil)))
	}
	request := func(v *Voice, lang string, id *int64) (*SynthesisRequest, error) {
		so := defaultSynthesisOptions()
		so.Language = lang
		so.LanguageID = id
		req, _, err := v.prepareSynthesisRequest("hola que tal", so)
		return req, err
	}
	id := func(n int64) *int64 { return &n }

	var buf bytes.Buffer
	v := newVoice(&VoiceConfig{LanguageIDMap: map[string]int64{"en": 0, "es": 1}}, &buf)
	es, err := request(v, "es", nil)
	if err != nil {
		t.Fatal(err)
	}
	en, err := request(v, "en", nil)
	if err != nil {
		t.Fatal(err)
	}
	if slices.Equal(es.PhonemeIDs, en.PhonemeIDs) {
		t.Fatal("en and es read the text the same way; the test text does not tell the G2P apart")
	}
	for _, lang := range []string{"", "en"} {
		req, err := request(v, lang, id(1))
		if err != nil {
			t.Fatalf("language %q, id 1: %v", lang, err)
		}
		if req.LanguageID != 1 || !slices.Equal(req.PhonemeIDs, es.PhonemeIDs) {
			t.Errorf("language %q, id 1: lid %d, phonemes es %v; want lid 1 read as es",
				lang, req.LanguageID, slices.Equal(req.PhonemeIDs, es.PhonemeIDs))
		}
	}
	for _, bad := range []int64{2, 5, -1} {
		_, err := request(v, "en", id(bad))
		var iderr *JSONLIDError
		if !errors.As(err, &iderr) || iderr.Code != JSONLIDErrOutOfRange {
			t.Errorf("id %d: %v, want language_id out-of-range", bad, err)
		}
		// Synthesize refuses it before any inference (the voice has no engine).
		if _, err := v.Synthesize(context.Background(), "hola", WithLanguageID(bad)); !errors.As(err, &iderr) {
			t.Errorf("Synthesize id %d: %v, want language_id out-of-range", bad, err)
		}
	}
	if strings.Contains(buf.String(), "level=WARN") {
		t.Errorf("map: warned:\n%s", buf.String())
	}

	// A sparse map takes its values only.
	sparse := newVoice(&VoiceConfig{NumLanguages: 3, LanguageIDMap: map[string]int64{"en": 0, "es": 2}}, &buf)
	if _, err := request(sparse, "", id(1)); err == nil {
		t.Error("sparse map, id 1: no error")
	}
	if req, err := request(sparse, "", id(2)); err != nil || req.LanguageID != 2 || !slices.Equal(req.PhonemeIDs, es.PhonemeIDs) {
		t.Errorf("sparse map, id 2: %v; want lid 2 read as es", err)
	}

	// No map, num_languages 2: fed, the run's phonemizer, no warning.
	buf.Reset()
	two := newVoice(&VoiceConfig{NumLanguages: 2, Language: &LanguageConfig{Code: "es"}}, &buf)
	if req, err := request(two, "", id(1)); err != nil || req.LanguageID != 1 {
		t.Errorf("no map, num_languages 2, id 1: %v; want lid 1", err)
	}
	if _, err := request(two, "", id(2)); err == nil {
		t.Error("no map, num_languages 2, id 2: no error")
	}
	if strings.Contains(buf.String(), "level=WARN") {
		t.Errorf("no map, num_languages 2: warned:\n%s", buf.String())
	}

	// No map, num_languages 1: one warning, no id.
	buf.Reset()
	one := newVoice(&VoiceConfig{NumLanguages: 1, Language: &LanguageConfig{Code: "es"}}, &buf)
	for _, n := range []int64{1, 4} {
		if req, err := request(one, "", id(n)); err != nil || req.LanguageID != 0 {
			t.Errorf("no map, id %d: %v; want lid 0", n, err)
		}
	}
	if n := strings.Count(buf.String(), "level=WARN"); n != 1 || !strings.Contains(buf.String(), "language_id=1") {
		t.Errorf("no map: got %d warnings, want 1 naming language_id=1:\n%s", n, buf.String())
	}
}
