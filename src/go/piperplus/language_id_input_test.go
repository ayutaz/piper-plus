package piperplus

// A numeric language ID given at an entry point (a JSONL language_id),
// docs/spec/cli-flag-contract.toml [language_resolution]: a model with a
// language_id_map takes 0..N-1 (N = num_languages, or the size of the map
// when that is larger) and refuses any other ID, as does a model with
// num_languages N > 1 and no map; a model with neither drops the ID (lid 0)
// with one warning per Voice. The engine does not clamp:
// SynthesizeFromIDs feeds LanguageID as it is (checked with the fixture
// models in onnx_io_kinds_integration_test.go).

import (
	"bytes"
	"errors"
	"log/slog"
	"strings"
	"testing"
)

func TestCheckLanguageID(t *testing.T) {
	withMap := &VoiceConfig{NumLanguages: 2, LanguageIDMap: map[string]int64{"ja": 0, "en": 1}}
	// LoadConfig reads an absent num_languages as 1: the map's size counts.
	mapNoCount := &VoiceConfig{NumLanguages: 1, LanguageIDMap: map[string]int64{"ja": 0, "en": 1, "zh": 2}}
	noMap := &VoiceConfig{NumLanguages: 1}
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
