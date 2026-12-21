package piperplus

// Text input on a multilingual model: the phoneme IDs and the
// prosody_features rows (A1/A2/A3 per ID) the Go runtime feeds the model
// match the training side. The expected values are
// tests/fixtures/g2p/text_prosody_cases.json, made by
// scripts/regenerate_text_prosody_fixture.py from piper_plus_g2p
// (MultilingualPhonemizer.phonemize_with_prosody, laid out as
// prepare_multilingual_dataset wrote the training data).
//
// The rows are built by prepareSynthesisRequest, the function Synthesize and
// SynthesizeStreaming run before inference, with the dictionaries LoadVoice
// loads. Japanese needs libopenjtalk: its cases run in
// text_prosody_parity_openjtalk_test.go (build tag openjtalk).

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"sync"
	"testing"
)

type textProsodyFixture struct {
	Configs map[string]json.RawMessage `json:"configs"`
	Cases   []textProsodyCase          `json:"cases"`
}

type textProsodyCase struct {
	Config          string      `json:"config"`
	Language        string      `json:"language"`
	Text            string      `json:"text"`
	Note            string      `json:"note"`
	Phonemes        []string    `json:"phonemes"`
	PhonemeProsody  []*[3]int64 `json:"phoneme_prosody"`
	PhonemeIDs      []int64     `json:"phoneme_ids"`
	ProsodyFeatures [][3]int64  `json:"prosody_features"`
}

func (c textProsodyCase) name() string {
	return c.Config + "/" + c.Language + "/" + c.Text
}

func textProsodyRepoRoot(t *testing.T) string {
	t.Helper()
	_, thisFile, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("cannot resolve caller path")
	}
	// src/go/piperplus/text_prosody_parity_test.go -> three levels up
	return filepath.Clean(filepath.Join(filepath.Dir(thisFile), "..", "..", ".."))
}

func loadTextProsodyFixture(t *testing.T) *textProsodyFixture {
	t.Helper()
	var f textProsodyFixture
	readInlineRepoJSON(t, "tests/fixtures/g2p/text_prosody_cases.json", &f)
	if len(f.Cases) == 0 || len(f.Configs) == 0 {
		t.Fatal("text_prosody_cases.json has no cases or configs")
	}
	return &f
}

// textProsodyVoice loads a fixture config as LoadVoice loads a model's
// .onnx.json and builds its phonemizer with the dictionaries LoadVoice
// loads (the checked-in data of piper-plus-g2p; OpenJTalk from
// OPENJTALK_DICTIONARY_PATH). There is no ONNX session.
func textProsodyVoice(t *testing.T, raw json.RawMessage) *Voice {
	t.Helper()
	path := filepath.Join(t.TempDir(), "model.onnx.json")
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	config, err := LoadConfig(path)
	if err != nil {
		t.Fatal(err)
	}
	logger := slog.New(slog.NewTextHandler(io.Discard, nil))
	dictDir := filepath.Join(textProsodyRepoRoot(t), "src", "rust", "piper-plus-g2p", "data")
	dicts := loadDictionaries(dictDir, dictionaryLanguages(config), logger)
	if len(dicts.cmuDict) == 0 || len(dicts.pinyinSingle) == 0 || len(dicts.pinyinPhrase) == 0 {
		t.Fatalf("dictionaries not loaded from %s", dictDir)
	}
	ph, err := createPhonemizer(config, dicts)
	if err != nil {
		t.Fatal(err)
	}
	return &Voice{config: config, phonemizer: ph, logger: logger}
}

// runTextProsodyCases compares the request of each case's text with the
// fixture. One Voice per config, shared by the cases.
func runTextProsodyCases(t *testing.T, f *textProsodyFixture, cases []textProsodyCase) {
	t.Helper()
	voices := map[string]*Voice{}
	var mu sync.Mutex
	voice := func(t *testing.T, name string) *Voice {
		mu.Lock()
		defer mu.Unlock()
		if v, ok := voices[name]; ok {
			return v
		}
		raw, ok := f.Configs[name]
		if !ok {
			t.Fatalf("config %q is not in the fixture", name)
		}
		v := textProsodyVoice(t, raw)
		voices[name] = v
		return v
	}
	for _, c := range cases {
		t.Run(c.name(), func(t *testing.T) {
			v := voice(t, c.Config)
			so := defaultSynthesisOptions()
			so.Language = c.Language
			req, _, err := v.prepareSynthesisRequest(c.Text, so)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(req.PhonemeIDs, c.PhonemeIDs) {
				t.Errorf("PhonemeIDs =\n  %v\ntraining side\n  %v\n(phonemes %q)", req.PhonemeIDs, c.PhonemeIDs, c.Phonemes)
			}
			if len(req.ProsodyFeatures) != len(req.PhonemeIDs) {
				t.Errorf("%d prosody rows for %d phoneme IDs", len(req.ProsodyFeatures), len(req.PhonemeIDs))
			}
			if !reflect.DeepEqual(req.ProsodyFeatures, c.ProsodyFeatures) {
				t.Errorf("ProsodyFeatures differ from the training side:\n%s",
					diffProsodyRows(req.PhonemeIDs, req.ProsodyFeatures, c.PhonemeIDs, c.ProsodyFeatures))
			}
		})
	}
}

// diffProsodyRows lists the rows that differ, with their IDs.
func diffProsodyRows(gotIDs []int64, got [][3]int64, wantIDs []int64, want [][3]int64) string {
	at := func(ids []int64, rows [][3]int64, i int) string {
		if i >= len(rows) || i >= len(ids) {
			return "(none)"
		}
		return fmt.Sprintf("id %d %v", ids[i], rows[i])
	}
	var b strings.Builder
	for i := 0; i < max(len(got), len(want)); i++ {
		if g, w := at(gotIDs, got, i), at(wantIDs, want, i); g != w {
			fmt.Fprintf(&b, "  row %d: %s, training side %s\n", i, g, w)
		}
	}
	return b.String()
}

// TestTextProsodyMatchesTrainingSide runs every case but Japanese, which
// needs libopenjtalk (TestTextProsodyMatchesTrainingSideJapanese).
func TestTextProsodyMatchesTrainingSide(t *testing.T) {
	f := loadTextProsodyFixture(t)
	var cases []textProsodyCase
	for _, c := range f.Cases {
		if c.Language != "ja" {
			cases = append(cases, c)
		}
	}
	if len(cases) == 0 {
		t.Fatal("fixture has no non-Japanese cases")
	}
	runTextProsodyCases(t, f, cases)
}

// TestSynthesizeFromIDs_ProsodyLength: prosody_features given with the IDs
// must have one row per ID, as in the Python runtime
// (PiperVoice.synthesize_ids_to_raw), Rust piper-core
// (synthesize_phoneme_silence) and the JSONL input of every runtime. No rows
// (nil) is accepted: the model then gets zeros. The check runs before
// inference, so this Voice needs no ONNX session.
func TestSynthesizeFromIDs_ProsodyLength(t *testing.T) {
	v := &Voice{config: &VoiceConfig{}}
	cases := map[string]*SynthesisRequest{
		"fewer rows":   {PhonemeIDs: []int64{1, 0, 10, 0, 2}, ProsodyFeatures: make([][3]int64, 4)},
		"more rows":    {PhonemeIDs: []int64{1, 0, 10, 0, 2}, ProsodyFeatures: make([][3]int64, 6)},
		"empty rows":   {PhonemeIDs: []int64{1, 0, 10, 0, 2}, ProsodyFeatures: [][3]int64{}},
		"with silence": {PhonemeIDs: []int64{1, 0, 10, 0, 2}, ProsodyFeatures: make([][3]int64, 2), PhonemeSilence: map[string]float64{"a": 0.1}},
	}
	for name, req := range cases {
		t.Run(name, func(t *testing.T) {
			_, err := v.SynthesizeFromIDs(context.Background(), req)
			var perr *ProsodyFeaturesError
			if !errors.As(err, &perr) || perr.Code != ProsodyErrWrongShapeTimeDim {
				t.Fatalf("err = %v, want a ProsodyFeaturesError %q", err, ProsodyErrWrongShapeTimeDim)
			}
			want := fmt.Sprintf("piper-plus: prosody_features: wrong-shape-time-dim (%d rows for %d phoneme_ids)",
				len(req.ProsodyFeatures), len(req.PhonemeIDs))
			if err.Error() != want {
				t.Errorf("err = %q, want %q", err.Error(), want)
			}
		})
	}
}

// TestSynthesisRequestValidate_ProsodyLength: Validate, which the engine runs
// before inference, accepts no rows and one row per ID.
func TestSynthesisRequestValidate_ProsodyLength(t *testing.T) {
	ok := []*SynthesisRequest{
		{PhonemeIDs: []int64{1, 0, 2}},
		{PhonemeIDs: []int64{1, 0, 2}, ProsodyFeatures: make([][3]int64, 3)},
	}
	for _, req := range ok {
		if err := req.Validate(); err != nil {
			t.Errorf("Validate(%d rows for %d IDs) = %v", len(req.ProsodyFeatures), len(req.PhonemeIDs), err)
		}
	}
	bad := &SynthesisRequest{PhonemeIDs: []int64{1, 0, 2}, ProsodyFeatures: make([][3]int64, 2)}
	var perr *ProsodyFeaturesError
	if err := bad.Validate(); !errors.As(err, &perr) || perr.Code != ProsodyErrWrongShapeTimeDim {
		t.Errorf("Validate(2 rows for 3 IDs) = %v, want %q", err, ProsodyErrWrongShapeTimeDim)
	}
}
