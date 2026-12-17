package piperplus

// Plain text (no [[ ]]) on a single-language OpenJTalk model takes the
// training layout BOS, id..., EOS with no PAD, as Python
// PiperVoice.phonemes_to_ids and the Rust Japanese phonemizer write it
// (Issue #1068). The Japanese G2P already returns "^" ... EOS token, so the
// frame is not added a second time.

import (
	"fmt"
	"reflect"
	"testing"

	"github.com/ayutaz/piper-plus/src/go/phonemize"
)

// goldenPhonemizer returns the phonemes of
// tests/fixtures/preprocess/legacy_paths_golden.json the way the Go Japanese
// phonemizer does: "^", tokens (PUA-mapped), EOS token.
type goldenPhonemizer map[string]*phonemize.PhonemizeResult

func (g goldenPhonemizer) PhonemizeWithProsody(text string) (*phonemize.PhonemizeResult, error) {
	r, ok := g[text]
	if !ok {
		return nil, fmt.Errorf("golden phonemizer cannot read %q", text)
	}
	return r, nil
}

func (goldenPhonemizer) LanguageCode() string { return "ja" }

type legacyGoldenProsody struct {
	A1 int `json:"a1"`
	A2 int `json:"a2"`
	A3 int `json:"a3"`
}

type legacyGolden struct {
	Cases struct {
		JA struct {
			Config struct {
				PhonemeType  string             `json:"phoneme_type"`
				PhonemeIDMap map[string][]int64 `json:"phoneme_id_map"`
			} `json:"config"`
			Dataset []struct {
				Text            string                 `json:"text"`
				Phonemes        []string               `json:"phonemes"`
				PhonemeIDs      []int64                `json:"phoneme_ids"`
				ProsodyFeatures []*legacyGoldenProsody `json:"prosody_features"`
			} `json:"dataset"`
		} `json:"ja"`
	} `json:"cases"`
}

// TestPrepareSynthesisRequest_OpenJTalkTrainingLayout: the IDs of
// piper_train.preprocess (legacy_paths_golden.json), ending with "$" for a
// statement and with the question marker for a question, as
// src/python/tests/test_runtime_phoneme_ids_parity.py pins the Python
// runtime to. Prosody stays one row per ID.
func TestPrepareSynthesisRequest_OpenJTalkTrainingLayout(t *testing.T) {
	var g legacyGolden
	readInlineRepoJSON(t, "tests/fixtures/preprocess/legacy_paths_golden.json", &g)
	ja := g.Cases.JA
	if ja.Config.PhonemeType != "openjtalk" {
		t.Fatalf("golden phoneme_type = %q", ja.Config.PhonemeType)
	}
	eos := ja.Config.PhonemeIDMap["$"][0]

	stub := goldenPhonemizer{}
	type want struct {
		ids     []int64
		prosody [][3]int64
	}
	wants := map[string]want{}
	for _, row := range ja.Dataset {
		tokens := append([]string(nil), row.Phonemes...)
		prosody := make([]*phonemize.ProsodyInfo, len(row.ProsodyFeatures))
		wantProsody := make([][3]int64, len(row.ProsodyFeatures))
		for i, p := range row.ProsodyFeatures {
			if p != nil {
				prosody[i] = &phonemize.ProsodyInfo{A1: p.A1, A2: p.A2, A3: p.A3}
				wantProsody[i] = [3]int64{int64(p.A1), int64(p.A2), int64(p.A3)}
			}
		}
		wantIDs := append([]int64(nil), row.PhonemeIDs...)
		eosToken := tokens[len(tokens)-1]
		if eosToken != "?" {
			// A statement: the Go G2P ends with "$", which the
			// released openjtalk models were trained with (before #300).
			eosToken = "$"
			tokens = append(tokens, "$")
			prosody = append(prosody, nil)
			wantIDs = append(wantIDs, eos)
			wantProsody = append(wantProsody, [3]int64{})
		}
		stub[row.Text] = &phonemize.PhonemizeResult{Tokens: tokens, Prosody: prosody, EOSToken: eosToken}
		wants[row.Text] = want{wantIDs, wantProsody}
	}

	v := &Voice{
		config: &VoiceConfig{
			PhonemeType:  PhonemeTypeOpenJTalk,
			NumLanguages: 1,
			PhonemeIDMap: ja.Config.PhonemeIDMap,
		},
		phonemizer: stub,
	}
	for _, row := range ja.Dataset {
		t.Run(row.Text, func(t *testing.T) {
			req, _, err := v.prepareSynthesisRequest(row.Text, defaultSynthesisOptions())
			if err != nil {
				t.Fatal(err)
			}
			w := wants[row.Text]
			if !reflect.DeepEqual(req.PhonemeIDs, w.ids) {
				t.Errorf("PhonemeIDs =\n  %v\nwant\n  %v", req.PhonemeIDs, w.ids)
			}
			if !reflect.DeepEqual(req.ProsodyFeatures, w.prosody) {
				t.Errorf("ProsodyFeatures =\n  %v\nwant\n  %v", req.ProsodyFeatures, w.prosody)
			}
		})
	}
}

// TestPrepareSynthesisRequest_OpenJTalkEOS: the EOS is the G2P's sentence
// end marker when the map has it, otherwise "$" (Python phonemes_to_ids).
// A multilingual model keeps the padded layout.
func TestPrepareSynthesisRequest_OpenJTalkEOS(t *testing.T) {
	qe := string(rune(0xE016)) // ?!
	cases := []struct {
		name         string
		multilingual bool
		idMap        map[string][]int64
		tokens       []string
		eos          string
		want         []int64
	}{
		{"statement", false, nil, []string{"^", "k", "a", "$"}, "$", []int64{1, 12, 7, 2}},
		{"question", false, nil, []string{"^", "k", "a", "?"}, "?", []int64{1, 12, 7, 3}},
		{"emphatic_question", false, nil, []string{"^", "k", "a", qe}, "?!", []int64{1, 12, 7, 24}},
		{"marker_not_in_map", false, map[string][]int64{
			"_": {0}, "^": {1}, "$": {2}, "?": {3}, "a": {7}, "k": {12},
		}, []string{"^", "k", "a", qe}, "?!", []int64{1, 12, 7, 2}},
		{"pause_gets_no_pad", false, nil, []string{"^", "k", "_", "a", "$"}, "$", []int64{1, 12, 0, 7, 2}},
		{"multilingual_padded", true, nil, []string{"k", "a"}, "$", []int64{1, 0, 12, 0, 7, 0, 2}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			v := newInlineTestVoice(c.multilingual)
			if c.idMap != nil {
				v.config.PhonemeIDMap = c.idMap
			}
			prosody := make([]*phonemize.ProsodyInfo, len(c.tokens))
			v.phonemizer = goldenPhonemizer{"text": {Tokens: c.tokens, Prosody: prosody, EOSToken: c.eos}}
			req, _, err := v.prepareSynthesisRequest("text", defaultSynthesisOptions())
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(req.PhonemeIDs, c.want) {
				t.Errorf("PhonemeIDs = %v, want %v", req.PhonemeIDs, c.want)
			}
		})
	}
}
