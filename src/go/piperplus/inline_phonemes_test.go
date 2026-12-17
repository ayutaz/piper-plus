package piperplus

// [[ phonemes ]] in Synthesize / SynthesizeStream / serve input (Issue #1087).
// The ID rules are tested against tests/fixtures/phoneme_input/inline_cases.json
// in inline_phonemes_contract_test.go; these tests check the wiring.

import (
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/ayutaz/piper-plus/src/go/phonemize"
)

// inlineStubPhonemizer reads "ka" and "ka?" as k a. ja wraps them like the
// Japanese phonemizer ("^", phonemes, EOS token); otherwise they are bare,
// as MultilingualPhonemizer returns them.
type inlineStubPhonemizer struct{ ja bool }

func (s inlineStubPhonemizer) PhonemizeWithProsody(text string) (*phonemize.PhonemizeResult, error) {
	eos := "$"
	switch strings.TrimSpace(text) {
	case "ka":
	case "ka?":
		eos = "?"
	default:
		return nil, fmt.Errorf("stub G2P cannot read %q", text)
	}
	p := &phonemize.ProsodyInfo{A1: 1, A2: 2, A3: 3}
	if s.ja {
		return &phonemize.PhonemizeResult{
			Tokens:   []string{"^", "k", "a", eos},
			Prosody:  []*phonemize.ProsodyInfo{nil, p, p, nil},
			EOSToken: eos,
		}, nil
	}
	return &phonemize.PhonemizeResult{
		Tokens:   []string{"k", "a"},
		Prosody:  []*phonemize.ProsodyInfo{p, p},
		EOSToken: eos,
	}, nil
}

func (s inlineStubPhonemizer) LanguageCode() string {
	if s.ja {
		return "ja"
	}
	return "en"
}

func newInlineTestVoice(multilingual bool) *Voice {
	config := &VoiceConfig{
		PhonemeType:  PhonemeTypeOpenJTalk,
		NumLanguages: 1,
		PhonemeIDMap: map[string][]int64{
			"_": {0}, "^": {1}, "$": {2}, "?": {3},
			"a": {7}, "i": {8}, "o": {11}, "k": {12},
			string(rune(0xE016)): {24}, // ?!
		},
	}
	if multilingual {
		config.PhonemeType = PhonemeTypeMultilingual
		config.NumLanguages = 2
		config.LanguageIDMap = map[string]int64{"ja": 0, "en": 1}
	}
	return &Voice{config: config, phonemizer: inlineStubPhonemizer{ja: !multilingual}}
}

func TestPrepareSynthesisRequest_InlinePhonemes(t *testing.T) {
	cases := []struct {
		name         string
		multilingual bool
		text         string
		want         []int64
	}{
		{"openjtalk_middle", false, "ka [[ o i ]] ka", []int64{1, 12, 7, 11, 8, 12, 7, 2}},
		{"openjtalk_user_eos", false, "ka [[ o ?! ]]", []int64{1, 12, 7, 11, 24}},
		{"openjtalk_text_question_last", false, "[[ o ]] ka?", []int64{1, 11, 12, 7, 3}},
		{"multilingual_middle", true, "ka [[ o i ]] ka", []int64{1, 0, 12, 0, 7, 0, 11, 0, 8, 0, 12, 0, 7, 0, 2}},
		{"multilingual_alone", true, "[[ o i ]]", []int64{1, 0, 11, 0, 8, 0, 2}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			v := newInlineTestVoice(c.multilingual)
			so := defaultSynthesisOptions()
			req, _, err := v.prepareSynthesisRequest(c.text, so)
			if err != nil {
				t.Fatalf("prepareSynthesisRequest(%q): %v", c.text, err)
			}
			if !reflect.DeepEqual(req.PhonemeIDs, c.want) {
				t.Errorf("PhonemeIDs = %v, want %v", req.PhonemeIDs, c.want)
			}
			if req.ProsodyFeatures != nil && len(req.ProsodyFeatures) != len(req.PhonemeIDs) {
				t.Errorf("%d prosody rows for %d ids", len(req.ProsodyFeatures), len(req.PhonemeIDs))
			}
		})
	}
}

// TestPrepareSynthesisRequest_InlinePhonemesProsody: [[ ]] phonemes carry
// zero prosody, text phonemes the G2P's.
func TestPrepareSynthesisRequest_InlinePhonemesProsody(t *testing.T) {
	v := newInlineTestVoice(false)
	req, _, err := v.prepareSynthesisRequest("ka [[ o ]]", defaultSynthesisOptions())
	if err != nil {
		t.Fatal(err)
	}
	want := [][3]int64{{0, 0, 0}, {1, 2, 3}, {1, 2, 3}, {0, 0, 0}, {0, 0, 0}}
	if !reflect.DeepEqual(req.ProsodyFeatures, want) {
		t.Errorf("ProsodyFeatures = %v, want %v (ids %v)", req.ProsodyFeatures, want, req.PhonemeIDs)
	}
}

// TestPrepareSynthesisRequest_NoInlinePhonemesUnchanged: text without
// [[ ]] takes the existing path.
func TestPrepareSynthesisRequest_NoInlinePhonemesUnchanged(t *testing.T) {
	for _, multilingual := range []bool{false, true} {
		v := newInlineTestVoice(multilingual)
		req, _, err := v.prepareSynthesisRequest("ka?", defaultSynthesisOptions())
		if err != nil {
			t.Fatal(err)
		}
		result, _ := v.phonemizer.PhonemizeWithProsody("ka?")
		var want []int64
		if multilingual {
			ids := phonemize.TokensToIDs(result.Tokens, v.config.PhonemeIDMap)
			want, _ = phonemize.PostProcessIDs(ids, result.Prosody, v.config.PhonemeIDMap, result.EOSToken)
		} else {
			want, _ = openJTalkPhonemeIDs(result, v.config.PhonemeIDMap)
		}
		if !reflect.DeepEqual(req.PhonemeIDs, want) {
			t.Errorf("multilingual=%v: PhonemeIDs = %v, want %v", multilingual, req.PhonemeIDs, want)
		}
	}
}

// TestSplitSentences_KeepsInlinePhonemesWhole: a terminator inside [[ ]]
// does not end a sentence; outside it still does.
func TestSplitSentences_KeepsInlinePhonemesWhole(t *testing.T) {
	cases := []struct {
		text string
		want []string
	}{
		{"[[ o ?! ]] ka. Next one.", []string{"[[ o ?! ]] ka.", "Next one."}},
		{"Say [[ h ə . l oʊ ]] now! Then go.", []string{"Say [[ h ə . l oʊ ]] now!", "Then go."}},
		{"[[ o ? ]]", []string{"[[ o ? ]]"}},
		// An unclosed [[ is text and is split as before.
		{"a [[ b. c", []string{"a [[ b.", "c"}},
	}
	for _, c := range cases {
		if got := SplitSentences(c.text); !reflect.DeepEqual(got, c.want) {
			t.Errorf("SplitSentences(%q) = %q, want %q", c.text, got, c.want)
		}
	}
}
