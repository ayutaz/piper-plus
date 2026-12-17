package phonemize

// Cases: tests/fixtures/phoneme_input/inline_cases.json (Issue #1087), the
// [[ phonemes ]] rules shared by the runtimes. Canonical behaviour: C#
// InlinePhonemeParser, RawPhonemeParser and InlinePhonemeAssembler.

import (
	"encoding/json"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"testing"
)

type inlineFixture struct {
	PhonemeIDMaps map[string]map[string][]int64 `json:"phoneme_id_maps"`
	Layouts       map[string]struct {
		Map string `json:"map"`
	} `json:"layouts"`
	// Per layout; also holds a "_comment" string.
	TextPhonemes map[string]json.RawMessage `json:"text_phonemes"`
	ParseCases   []struct {
		Name     string `json:"name"`
		Input    string `json:"input"`
		Segments []struct {
			Phonemes bool   `json:"phonemes"`
			Text     string `json:"text"`
		} `json:"segments"`
	} `json:"parse_cases"`
	TokenCases []struct {
		Name     string  `json:"name"`
		Map      string  `json:"map"`
		Phonemes string  `json:"phonemes"`
		IDs      []int64 `json:"ids"`
	} `json:"token_cases"`
	AssemblyCases []struct {
		Name   string  `json:"name"`
		Layout string  `json:"layout"`
		Input  string  `json:"input"`
		IDs    []int64 `json:"ids"`
	} `json:"assembly_cases"`
}

func loadInlineFixture(t *testing.T) *inlineFixture {
	t.Helper()
	var f inlineFixture
	readRepoJSON(t, "tests/fixtures/phoneme_input/inline_cases.json", &f)
	if len(f.ParseCases) == 0 || len(f.TokenCases) == 0 || len(f.AssemblyCases) == 0 {
		t.Fatal("inline_cases.json has no cases")
	}
	return &f
}

func TestInlinePhonemeContract_Parse(t *testing.T) {
	f := loadInlineFixture(t)
	for _, c := range f.ParseCases {
		t.Run(c.Name, func(t *testing.T) {
			got := ParseInlinePhonemes(c.Input)
			if len(got) != len(c.Segments) {
				t.Fatalf("ParseInlinePhonemes(%q) = %+v, want %d segments", c.Input, got, len(c.Segments))
			}
			for i, want := range c.Segments {
				text := got[i].Text
				if got[i].IsPhoneme {
					text = got[i].Phonemes
				}
				if got[i].IsPhoneme != want.Phonemes || text != want.Text {
					t.Errorf("segment %d = %+v, want phonemes=%v text=%q", i, got[i], want.Phonemes, want.Text)
				}
			}
		})
	}
}

func TestInlinePhonemeContract_Tokens(t *testing.T) {
	f := loadInlineFixture(t)
	for _, c := range f.TokenCases {
		t.Run(c.Name, func(t *testing.T) {
			idMap, ok := f.PhonemeIDMaps[c.Map]
			if !ok {
				t.Fatalf("unknown map %q", c.Map)
			}
			got := RawPhonemesToIDs(c.Phonemes, idMap)
			if len(got) == 0 && len(c.IDs) == 0 {
				return
			}
			if !reflect.DeepEqual(got, c.IDs) {
				t.Errorf("RawPhonemesToIDs(%q) = %v, want %v", c.Phonemes, got, c.IDs)
			}
		})
	}
}

// inlineStubPhonemizer returns the fixture's text_phonemes the way the real
// G2P of the layout does: Japanese (openjtalk) wraps the phonemes in "^" and
// its EOS token, MultilingualPhonemizer returns them bare with EOSToken set.
func inlineStubPhonemizer(t *testing.T, f *inlineFixture, layout string) func(string) (*PhonemizeResult, error) {
	t.Helper()
	var table map[string]struct {
		Tokens []string `json:"tokens"`
		EOS    string   `json:"eos"`
	}
	if err := json.Unmarshal(f.TextPhonemes[layout], &table); err != nil {
		t.Fatalf("text_phonemes[%q]: %v", layout, err)
	}
	return func(text string) (*PhonemizeResult, error) {
		entry, ok := table[strings.TrimSpace(text)]
		if !ok {
			return nil, fmt.Errorf("stub G2P has no entry for %q", text)
		}
		var tokens []string
		var prosody []*ProsodyInfo
		if layout == "openjtalk" {
			tokens = append(tokens, "^")
			prosody = append(prosody, nil)
		}
		for _, tok := range entry.Tokens {
			tokens = append(tokens, tok)
			prosody = append(prosody, &ProsodyInfo{A1: 1, A2: 2, A3: 3})
		}
		if layout == "openjtalk" {
			tokens = append(tokens, RegisterToken(entry.EOS))
			prosody = append(prosody, nil)
		}
		return &PhonemizeResult{Tokens: tokens, Prosody: prosody, EOSToken: entry.EOS}, nil
	}
}

func inlineLayoutOf(t *testing.T, name string) InlineLayout {
	t.Helper()
	switch name {
	case "openjtalk":
		return InlineLayoutOpenJTalk
	case "multilingual":
		return InlineLayoutPadded
	}
	t.Fatalf("unknown layout %q", name)
	return InlineLayoutPadded
}

func TestInlinePhonemeContract_Assembly(t *testing.T) {
	f := loadInlineFixture(t)
	for _, c := range f.AssemblyCases {
		t.Run(c.Name, func(t *testing.T) {
			layout, ok := f.Layouts[c.Layout]
			if !ok {
				t.Fatalf("unknown layout %q", c.Layout)
			}
			idMap := f.PhonemeIDMaps[layout.Map]
			ids, prosody, err := AssembleInlinePhonemeIDs(
				ParseInlinePhonemes(c.Input), inlineStubPhonemizer(t, f, c.Layout), idMap, inlineLayoutOf(t, c.Layout))
			if err != nil {
				t.Fatalf("AssembleInlinePhonemeIDs(%q): %v", c.Input, err)
			}
			if !reflect.DeepEqual(ids, c.IDs) {
				t.Errorf("AssembleInlinePhonemeIDs(%q) = %v, want %v", c.Input, ids, c.IDs)
			}
			if len(prosody) != len(ids) {
				t.Errorf("prosody has %d entries for %d ids", len(prosody), len(ids))
			}
		})
	}
}

// TestAssembleInlinePhonemeIDs_Prosody: text phonemes keep the G2P's
// prosody; [[ ]] phonemes, BOS, EOS and PAD have none.
func TestAssembleInlinePhonemeIDs_Prosody(t *testing.T) {
	f := loadInlineFixture(t)
	idMap := f.PhonemeIDMaps["ja"]
	ids, prosody, err := AssembleInlinePhonemeIDs(
		ParseInlinePhonemes("ka [[ o i ]] ka"), inlineStubPhonemizer(t, f, "openjtalk"), idMap, InlineLayoutOpenJTalk)
	if err != nil {
		t.Fatal(err)
	}
	// 1 (^), 12 7 (ka), 11 8 ([[ o i ]]), 12 7 (ka), 2 ($)
	wantSet := []bool{false, true, true, false, false, true, true, false}
	if len(prosody) != len(wantSet) {
		t.Fatalf("ids %v prosody %v", ids, prosody)
	}
	for i, want := range wantSet {
		if (prosody[i] != nil) != want {
			t.Errorf("prosody[%d] (id %d) = %v, want set=%v", i, ids[i], prosody[i], want)
		}
	}
}

// TestAssembleInlinePhonemeIDs_PhonemizeError: a G2P error is returned.
func TestAssembleInlinePhonemeIDs_PhonemizeError(t *testing.T) {
	f := loadInlineFixture(t)
	_, _, err := AssembleInlinePhonemeIDs(
		ParseInlinePhonemes("unknown [[ o ]]"), inlineStubPhonemizer(t, f, "openjtalk"),
		f.PhonemeIDMaps["ja"], InlineLayoutOpenJTalk)
	if err == nil {
		t.Fatal("want the stub G2P error")
	}
}

// TestAssembleInlinePhonemeIDs_PaddedQuestionEOS: in the padded layout a
// Japanese "?!" question ends with "$" even when the map has the "?!" PUA
// symbol, as the plain-text path (PostProcessMultilingualIDs) and the
// training data do; "?!" itself is not a map key.
func TestAssembleInlinePhonemeIDs_PaddedQuestionEOS(t *testing.T) {
	idMap := map[string][]int64{
		"_": {0}, "^": {1}, "$": {2}, "?": {3}, "k": {13}, "a": {10}, "o": {12},
		string(rune(0xE016)): {24},
	}
	g2p := func(string) (*PhonemizeResult, error) {
		return &PhonemizeResult{Tokens: []string{"k", "a"}, EOSToken: "?!"}, nil
	}
	ids, _, err := AssembleInlinePhonemeIDs(ParseInlinePhonemes("[[ o ]] ka?!"), g2p, idMap, InlineLayoutPadded)
	if err != nil {
		t.Fatal(err)
	}
	want := []int64{1, 0, 12, 0, 13, 0, 10, 0, 2}
	if !slices.Equal(ids, want) {
		t.Errorf("ids = %v, want %v", ids, want)
	}
}

// TestRawPhonemesToIDs_NoDynamicPUA: an unknown multi-character token is
// split into codepoints, not given a dynamic PUA codepoint.
func TestRawPhonemesToIDs_NoDynamicPUA(t *testing.T) {
	before := DynamicPUACount()
	RawPhonemesToIDs("zzq qq", map[string][]int64{"q": {1}})
	if after := DynamicPUACount(); after != before {
		t.Errorf("dynamic PUA count %d -> %d", before, after)
	}
}

func TestInlinePhonemeSpans(t *testing.T) {
	text := "a [[ b . c ]] d [[ e ]]"
	got := InlinePhonemeSpans(text)
	if len(got) != 2 {
		t.Fatalf("InlinePhonemeSpans(%q) = %v", text, got)
	}
	if text[got[0][0]:got[0][1]] != "[[ b . c ]]" || text[got[1][0]:got[1][1]] != "[[ e ]]" {
		t.Errorf("spans %v cover %q and %q", got, text[got[0][0]:got[0][1]], text[got[1][0]:got[1][1]])
	}
	if InlinePhonemeSpans("a [[ b") != nil {
		t.Error("an unclosed [[ has no span")
	}
}
