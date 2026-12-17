package piperplus

// Cases: tests/fixtures/phoneme_input/inline_cases.json (Issue #1087), the
// [[ phonemes ]] rules shared by the runtimes. Canonical behaviour: C#
// InlinePhonemeParser, RawPhonemeParser and InlinePhonemeAssembler.

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/ayutaz/piper-plus/src/go/phonemize"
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
	readInlineRepoJSON(t, "tests/fixtures/phoneme_input/inline_cases.json", &f)
	if len(f.ParseCases) == 0 || len(f.TokenCases) == 0 || len(f.AssemblyCases) == 0 {
		t.Fatal("inline_cases.json has no cases")
	}
	return &f
}

func TestInlinePhonemeContract_Parse(t *testing.T) {
	f := loadInlineFixture(t)
	for _, c := range f.ParseCases {
		t.Run(c.Name, func(t *testing.T) {
			got := phonemize.ParseInlinePhonemes(c.Input)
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
			got := rawPhonemesToIDs(c.Phonemes, idMap)
			if len(got) == 0 && len(c.IDs) == 0 {
				return
			}
			if !reflect.DeepEqual(got, c.IDs) {
				t.Errorf("rawPhonemesToIDs(%q) = %v, want %v", c.Phonemes, got, c.IDs)
			}
		})
	}
}

// inlineFixtureG2P returns the fixture's text_phonemes the way the real
// G2P of the layout does: Japanese (openjtalk) wraps the phonemes in "^" and
// its EOS token, MultilingualPhonemizer returns them bare with EOSToken set.
func inlineFixtureG2P(t *testing.T, f *inlineFixture, layout string) func(string) (*phonemize.PhonemizeResult, error) {
	t.Helper()
	var table map[string]struct {
		Tokens []string `json:"tokens"`
		EOS    string   `json:"eos"`
	}
	if err := json.Unmarshal(f.TextPhonemes[layout], &table); err != nil {
		t.Fatalf("text_phonemes[%q]: %v", layout, err)
	}
	return func(text string) (*phonemize.PhonemizeResult, error) {
		entry, ok := table[strings.TrimSpace(text)]
		if !ok {
			return nil, fmt.Errorf("stub G2P has no entry for %q", text)
		}
		var tokens []string
		var prosody []*phonemize.ProsodyInfo
		if layout == "openjtalk" {
			tokens = append(tokens, "^")
			prosody = append(prosody, nil)
		}
		for _, tok := range entry.Tokens {
			tokens = append(tokens, tok)
			prosody = append(prosody, &phonemize.ProsodyInfo{A1: 1, A2: 2, A3: 3})
		}
		if layout == "openjtalk" {
			tokens = append(tokens, phonemize.RegisterToken(entry.EOS))
			prosody = append(prosody, nil)
		}
		return &phonemize.PhonemizeResult{Tokens: tokens, Prosody: prosody, EOSToken: entry.EOS}, nil
	}
}

func inlineLayoutOf(t *testing.T, name string) inlineLayout {
	t.Helper()
	switch name {
	case "openjtalk":
		return inlineLayoutOpenJTalk
	case "multilingual":
		return inlineLayoutPadded
	}
	t.Fatalf("unknown layout %q", name)
	return inlineLayoutPadded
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
			ids, prosody, err := assembleInlinePhonemeIDs(
				phonemize.ParseInlinePhonemes(c.Input), inlineFixtureG2P(t, f, c.Layout), idMap, inlineLayoutOf(t, c.Layout))
			if err != nil {
				t.Fatalf("assembleInlinePhonemeIDs(%q): %v", c.Input, err)
			}
			if !reflect.DeepEqual(ids, c.IDs) {
				t.Errorf("assembleInlinePhonemeIDs(%q) = %v, want %v", c.Input, ids, c.IDs)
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
	ids, prosody, err := assembleInlinePhonemeIDs(
		phonemize.ParseInlinePhonemes("ka [[ o i ]] ka"), inlineFixtureG2P(t, f, "openjtalk"), idMap, inlineLayoutOpenJTalk)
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
	_, _, err := assembleInlinePhonemeIDs(
		phonemize.ParseInlinePhonemes("unknown [[ o ]]"), inlineFixtureG2P(t, f, "openjtalk"),
		f.PhonemeIDMaps["ja"], inlineLayoutOpenJTalk)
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
	g2p := func(string) (*phonemize.PhonemizeResult, error) {
		return &phonemize.PhonemizeResult{Tokens: []string{"k", "a"}, EOSToken: "?!"}, nil
	}
	ids, _, err := assembleInlinePhonemeIDs(phonemize.ParseInlinePhonemes("[[ o ]] ka?!"), g2p, idMap, inlineLayoutPadded)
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
	before := phonemize.DynamicPUACount()
	rawPhonemesToIDs("zzq qq", map[string][]int64{"q": {1}})
	if after := phonemize.DynamicPUACount(); after != before {
		t.Errorf("dynamic PUA count %d -> %d", before, after)
	}
}

func TestInlinePhonemeSpans(t *testing.T) {
	text := "a [[ b . c ]] d [[ e ]]"
	got := inlinePhonemeSpans(text)
	if len(got) != 2 {
		t.Fatalf("inlinePhonemeSpans(%q) = %v", text, got)
	}
	if text[got[0][0]:got[0][1]] != "[[ b . c ]]" || text[got[1][0]:got[1][1]] != "[[ e ]]" {
		t.Errorf("spans %v cover %q and %q", got, text[got[0][0]:got[0][1]], text[got[1][0]:got[1][1]])
	}
	if inlinePhonemeSpans("a [[ b") != nil {
		t.Error("an unclosed [[ has no span")
	}
}

// readInlineRepoJSON decodes a repository file, found by walking up from the
// package directory.
func readInlineRepoJSON(t *testing.T, rel string, v any) {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	for {
		data, err := os.ReadFile(filepath.Join(dir, filepath.FromSlash(rel)))
		if err == nil {
			if err := json.Unmarshal(data, v); err != nil {
				t.Fatalf("%s: %v", rel, err)
			}
			return
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatalf("%s not found above the package directory", rel)
		}
		dir = parent
	}
}

// TestFixedPUATokens: the fixed PUA range read through phonemize.PUAToToken
// holds every pua.json token, so a [[ ]] token of pua.json is never split.
func TestFixedPUATokens(t *testing.T) {
	var table struct {
		Entries []struct {
			Token     string `json:"token"`
			Codepoint string `json:"codepoint"`
		} `json:"entries"`
	}
	readInlineRepoJSON(t, "src/python/g2p/piper_plus_g2p/data/pua.json", &table)
	if len(table.Entries) == 0 {
		t.Fatal("pua.json has no entries")
	}
	for _, e := range table.Entries {
		var want rune
		if _, err := fmt.Sscanf(e.Codepoint, "0x%X", &want); err != nil {
			t.Fatalf("%q: codepoint %q: %v", e.Token, e.Codepoint, err)
		}
		if got, ok := fixedPUA[e.Token]; !ok || got != want {
			t.Errorf("fixedPUA[%q] = U+%04X (%v), want U+%04X", e.Token, got, ok, want)
		}
	}
	if len(fixedPUA) != len(table.Entries) {
		t.Errorf("fixedPUA has %d tokens, pua.json %d", len(fixedPUA), len(table.Entries))
	}
}
