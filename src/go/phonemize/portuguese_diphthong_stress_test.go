package phonemize

import (
	"reflect"
	"testing"
)

// Stress (A2) placement on Portuguese diphthongs and hiatuses, through
// PhonemizeWithProsody (the entry the multilingual phonemizer calls).
//
// The words and expected values are the lists of the canonical test
// src/python/g2p/tests/test_portuguese_diphthong_stress.py, which come from
// Portuguese syllabification and stress rules:
//
//   - A falling diphthong (vowel + unstressed i/u, and the nasal ãe/ão/õe)
//     is one syllable whose nucleus is the first vowel: mais -> m a i s with
//     the stress on a, muito -> stress on u.
//   - iu/ui are falling too (partiu -> i, fui -> u); in caiu the i starts the
//     iu diphthong and is in hiatus with the a.
//   - i/u stay in hiatus when accented (país, saída, ruído), before nh
//     (rainha), before a nasal coda (ainda, ruim) and before an l/r/z coda
//     (Raul, cair, juiz).
//   - An acute or circumflex accent wins over a later tilde (órgão).
//   - Rising sequences (dia) are two syllables.
//
// The phoneme lists also pin that moving the stress mark does not change the
// phonemes.

type ptStressCase struct {
	word     string
	phonemes []string
	stress   int
}

var ptBRStressCases = []ptStressCase{
	// falling oral diphthongs, oxytone by the default rule
	{"mais", []string{"m", "a", "i", "s"}, 1},
	{"pai", []string{"p", "a", "i"}, 1},
	{"teu", []string{"t", "e", "u"}, 1},
	{"meu", []string{"m", "e", "u"}, 1},
	{"sei", []string{"s", "e", "i"}, 1},
	{"foi", []string{"f", "o", "i"}, 1},
	{"dois", []string{"d", "o", "i", "s"}, 1},
	{"fui", []string{"f", "u", "i"}, 1},
	{"viu", []string{"v", "i", "u"}, 1},
	{"azuis", []string{"a", "z", "u", "i", "s"}, 2},
	{"quais", []string{"k", "w", "a", "i", "s"}, 2},
	{"cantei", []string{"k", "ã", "t", "e", "i"}, 3},
	{"partiu", []string{"p", "a", "ʁ", "tʃ", "i", "u"}, 4},
	{"falou", []string{"f", "a", "l", "o"}, 3},
	// falling diphthong in the penultimate (paroxytone) syllable
	{"muito", []string{"m", "u", "i", "t", "u"}, 1},
	{"noite", []string{"n", "o", "i", "tʃ", "i"}, 1},
	{"coisa", []string{"k", "o", "i", "z", "a"}, 1},
	{"queijo", []string{"k", "e", "i", "ʒ", "u"}, 1},
	{"praia", []string{"p", "ʁ", "a", "i", "a"}, 2},
	{"saia", []string{"s", "a", "i", "a"}, 1},
	{"ideia", []string{"i", "d", "e", "i", "a"}, 2},
	{"Europa", []string{"e", "u", "ɾ", "o", "p", "a"}, 3},
	// accented first vowel of a falling diphthong
	{"céu", []string{"s", "ɛ", "u"}, 1},
	{"chapéu", []string{"ʃ", "a", "p", "ɛ", "u"}, 3},
	{"herói", []string{"e", "ɾ", "ɔ", "i"}, 2},
	// nasal diphthongs
	{"mãe", []string{"m", "ã", "i"}, 1},
	{"pão", []string{"p", "ã", "u"}, 1},
	{"põe", []string{"p", "õ", "i"}, 1},
	{"órgão", []string{"ɔ", "ʁ", "\u0261", "ã", "u"}, 0},
	// hiatus: accented i/u
	{"país", []string{"p", "a", "i", "s"}, 2},
	{"saída", []string{"s", "a", "i", "d", "a"}, 2},
	{"ruído", []string{"ʁ", "u", "i", "d", "u"}, 2},
	// hiatus without an accent mark
	{"caiu", []string{"k", "a", "i", "u"}, 2},
	{"rainha", []string{"ʁ", "a", "i", "ɲ", "a"}, 2},
	{"ainda", []string{"a", "ĩ", "d", "a"}, 1},
	{"ruim", []string{"ʁ", "u", "ĩ"}, 2},
	{"Raul", []string{"ʁ", "a", "u", "w"}, 2},
	{"cair", []string{"k", "a", "i", "ʁ"}, 2},
	{"juiz", []string{"ʒ", "u", "i", "z"}, 2},
	// rising sequence: two syllables
	{"dia", []string{"dʒ", "i", "a"}, 1},
}

var ptEUStressCases = []ptStressCase{
	{"mais", []string{"m", "a", "i", "ʃ"}, 1},
	{"teu", []string{"t", "e", "u"}, 1},
	{"noite", []string{"n", "o", "i", "t", "ɨ"}, 1},
	{"cantei", []string{"k", "ã", "t", "e", "i"}, 3},
	{"pão", []string{"p", "ã", "u"}, 1},
	{"país", []string{"p", "a", "i", "ʃ"}, 2},
}

func ptStressIndices(res *PhonemizeResult) []int {
	var out []int
	for i, p := range res.Prosody {
		if p != nil && p.A2 == 2 {
			out = append(out, i)
		}
	}
	return out
}

func runPtStressCases(t *testing.T, ph Phonemizer, cases []ptStressCase) {
	t.Helper()
	for _, tc := range cases {
		t.Run(tc.word, func(t *testing.T) {
			res, err := ph.PhonemizeWithProsody(tc.word)
			if err != nil {
				t.Fatal(err)
			}
			want := MapSequence(tc.phonemes)
			if !reflect.DeepEqual(res.Tokens, want) {
				t.Fatalf("tokens = %q, want %q", res.Tokens, want)
			}
			got := ptStressIndices(res)
			if !reflect.DeepEqual(got, []int{tc.stress}) {
				t.Errorf("A2=2 at %v, want [%d] (%q)", got, tc.stress, tc.phonemes[tc.stress])
			}
		})
	}
}

func TestPtStress_BRDiphthongs(t *testing.T) {
	runPtStressCases(t, NewPortuguesePhonemizer(), ptBRStressCases)
}

func TestPtStress_EUDiphthongs(t *testing.T) {
	runPtStressCases(t, NewEuropeanPortuguesePhonemizer(), ptEUStressCases)
}

func TestPtStress_PerWordInPhrase(t *testing.T) {
	res, err := NewPortuguesePhonemizer().PhonemizeWithProsody("Meu pai, mais muito.")
	if err != nil {
		t.Fatal(err)
	}
	want := MapSequence([]string{
		"m", "e", "u", " ",
		"p", "a", "i", ",", " ",
		"m", "a", "i", "s", " ",
		"m", "u", "i", "t", "u", ".",
	})
	if !reflect.DeepEqual(res.Tokens, want) {
		t.Fatalf("tokens = %q, want %q", res.Tokens, want)
	}
	if got := ptStressIndices(res); !reflect.DeepEqual(got, []int{1, 5, 10, 15}) {
		t.Errorf("A2=2 at %v, want [1 5 10 15]", got)
	}
}

// The default stress rule strips every final s, as the canonical
// word.rstrip("s") does: "casass" -> "casa" -> paroxytone.
func TestPtStressPos_StripsAllFinalS(t *testing.T) {
	if got := ptStressPos([]rune("casass")); got != 1 {
		t.Errorf("ptStressPos(\"casass\") = %d, want 1 (rstrip(\"s\") -> casa, paroxytone)", got)
	}
}
