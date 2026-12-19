package phonemize

// Portuguese BR / EU dialect parity (docs/spec/pt-dialect-contract.toml).
//
// Reads tests/fixtures/g2p/pt_dialect_parity.json, the tokens the canonical
// Python PortuguesePhonemizer gives for each word under BR and EU. Every
// runtime has the same test. The fixture spells the affricates tʃ / dʒ in
// IPA; this package holds them as one PUA codepoint, which the EU rules must
// still treat as a consonant (estilo, altitude).

import (
	"reflect"
	"testing"
)

type ptDialectFixture struct {
	TestCases []struct {
		Phenomenon string `json:"phenomenon"`
		Examples   []struct {
			Word string   `json:"word"`
			BR   []string `json:"br"`
			EU   []string `json:"eu"`
		} `json:"examples"`
	} `json:"test_cases"`
}

func checkPtDialect(t *testing.T, dialect string, p Phonemizer) {
	t.Helper()
	var f ptDialectFixture
	readRepoJSON(t, "tests/fixtures/g2p/pt_dialect_parity.json", &f)
	count := 0
	for _, tc := range f.TestCases {
		for _, ex := range tc.Examples {
			want := ex.BR
			if dialect == "eu" {
				want = ex.EU
			}
			res, err := p.PhonemizeWithProsody(ex.Word)
			if err != nil {
				t.Fatalf("%s %q: %v", dialect, ex.Word, err)
			}
			if got, w := res.Tokens, MapSequence(want); !reflect.DeepEqual(got, w) {
				t.Errorf("%s drift on %s / %q: got %q, want %q", dialect, tc.Phenomenon, ex.Word, got, w)
			}
			count++
		}
	}
	if count == 0 {
		t.Fatal("fixture has no examples")
	}
}

func TestPtDialectParity_BR(t *testing.T) {
	checkPtDialect(t, "br", NewPortuguesePhonemizer())
}

func TestPtDialectParity_EU(t *testing.T) {
	checkPtDialect(t, "eu", NewEuropeanPortuguesePhonemizer())
}
