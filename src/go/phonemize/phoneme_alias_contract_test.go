package phonemize

// Alias keys of phoneme_id_map, encoded as the training side does
// (docs/spec/phoneme-alias-contract.toml [encoding]).
//
// A newly trained model's phoneme_id_map has alias keys (" " -> "#",
// ", . ! ; : —" -> "_", "ã" -> "ɐ̃", "ʝ" -> "j", "ɥ" -> "y") that point at the
// same IDs as their canonical keys. An alias key is read like any other key,
// and a token whose ID is PAD gets no extra PAD after it, so a comma becomes
// two PADs in a row. tests/fixtures/phoneme_aliases/cases.json gives the map
// (with the alias keys) and token_cases (tokens -> the IDs the training side
// wrote, BOS/EOS included). The IDs here are built by the module's public
// entry points: PostProcessMultilingualIDs, and TokensToIDs + PostProcessIDs.

import (
	"reflect"
	"testing"
)

const phonemeAliasFixture = "tests/fixtures/phoneme_aliases/cases.json"

type phonemeAliasDoc struct {
	PhonemeIDAliases map[string]string  `json:"phoneme_id_aliases"`
	PhonemeIDMap     map[string][]int64 `json:"phoneme_id_map"`
	TokenCases       []struct {
		Name       string   `json:"name"`
		Tokens     []string `json:"tokens"`
		PhonemeIDs []int64  `json:"phoneme_ids"`
	} `json:"token_cases"`
}

func loadPhonemeAliasFixture(t *testing.T) phonemeAliasDoc {
	t.Helper()
	var doc phonemeAliasDoc
	readRepoJSON(t, phonemeAliasFixture, &doc)
	if len(doc.PhonemeIDMap) == 0 || len(doc.TokenCases) == 0 || len(doc.PhonemeIDAliases) == 0 {
		t.Fatalf("%s has no phoneme_id_map, phoneme_id_aliases or token_cases", phonemeAliasFixture)
	}
	return doc
}

// The fixture's map must really carry the alias keys, or the cases below
// would not exercise them.
func TestPhonemeAliasFixture_MapHasAliasKeys(t *testing.T) {
	doc := loadPhonemeAliasFixture(t)
	for alias, canonical := range doc.PhonemeIDAliases {
		got, ok := doc.PhonemeIDMap[alias]
		if !ok {
			t.Errorf("alias %q is not a key of phoneme_id_map", alias)
			continue
		}
		if want := doc.PhonemeIDMap[canonical]; !reflect.DeepEqual(got, want) {
			t.Errorf("alias %q -> %v, canonical %q -> %v", alias, got, canonical, want)
		}
	}
}

func TestPhonemeAliasTokenCases_PostProcessMultilingualIDs(t *testing.T) {
	doc := loadPhonemeAliasFixture(t)
	for _, c := range doc.TokenCases {
		t.Run(c.Name, func(t *testing.T) {
			result := &PhonemizeResult{
				Tokens:   append([]string(nil), c.Tokens...),
				EOSToken: "$",
			}
			ids, prosody := PostProcessMultilingualIDs(result, doc.PhonemeIDMap)
			if !reflect.DeepEqual(ids, c.PhonemeIDs) {
				t.Errorf("tokens %q: ids =\n  %v\ntraining side\n  %v", c.Tokens, ids, c.PhonemeIDs)
			}
			if len(prosody) != len(ids) {
				t.Errorf("%d prosody entries for %d ids", len(prosody), len(ids))
			}
		})
	}
}

func TestPhonemeAliasTokenCases_TokensToIDsPostProcessIDs(t *testing.T) {
	doc := loadPhonemeAliasFixture(t)
	for _, c := range doc.TokenCases {
		t.Run(c.Name, func(t *testing.T) {
			raw := TokensToIDs(c.Tokens, doc.PhonemeIDMap)
			ids, _ := PostProcessIDs(raw, nil, doc.PhonemeIDMap, "$")
			if !reflect.DeepEqual(ids, c.PhonemeIDs) {
				t.Errorf("tokens %q: ids =\n  %v\ntraining side\n  %v", c.Tokens, ids, c.PhonemeIDs)
			}
		})
	}
}
