package phonemize

// Phoneme tokens -> phoneme IDs, as the training side wrote them (Issue #1066).
//
// The fixture tests/fixtures/g2p/encode_training_layout.json gives phoneme
// tokens (BOS/EOS stripped, as MultilingualPhonemizer returns them) and the
// IDs _post_process_ids (src/python/piper_train/tools/prepare_multilingual_dataset.py)
// wrote for them: BOS, PAD, (id, PAD)..., EOS, with no extra PAD after an id
// that is itself PAD, and a token missing from the map dropped with no PAD.
// Multi-character tokens (N_n, tone2, aʊ, ...) go through the PUA mapping
// (RegisterToken) before the map is read.
//
// The IDs here are built by PostProcessMultilingualIDs, the function this
// module offers to turn a PhonemizeResult into the IDs fed to the model. The
// EOS is the result's EOSToken, which the fixture's "eos" gives ("$", or "?"
// for a Japanese question). Every case of the fixture is compared, whatever
// its language.

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

const encodeTrainingLayoutFixture = "tests/fixtures/g2p/encode_training_layout.json"

type encodeTrainingLayoutDoc struct {
	PhonemeIDMap string                     `json:"phoneme_id_map"`
	Cases        []encodeTrainingLayoutCase `json:"cases"`
}

type encodeTrainingLayoutCase struct {
	Name        string   `json:"name"`
	Language    string   `json:"language"`
	Text        *string  `json:"text"`
	Tokens      []string `json:"tokens"`
	EOS         string   `json:"eos"`
	ExpectedIDs []int64  `json:"expected_ids"`
}

// readEncodeLayoutRepoJSON reads rel (relative to the repository root) from
// the first directory above the package directory that has it.
func readEncodeLayoutRepoJSON(t *testing.T, rel string, v any) {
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

func loadEncodeTrainingLayout(t *testing.T) (map[string][]int64, []encodeTrainingLayoutCase) {
	t.Helper()
	var doc encodeTrainingLayoutDoc
	readEncodeLayoutRepoJSON(t, encodeTrainingLayoutFixture, &doc)
	if doc.PhonemeIDMap == "" || len(doc.Cases) == 0 {
		t.Fatalf("%s has no phoneme_id_map or no cases", encodeTrainingLayoutFixture)
	}
	var config struct {
		PhonemeIDMap map[string][]int64 `json:"phoneme_id_map"`
	}
	readEncodeLayoutRepoJSON(t, doc.PhonemeIDMap, &config)
	if len(config.PhonemeIDMap) == 0 {
		t.Fatalf("%s has no phoneme_id_map", doc.PhonemeIDMap)
	}
	return config.PhonemeIDMap, doc.Cases
}

func TestEncodeTrainingLayout_PostProcessMultilingualIDs(t *testing.T) {
	idMap, cases := loadEncodeTrainingLayout(t)
	compared := 0
	for _, c := range cases {
		t.Run(c.Name, func(t *testing.T) {
			if c.EOS == "" {
				t.Fatalf("case %s has no eos", c.Name)
			}
			if len(c.ExpectedIDs) == 0 {
				t.Fatalf("case %s has no expected_ids", c.Name)
			}
			result := &PhonemizeResult{
				Tokens:   append([]string(nil), c.Tokens...),
				EOSToken: c.EOS,
			}
			ids, prosody := PostProcessMultilingualIDs(result, idMap)
			if !reflect.DeepEqual(ids, c.ExpectedIDs) {
				t.Errorf("%s (%s): ids =\n  %v\ntraining side\n  %v\n(tokens %q, eos %q)",
					c.Name, c.Language, ids, c.ExpectedIDs, c.Tokens, c.EOS)
			}
			if len(prosody) != len(ids) {
				t.Errorf("%s: %d prosody entries for %d ids", c.Name, len(prosody), len(ids))
			}
			compared++
		})
	}
	if compared != len(cases) {
		t.Errorf("compared %d cases, the fixture has %d", compared, len(cases))
	}
}
