package piperplus

// Phoneme tokens -> phoneme IDs on the text path, as the training side wrote
// them (Issue #1066).
//
// The fixture tests/fixtures/g2p/encode_training_layout.json gives phoneme
// tokens (BOS/EOS stripped, as MultilingualPhonemizer returns them) and the
// IDs _post_process_ids (src/python/piper_train/tools/prepare_multilingual_dataset.py)
// wrote for them: BOS, PAD, (id, PAD)..., EOS, with no extra PAD after an id
// that is itself PAD, and a token missing from the map dropped with no PAD.
// Multi-character tokens (N_n, tone2, aʊ, ...) go through the PUA mapping
// before the map is read.
//
// The IDs are built by prepareSynthesisRequest, the function Synthesize and
// SynthesizeStreaming run before inference, on the fixture's multilingual
// config loaded with LoadConfig. Its phonemizer is replaced with one that
// returns the fixture's tokens and EOS ("$", or "?" for a Japanese question),
// so that the encoder is compared without the G2P (and without libopenjtalk).
// Every case of the fixture is compared, whatever its language.

import (
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/ayutaz/piper-plus/src/go/phonemize"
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

// fixedTokensPhonemizer returns the same tokens and EOS for any text.
type fixedTokensPhonemizer struct {
	tokens []string
	eos    string
}

func (p *fixedTokensPhonemizer) PhonemizeWithProsody(string) (*phonemize.PhonemizeResult, error) {
	return &phonemize.PhonemizeResult{
		Tokens:   append([]string(nil), p.tokens...),
		Prosody:  make([]*phonemize.ProsodyInfo, len(p.tokens)),
		EOSToken: p.eos,
	}, nil
}

func (p *fixedTokensPhonemizer) LanguageCode() string { return "ja" }

// encodeLayoutRepoPath returns the path of rel (relative to the repository
// root) in the first directory above the package directory that has it.
func encodeLayoutRepoPath(t *testing.T, rel string) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	for {
		path := filepath.Join(dir, filepath.FromSlash(rel))
		if _, err := os.Stat(path); err == nil {
			return path
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatalf("%s not found above the package directory", rel)
		}
		dir = parent
	}
}

func TestEncodeTrainingLayout_PrepareSynthesisRequest(t *testing.T) {
	var doc encodeTrainingLayoutDoc
	readInlineRepoJSON(t, encodeTrainingLayoutFixture, &doc)
	if doc.PhonemeIDMap == "" || len(doc.Cases) == 0 {
		t.Fatalf("%s has no phoneme_id_map or no cases", encodeTrainingLayoutFixture)
	}
	config, err := LoadConfig(encodeLayoutRepoPath(t, doc.PhonemeIDMap))
	if err != nil {
		t.Fatal(err)
	}
	if !config.IsMultilingual() || len(config.PhonemeIDMap) == 0 {
		t.Fatalf("%s is not a multilingual config with a phoneme_id_map", doc.PhonemeIDMap)
	}

	compared := 0
	for _, c := range doc.Cases {
		t.Run(c.Name, func(t *testing.T) {
			if c.EOS == "" {
				t.Fatalf("case %s has no eos", c.Name)
			}
			if len(c.ExpectedIDs) == 0 {
				t.Fatalf("case %s has no expected_ids", c.Name)
			}
			v := &Voice{
				config:     config,
				phonemizer: &fixedTokensPhonemizer{tokens: c.Tokens, eos: c.EOS},
			}
			// The phonemizer ignores the text; it only has to be non-empty
			// and free of [[ ]].
			text := "text"
			if c.Text != nil && *c.Text != "" {
				text = *c.Text
			}
			req, _, err := v.prepareSynthesisRequest(text, defaultSynthesisOptions())
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(req.PhonemeIDs, c.ExpectedIDs) {
				t.Errorf("%s (%s): PhonemeIDs =\n  %v\ntraining side\n  %v\n(tokens %q, eos %q)",
					c.Name, c.Language, req.PhonemeIDs, c.ExpectedIDs, c.Tokens, c.EOS)
			}
			if len(req.ProsodyFeatures) != 0 && len(req.ProsodyFeatures) != len(req.PhonemeIDs) {
				t.Errorf("%s: %d prosody rows for %d phoneme IDs", c.Name, len(req.ProsodyFeatures), len(req.PhonemeIDs))
			}
			compared++
		})
	}
	if compared != len(doc.Cases) {
		t.Errorf("compared %d cases, the fixture has %d", compared, len(doc.Cases))
	}
}
