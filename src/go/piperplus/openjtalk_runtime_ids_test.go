//go:build openjtalk

package piperplus

// End to end with libopenjtalk: for a single-language openjtalk model, the Go
// runtime writes the phoneme IDs the Python runtime writes
// (PiperVoice.phonemize -> phonemes_to_ids) and the prosody
// piper_train.preprocess writes. The expected values are
// tests/fixtures/g2p/ja_openjtalk_runtime_ids.json, made by
// scripts/regenerate_ja_openjtalk_runtime_ids.py. openjtalk_layout_test.go
// checks the framing with golden tokens; this test also covers the G2P
// (the C port of the pyopenjtalk-plus accent rules) on real text.

import (
	"os"
	"reflect"
	"testing"
)

type jaRuntimeIDsFixture struct {
	Cases []struct {
		Text      string `json:"text"`
		Sentences []struct {
			Text       string     `json:"text"`
			PhonemeIDs []int64    `json:"phoneme_ids"`
			Prosody    [][3]int64 `json:"prosody"`
		} `json:"sentences"`
	} `json:"cases"`
}

func TestOpenJTalkRuntimeIDsMatchPython(t *testing.T) {
	dictPath := os.Getenv("OPENJTALK_DICTIONARY_PATH")
	if dictPath == "" {
		// GitHub Actions sets CI=true; there the dictionary must be provided.
		if os.Getenv("CI") != "" {
			t.Fatal("OPENJTALK_DICTIONARY_PATH is not set")
		}
		t.Skip("OPENJTALK_DICTIONARY_PATH is not set")
	}

	var golden legacyGolden
	readInlineRepoJSON(t, "tests/fixtures/preprocess/legacy_paths_golden.json", &golden)
	var fixture jaRuntimeIDsFixture
	readInlineRepoJSON(t, "tests/fixtures/g2p/ja_openjtalk_runtime_ids.json", &fixture)
	if len(fixture.Cases) == 0 {
		t.Fatal("fixture has no cases")
	}

	config := &VoiceConfig{
		PhonemeType:  PhonemeTypeOpenJTalk,
		NumLanguages: 1,
		PhonemeIDMap: golden.Cases.JA.Config.PhonemeIDMap,
	}
	ph, err := createPhonemizer(config, &dictData{openjtalkDictDir: dictPath})
	if err != nil {
		t.Fatal(err)
	}
	v := &Voice{config: config, phonemizer: ph}

	for _, c := range fixture.Cases {
		t.Run(c.Text, func(t *testing.T) {
			// SynthesizeStreaming splits as PiperVoice.phonemize does.
			sentences := SplitSentences(c.Text)
			if len(sentences) != len(c.Sentences) {
				t.Fatalf("SplitSentences = %q, Python has %d sentences", sentences, len(c.Sentences))
			}
			for i, want := range c.Sentences {
				if sentences[i] != want.Text {
					t.Errorf("sentence %d = %q, Python %q", i, sentences[i], want.Text)
					continue
				}
				req, _, err := v.prepareSynthesisRequest(want.Text, defaultSynthesisOptions())
				if err != nil {
					t.Fatal(err)
				}
				if !reflect.DeepEqual(req.PhonemeIDs, want.PhonemeIDs) {
					t.Errorf("%q PhonemeIDs =\n  %v\nPython\n  %v", want.Text, req.PhonemeIDs, want.PhonemeIDs)
				}
				if !reflect.DeepEqual(req.ProsodyFeatures, want.Prosody) {
					t.Errorf("%q ProsodyFeatures =\n  %v\nPython\n  %v", want.Text, req.ProsodyFeatures, want.Prosody)
				}
			}
		})
	}
}
