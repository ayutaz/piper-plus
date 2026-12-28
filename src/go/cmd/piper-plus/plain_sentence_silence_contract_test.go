// Plain-text sentence silence contract test (#1080).
//
// Loads "plain_sentence_silence_cases" from tests/fixtures/ssml/contract.json.
// The canonical Python runtime ends each plain-text sentence with
// trunc(sentence_silence * sample_rate) samples, the product taken in
// binary64 (docs/spec/ssml-contract.toml [synthesis]
// plain_sentence_silence_samples / sentence_silence_float); the SSML path
// rounds half to even instead. Since #1503 Voice.Synthesize adds the
// silence after every plain-text sentence itself
// (piperplus/ssml_synthesis_contract_test.go
// TestPlainSentenceSilenceContract_Synthesize); the CLI adds the same
// count where the library does not: after the last chunk of --streaming
// (textTrailingSilence) and after a phoneme_ids entry, through
// withSentenceSilence in writeResult, which this test runs.
// --sentence-silence is a float64 flag, so no float32 value is involved.

package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/ayutaz/piper-plus/src/go/piperplus"
)

type plainSentenceSilenceCase struct {
	ID              string  `json:"id"`
	Text            string  `json:"text"`
	SampleRate      int     `json:"sample_rate"`
	SentenceSilence float64 `json:"sentence_silence"`
	SilenceSamples  int     `json:"silence_samples"`
}

func loadPlainSentenceSilenceCases(t *testing.T) []plainSentenceSilenceCase {
	t.Helper()
	path := filepath.Join("..", "..", "..", "..", "tests", "fixtures", "ssml", "contract.json")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read SSML contract fixture %s: %v", path, err)
	}
	var f struct {
		Synthesis struct {
			PlainSentenceSilenceSamples string `json:"plain_sentence_silence_samples"`
			SentenceSilenceFloat        string `json:"sentence_silence_float"`
		} `json:"synthesis"`
		Cases []plainSentenceSilenceCase `json:"plain_sentence_silence_cases"`
	}
	if err := json.Unmarshal(data, &f); err != nil {
		t.Fatalf("decode SSML contract fixture %s: %v", path, err)
	}
	if f.Synthesis.PlainSentenceSilenceSamples != "trunc(sentence_silence * sample_rate)" ||
		f.Synthesis.SentenceSilenceFloat != "binary64, f32 read as shortest decimal" {
		t.Fatalf("fixture synthesis = %+v, the Go CLI implements the rule this test knows", f.Synthesis)
	}
	if len(f.Cases) == 0 {
		t.Fatal(`fixture "plain_sentence_silence_cases" is empty`)
	}
	return f.Cases
}

func TestPlainSentenceSilenceContract(t *testing.T) {
	for _, tc := range loadPlainSentenceSilenceCases(t) {
		t.Run(tc.ID, func(t *testing.T) {
			// The value of the float64 --sentence-silence flag.
			saved := sentenceSilence
			t.Cleanup(func() { sentenceSilence = saved })
			parsed, err := strconv.ParseFloat(strconv.FormatFloat(tc.SentenceSilence, 'g', -1, 64), 64)
			if err != nil {
				t.Fatal(err)
			}
			sentenceSilence = parsed

			// A fake model's output: a marker of non-zero samples.
			marker := []int16{7, 7, 7, 7}
			result := &piperplus.SynthesisResult{
				Audio:      marker,
				SampleRate: tc.SampleRate,
				Duration:   time.Duration(len(marker)) * time.Second / time.Duration(tc.SampleRate),
			}
			seconds := textTrailingSilence(tc.Text)
			if seconds != tc.SentenceSilence {
				t.Fatalf("textTrailingSilence(%q) = %v, want --sentence-silence %v", tc.Text, seconds, tc.SentenceSilence)
			}
			got := writeResultSamples(t, result, seconds) - len(marker)
			if got != tc.SilenceSamples {
				t.Errorf("%v s at %d Hz: %d silence samples, want %d", tc.SentenceSilence, tc.SampleRate, got, tc.SilenceSamples)
			}
		})
	}
}
