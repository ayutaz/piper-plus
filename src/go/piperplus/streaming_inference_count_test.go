package piperplus

// SynthesizeStream runs one inference per sentence (Issue #1089).
//
// A stream that synthesized the whole text and then each sentence again
// (the C# bug in #1017) still writes correct audio, so only counting the
// inference calls catches it. The expected count comes from split_cases in
// tests/fixtures/text_splitter/contract.json, so the test follows the
// fixture when the splitter contract changes.
//
// These tests swap streamSentenceSynthesize, a package variable, so they
// must not call t.Parallel.

import (
	"context"
	"errors"
	"testing"

	"github.com/ayutaz/piper-plus/src/go/phonemize"
)

// countStubPhonemizer reads any text as "k a".
type countStubPhonemizer struct{}

func (countStubPhonemizer) PhonemizeWithProsody(string) (*phonemize.PhonemizeResult, error) {
	return &phonemize.PhonemizeResult{
		Tokens:   []string{"k", "a"},
		Prosody:  []*phonemize.ProsodyInfo{nil, nil},
		EOSToken: "$",
	}, nil
}

func (countStubPhonemizer) LanguageCode() string { return "en" }

func newCountTestVoice() *Voice {
	return &Voice{
		config: &VoiceConfig{
			PhonemeType:   PhonemeTypeMultilingual,
			NumLanguages:  2,
			LanguageIDMap: map[string]int64{"ja": 0, "en": 1},
			PhonemeIDMap: map[string][]int64{
				"_": {0}, "^": {1}, "$": {2}, "?": {3},
				"a": {7}, "h": {8}, "o": {11}, "k": {12}, "t": {13},
				string(rune(0xE016)): {24}, // ?!
			},
		},
		phonemizer: countStubPhonemizer{},
	}
}

// countingSink records writes and Close calls, and rejects a write after
// Close: Close is the stream's end mark and must come last, once.
type countingSink struct {
	writes int
	closes int
	err    error
}

func (s *countingSink) WriteAudio(samples []int16, sampleRate int) error {
	if s.closes > 0 && s.err == nil {
		s.err = errors.New("WriteAudio after Close")
	}
	s.writes++
	return nil
}

func (s *countingSink) Close() error {
	s.closes++
	return nil
}

// countInference replaces streamSentenceSynthesize with a stub that counts
// its calls and returns a short block of audio.
func countInference(t *testing.T) *int {
	t.Helper()
	calls := 0
	orig := streamSentenceSynthesize
	streamSentenceSynthesize = func(_ *Voice, _ context.Context, _ *SynthesisRequest) (*SynthesisResult, error) {
		calls++
		return &SynthesisResult{Audio: make([]int16, 400), SampleRate: 22050}, nil
	}
	t.Cleanup(func() { streamSentenceSynthesize = orig })
	return &calls
}

func TestSynthesizeStream_OneInferencePerSplitCaseSentence(t *testing.T) {
	contract := loadTextSplitterContract(t)
	if len(contract.SplitCases) == 0 {
		t.Fatal("split_cases is empty")
	}
	for _, tc := range contract.SplitCases {
		t.Run(tc.Input, func(t *testing.T) {
			calls := countInference(t)
			sink := &countingSink{}

			if err := newCountTestVoice().SynthesizeStream(context.Background(), tc.Input, sink); err != nil {
				t.Fatalf("SynthesizeStream(%q): %v", tc.Input, err)
			}

			if want := len(tc.Expected); *calls != want {
				t.Errorf("SynthesizeStream(%q) ran %d inferences, want %d (one per sentence of %q)",
					tc.Input, *calls, want, tc.Expected)
			}
			if sink.closes != 1 {
				t.Errorf("sink closed %d times, want 1", sink.closes)
			}
			if sink.err != nil {
				t.Error(sink.err)
			}
			if sink.writes == 0 {
				t.Error("no audio written")
			}
		})
	}
}

// TestSynthesizeStream_NoInferenceForEmptyText pins the other end: no
// sentence, no inference, and the sink is still closed once.
func TestSynthesizeStream_NoInferenceForEmptyText(t *testing.T) {
	calls := countInference(t)
	sink := &countingSink{}

	if err := newCountTestVoice().SynthesizeStream(context.Background(), "   ", sink); err != nil {
		t.Fatalf("SynthesizeStream: %v", err)
	}
	if *calls != 0 {
		t.Errorf("ran %d inferences for blank text, want 0", *calls)
	}
	if sink.closes != 1 {
		t.Errorf("sink closed %d times, want 1", sink.closes)
	}
	if sink.writes != 0 {
		t.Errorf("wrote %d chunks for blank text, want 0", sink.writes)
	}
}
