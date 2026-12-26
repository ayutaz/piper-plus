package piperplus

// Strategy C in SynthesizeStream is decided once, on the whole input, and
// applied to every sentence chunk (Issue #1421), as the canonical Python
// PiperVoice.synthesize_stream_raw does: a short sentence inside a long
// input gets no 300 ms padding, and a chunk does not depend on where its
// sentence sits in the input. Strategy A / B depend on each sentence's own
// phoneme IDs, so the request handed to inference must be the one the same
// sentence gets when streamed alone.
//
// The cases come from stream_cases in tests/fixtures/short_text/contract.json.
//
// These tests swap streamSentenceSynthesize, a package variable, so they
// must not call t.Parallel.

import (
	"context"
	"reflect"
	"strings"
	"testing"
	"unicode"

	"github.com/ayutaz/piper-plus/src/go/phonemize"
)

// lengthStubPhonemizer reads every non-space rune of the text as one "a",
// so the phoneme IDs of a sentence follow its length.
type lengthStubPhonemizer struct{}

func (lengthStubPhonemizer) PhonemizeWithProsody(text string) (*phonemize.PhonemizeResult, error) {
	var tokens []string
	for _, r := range text {
		if !unicode.IsSpace(r) {
			tokens = append(tokens, "a")
		}
	}
	return &phonemize.PhonemizeResult{
		Tokens:   tokens,
		Prosody:  make([]*phonemize.ProsodyInfo, len(tokens)),
		EOSToken: "$",
	}, nil
}

func (lengthStubPhonemizer) LanguageCode() string { return "en" }

const (
	stubInferenceSamples = 1000
	stubSampleRate       = 22050
	// testSentenceSilence keeps the crossfade out (it only runs with 0
	// sentence silence); its samples are taken off every chunk but the last.
	testSentenceSilence = 0.1
)

// recordInference replaces streamSentenceSynthesize with a stub that
// returns stubInferenceSamples of audio and records each request.
func recordInference(t *testing.T) *[]SynthesisRequest {
	t.Helper()
	var reqs []SynthesisRequest
	orig := streamSentenceSynthesize
	streamSentenceSynthesize = func(_ *Voice, _ context.Context, req *SynthesisRequest) (*SynthesisResult, error) {
		reqs = append(reqs, *req)
		audio := make([]int16, stubInferenceSamples)
		for i := range audio {
			audio[i] = 100
		}
		return &SynthesisResult{Audio: audio, SampleRate: stubSampleRate}, nil
	}
	t.Cleanup(func() { streamSentenceSynthesize = orig })
	return &reqs
}

type chunkLenSink struct{ lens []int }

func (s *chunkLenSink) WriteAudio(samples []int16, _ int) error {
	s.lens = append(s.lens, len(samples))
	return nil
}

func (s *chunkLenSink) Close() error { return nil }

// streamChunks streams text and returns, per chunk, its length without the
// sentence silence, and the requests passed to inference.
func streamChunks(t *testing.T, text string) ([]int, []SynthesisRequest) {
	t.Helper()
	reqs := recordInference(t)
	sink := &chunkLenSink{}
	v := &Voice{
		config: &VoiceConfig{
			PhonemeType:   PhonemeTypeMultilingual,
			NumLanguages:  2,
			LanguageIDMap: map[string]int64{"ja": 0, "en": 1},
			PhonemeIDMap:  map[string][]int64{"_": {0}, "^": {1}, "$": {2}, "a": {7}},
			// The scales a loaded config gets by default; SynthesizeStream
			// rejects a zero length_scale like Synthesize does.
			Inference: InferenceConfig{NoiseScale: 0.4, LengthScale: 1.0, NoiseW: 0.5},
		},
		phonemizer: lengthStubPhonemizer{},
	}
	err := v.SynthesizeStream(context.Background(), text, sink,
		WithLanguage("en"), WithSentenceSilence(testSentenceSilence))
	if err != nil {
		t.Fatalf("SynthesizeStream(%q): %v", text, err)
	}
	silence := int(testSentenceSilence * stubSampleRate)
	lens := make([]int, len(sink.lens))
	for i, n := range sink.lens {
		if i < len(sink.lens)-1 {
			n -= silence
		}
		lens[i] = n
	}
	return lens, *reqs
}

func wantChunkLen(strategyC bool) int {
	n := stubInferenceSamples
	if strategyC {
		n += 2 * (stubSampleRate * silencePadMs / 1000)
	}
	return n
}

func TestSynthesizeStream_StrategyCDecidedOnWholeInput(t *testing.T) {
	c := loadShortTextContract(t)
	if len(c.StreamCases) == 0 {
		t.Fatal("stream_cases is empty")
	}
	for _, tc := range c.StreamCases {
		t.Run(tc.Name, func(t *testing.T) {
			if got := SplitSentences(tc.Text); !reflect.DeepEqual(got, tc.Sentences) {
				t.Fatalf("SplitSentences(%q) = %q, want %q", tc.Text, got, tc.Sentences)
			}
			if len(tc.SentenceIsShort) != len(tc.Sentences) {
				t.Fatalf("fixture: %d sentence_is_short for %d sentences",
					len(tc.SentenceIsShort), len(tc.Sentences))
			}

			lens, reqs := streamChunks(t, tc.Text)
			if len(lens) != len(tc.Sentences) || len(reqs) != len(tc.Sentences) {
				t.Fatalf("SynthesizeStream(%q): %d chunks, %d inferences, want %d each",
					tc.Text, len(lens), len(reqs), len(tc.Sentences))
			}
			want := wantChunkLen(tc.StrategyC)
			for i, n := range lens {
				if n != want {
					t.Errorf("chunk %d (%q): %d samples, want %d (strategy_c=%v for the whole input %q)",
						i, tc.Sentences[i], n, want, tc.StrategyC, tc.Text)
				}
			}

			// Strategy A / B read each sentence's own request: it must be the
			// one the sentence gets when it is the whole input.
			for i, s := range tc.Sentences {
				aloneLens, aloneReqs := streamChunks(t, s)
				if len(aloneLens) != 1 || len(aloneReqs) != 1 {
					t.Fatalf("SynthesizeStream(%q) alone: %d chunks, %d inferences, want 1",
						s, len(aloneLens), len(aloneReqs))
				}
				if got, w := aloneLens[0], wantChunkLen(tc.SentenceIsShort[i]); got != w {
					t.Errorf("%q alone: %d samples, want %d (sentence_is_short=%v)",
						s, got, w, tc.SentenceIsShort[i])
				}
				if !reflect.DeepEqual(reqs[i], aloneReqs[0]) {
					t.Errorf("sentence %d (%q): request in the stream differs from the request alone:\n in stream: %+v\n alone:     %+v",
						i, s, reqs[i], aloneReqs[0])
				}
			}
		})
	}
}

// TestSynthesizeStream_StrategyCAfterControlCharsStripped: control
// characters are removed before the whole-input check, so they do not push
// a short input over the limit.
func TestSynthesizeStream_StrategyCAfterControlCharsStripped(t *testing.T) {
	text := "Hi." + strings.Repeat("\x01", 20) + " Yes."
	lens, _ := streamChunks(t, text)
	if len(lens) != 2 {
		t.Fatalf("%d chunks, want 2", len(lens))
	}
	for i, n := range lens {
		if want := wantChunkLen(true); n != want {
			t.Errorf("chunk %d: %d samples, want %d", i, n, want)
		}
	}
}
