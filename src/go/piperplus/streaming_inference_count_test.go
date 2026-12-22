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
	"fmt"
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

// streamCountSink records writes and Close calls, and rejects a write after
// Close: Close is the stream's end mark and must come last, once.
type streamCountSink struct {
	writes int
	closes int
	rates  []int
	err    error
}

func (s *streamCountSink) WriteAudio(samples []int16, sampleRate int) error {
	if s.closes > 0 && s.err == nil {
		s.err = errors.New("WriteAudio after Close")
	}
	s.writes++
	s.rates = append(s.rates, sampleRate)
	return nil
}

func (s *streamCountSink) Close() error {
	s.closes++
	return nil
}

// countInference replaces streamSentenceSynthesize with a stub that counts
// its calls and returns a short block of audio at the voice's sample rate
// (22050 Hz when the config leaves it unset).
func countInference(t *testing.T) *int {
	t.Helper()
	calls := 0
	orig := streamSentenceSynthesize
	streamSentenceSynthesize = func(v *Voice, _ context.Context, _ *SynthesisRequest) (*SynthesisResult, error) {
		calls++
		rate := v.config.Audio.SampleRate
		if rate == 0 {
			rate = 22050
		}
		return &SynthesisResult{Audio: make([]int16, 400), SampleRate: rate}, nil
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
			sink := &streamCountSink{}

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
			if len(tc.Expected) > 0 && sink.writes == 0 {
				t.Error("no audio written")
			}
		})
	}
}

// TestSynthesizeStream_NoInferenceForEmptyText pins the other end: no
// sentence, no inference, and the sink is still closed once.
func TestSynthesizeStream_NoInferenceForEmptyText(t *testing.T) {
	calls := countInference(t)
	sink := &streamCountSink{}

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

// TestSynthesizeStream_SinkGetsModelSampleRate checks that every chunk,
// including the last one flushed after the loop, reaches the sink with the
// model's sample rate. The flush used to pass a fixed 22050.
func TestSynthesizeStream_SinkGetsModelSampleRate(t *testing.T) {
	for _, text := range []string{"Hello.", "Hello. World!", "One. Two. Three."} {
		t.Run(text, func(t *testing.T) {
			countInference(t)
			v := newCountTestVoice()
			v.config.Audio.SampleRate = 24000
			sink := &streamCountSink{}

			if err := v.SynthesizeStream(context.Background(), text, sink); err != nil {
				t.Fatalf("SynthesizeStream(%q): %v", text, err)
			}
			if len(sink.rates) == 0 {
				t.Fatal("no audio written")
			}
			for i, rate := range sink.rates {
				if rate != 24000 {
					t.Errorf("chunk %d of %d: sample rate %d, want 24000", i+1, len(sink.rates), rate)
				}
			}
		})
	}
}

// markedInference replaces streamSentenceSynthesize with a stub whose n-th
// call (1-based) returns 400 samples of value n*100, so a chunk shows which
// sentence's audio it carries.
func markedInference(t *testing.T) *int {
	t.Helper()
	calls := 0
	orig := streamSentenceSynthesize
	streamSentenceSynthesize = func(v *Voice, _ context.Context, _ *SynthesisRequest) (*SynthesisResult, error) {
		calls++
		audio := make([]int16, 400)
		for i := range audio {
			audio[i] = int16(calls * 100)
		}
		return &SynthesisResult{Audio: audio, SampleRate: 22050}, nil
	}
	t.Cleanup(func() { streamSentenceSynthesize = orig })
	return &calls
}

// lazyCheckSink records, for each WriteAudio, how many inferences had run
// and the samples it received.
type lazyCheckSink struct {
	calls     *int
	callsSeen []int
	chunks    [][]int16
	closes    int
}

func (s *lazyCheckSink) WriteAudio(samples []int16, _ int) error {
	s.callsSeen = append(s.callsSeen, *s.calls)
	s.chunks = append(s.chunks, append([]int16(nil), samples...))
	return nil
}

func (s *lazyCheckSink) Close() error {
	s.closes++
	return nil
}

// TestSynthesizeStream_WritesEachSentenceBeforeTheNextInference checks the
// streaming order (Issue #1089): the k-th WriteAudio carries the k-th
// sentence and comes after exactly k inferences, so the first chunk is
// written after one inference, there is one WriteAudio per sentence of
// split_cases, and Close comes once. Holding a sentence back (to crossfade
// it with the next) or writing silence as its own chunk fails here.
func TestSynthesizeStream_WritesEachSentenceBeforeTheNextInference(t *testing.T) {
	contract := loadTextSplitterContract(t)
	for _, silence := range []float64{0.2, 0} {
		for _, tc := range contract.SplitCases {
			t.Run(fmt.Sprintf("silence=%v/%s", silence, tc.Input), func(t *testing.T) {
				calls := markedInference(t)
				sink := &lazyCheckSink{calls: calls}

				err := newCountTestVoice().SynthesizeStream(context.Background(), tc.Input, sink, WithSentenceSilence(silence))
				if err != nil {
					t.Fatalf("SynthesizeStream(%q): %v", tc.Input, err)
				}

				n := len(tc.Expected)
				if len(sink.chunks) != n {
					t.Errorf("SynthesizeStream(%q) wrote %d chunks, want %d (one per sentence of %q)",
						tc.Input, len(sink.chunks), n, tc.Expected)
				}
				if sink.closes != 1 {
					t.Errorf("sink closed %d times, want 1", sink.closes)
				}
				for k, seen := range sink.callsSeen {
					if seen != k+1 {
						t.Errorf("WriteAudio #%d ran after %d inferences, want %d", k+1, seen, k+1)
					}
				}
				for k, chunk := range sink.chunks {
					if len(chunk) == 0 {
						t.Errorf("chunk #%d is empty", k+1)
						continue
					}
					// The speech of a chunk starts with its own sentence (short
					// sentences get Strategy C silence first), except that with
					// no silence its head is crossfaded with the previous
					// sentence's tail.
					want := int16((k + 1) * 100)
					if first := firstNonZero(chunk); silence > 0 && first != want {
						t.Errorf("chunk #%d speech starts with %d, want sentence %d (%d)", k+1, first, k+1, want)
					}
					if !containsSample(chunk, want) {
						t.Errorf("chunk #%d has no audio of sentence %d", k+1, k+1)
					}
					for m := k + 2; m <= n; m++ {
						if containsSample(chunk, int16(m*100)) {
							t.Errorf("chunk #%d carries audio of later sentence %d", k+1, m)
						}
					}
				}
			})
		}
	}
}

// TestSynthesizeStream_SentenceSilenceBetweenSentences pins where
// SentenceSilence goes: at the end of every chunk but the last, so the
// stream is s1 + silence + s2 + ... + sN.
func TestSynthesizeStream_SentenceSilenceBetweenSentences(t *testing.T) {
	calls := markedInference(t)
	sink := &lazyCheckSink{calls: calls}

	// Sentences longer than the short-text limit, so no Strategy C padding.
	text := "This is the first sentence. This is the second one. And this is the third."
	err := newCountTestVoice().SynthesizeStream(context.Background(), text, sink, WithSentenceSilence(0.1))
	if err != nil {
		t.Fatalf("SynthesizeStream: %v", err)
	}
	silence := int(0.1 * 22050)
	if len(sink.chunks) != 3 {
		t.Fatalf("wrote %d chunks, want 3", len(sink.chunks))
	}
	for k, chunk := range sink.chunks {
		wantLen := 400
		if k < 2 {
			wantLen += silence
		}
		if len(chunk) != wantLen {
			t.Errorf("chunk #%d has %d samples, want %d", k+1, len(chunk), wantLen)
		}
		if chunk[399] != int16((k+1)*100) {
			t.Errorf("chunk #%d sample 399 = %d, want speech of sentence %d", k+1, chunk[399], k+1)
		}
		for i, s := range chunk[400:] {
			if s != 0 {
				t.Fatalf("chunk #%d sample %d = %d, want silence", k+1, 400+i, s)
			}
		}
	}
}

func firstNonZero(samples []int16) int16 {
	for _, s := range samples {
		if s != 0 {
			return s
		}
	}
	return 0
}

func containsSample(samples []int16, v int16) bool {
	for _, s := range samples {
		if s == v {
			return true
		}
	}
	return false
}

// TestSynthesizeStream_SSMLIsOneChunk pins [buffering] ssml_emit_unit of the
// streaming contract: SSML is one chunk however many sentences it holds,
// with one inference per SSML text segment, and no sentence splitting
// (markup never reaches G2P as a sentence).
func TestSynthesizeStream_SSMLIsOneChunk(t *testing.T) {
	calls := markedInference(t)
	sink := &lazyCheckSink{calls: calls}
	v := newCountTestVoice()
	v.config.Audio.SampleRate = 22050

	text := `<speak>Hello there. How are you?<break time="100ms"/>Fine, thanks.</speak>`
	if err := v.SynthesizeStream(context.Background(), text, sink); err != nil {
		t.Fatalf("SynthesizeStream: %v", err)
	}
	if len(sink.chunks) != 1 {
		t.Fatalf("wrote %d chunks for SSML, want 1", len(sink.chunks))
	}
	if *calls != 2 {
		t.Errorf("ran %d inferences, want 2 (one per SSML text segment)", *calls)
	}
	if sink.closes != 1 {
		t.Errorf("sink closed %d times, want 1", sink.closes)
	}
	if !containsSample(sink.chunks[0], 100) || !containsSample(sink.chunks[0], 200) {
		t.Error("SSML chunk does not hold the audio of both segments")
	}
}
