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
	"strings"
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
			// The LoadConfig defaults; a zero length_scale is rejected (#1084).
			Inference: InferenceConfig{NoiseScale: 0.4, LengthScale: 1.0, NoiseW: 0.5},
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

// g2pTextRecorder reads any text as "k a" and records the texts it was
// given, so a test sees what reached G2P.
type g2pTextRecorder struct {
	texts *[]string
}

func (p g2pTextRecorder) PhonemizeWithProsody(text string) (*phonemize.PhonemizeResult, error) {
	*p.texts = append(*p.texts, text)
	return countStubPhonemizer{}.PhonemizeWithProsody(text)
}

func (g2pTextRecorder) LanguageCode() string { return "en" }

// TestSynthesizeStream_SSMLIsOneChunk pins [buffering] ssml_emit_unit of the
// streaming contract: SSML is one chunk however many sentences it holds,
// with one inference per SSML text segment (the SSML path of Synthesize),
// no sentence splitting, and no markup reaching G2P (#1080, #1089).
func TestSynthesizeStream_SSMLIsOneChunk(t *testing.T) {
	cases := []struct {
		name      string
		text      string
		wantCalls int
		// lengthScales is the LengthScale of each inference: the
		// --length-scale (1.0 here) times the segment's prosody rate.
		lengthScales []float32
	}{
		{
			name:         "sentences and a break",
			text:         `<speak>Hello there. How are you?<break time="100ms"/>Fine, thanks.</speak>`,
			wantCalls:    2,
			lengthScales: []float32{1, 1},
		},
		{
			name:         "three segments",
			text:         `<speak>One.<break/>Two.<break strength="weak"/>Three.</speak>`,
			wantCalls:    3,
			lengthScales: []float32{1, 1, 1},
		},
		{
			name:         "leading whitespace and prosody",
			text:         "  <speak><prosody rate=\"slow\">Slow one. Slow two.</prosody> Normal.</speak>",
			wantCalls:    2,
			lengthScales: []float32{1.25, 1},
		},
		{
			name:         "break only",
			text:         `<speak><break time="200ms"/></speak>`,
			wantCalls:    0,
			lengthScales: nil,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var scales []float32
			calls := 0
			orig := streamSentenceSynthesize
			streamSentenceSynthesize = func(_ *Voice, _ context.Context, req *SynthesisRequest) (*SynthesisResult, error) {
				calls++
				scales = append(scales, req.LengthScale)
				audio := make([]int16, 400)
				for i := range audio {
					audio[i] = int16(calls * 100)
				}
				return &SynthesisResult{Audio: audio, SampleRate: 22050}, nil
			}
			t.Cleanup(func() { streamSentenceSynthesize = orig })

			var g2pTexts []string
			v := newCountTestVoice()
			v.config.Audio.SampleRate = 22050
			v.phonemizer = g2pTextRecorder{texts: &g2pTexts}
			sink := &lazyCheckSink{calls: &calls}

			if err := v.SynthesizeStream(context.Background(), tc.text, sink, WithLengthScale(1)); err != nil {
				t.Fatalf("SynthesizeStream: %v", err)
			}
			if len(sink.chunks) != 1 {
				t.Fatalf("wrote %d chunks for SSML, want 1", len(sink.chunks))
			}
			if calls != tc.wantCalls {
				t.Errorf("ran %d inferences, want %d (one per SSML text segment)", calls, tc.wantCalls)
			}
			if sink.closes != 1 {
				t.Errorf("sink closed %d times, want 1", sink.closes)
			}
			for k := 1; k <= tc.wantCalls; k++ {
				if !containsSample(sink.chunks[0], int16(k*100)) {
					t.Errorf("SSML chunk does not hold the audio of segment %d", k)
				}
			}
			if tc.wantCalls == 0 && len(sink.chunks[0]) == 0 {
				t.Error("break-only SSML chunk is empty, want the break's silence")
			}
			if fmt.Sprint(scales) != fmt.Sprint(tc.lengthScales) {
				t.Errorf("inference length scales = %v, want %v", scales, tc.lengthScales)
			}
			for _, text := range g2pTexts {
				if strings.ContainsAny(text, "<>") || strings.Contains(text, "speak") {
					t.Errorf("SSML markup reached G2P: %q", text)
				}
			}
		})
	}
}

// ssmlOfCodePoints returns an SSML document of exactly n code points
// (n >= 15), its text made of the 2-byte "é" so that bytes and code points
// differ.
func ssmlOfCodePoints(n int) string {
	return "<speak>" + strings.Repeat("é", n-len("<speak></speak>")) + "</speak>"
}

// ssmlMaxCodePoints is the SSML input limit of docs/spec/ssml-contract.toml
// [size_limit] (Python's _MAX_SSML_SIZE, #1080's ssml.MaxInputCodePoints).
const ssmlMaxCodePoints = 100000

// newSSMLLimitTestVoice is newCountTestVoice at the 22050 Hz of
// countInference's audio (synthesizeSSML checks each segment's rate).
func newSSMLLimitTestVoice() *Voice {
	v := newCountTestVoice()
	v.config.Audio.SampleRate = 22050
	return v
}

// TestSynthesizeStream_SSMLOverInputLimitIsAnError: an SSML input over the
// limit is an error before any inference, as in Synthesize, and the sink is
// still closed once with nothing written. An input of exactly the limit is
// synthesized.
func TestSynthesizeStream_SSMLOverInputLimitIsAnError(t *testing.T) {
	t.Run("over", func(t *testing.T) {
		calls := countInference(t)
		sink := &streamCountSink{}
		text := ssmlOfCodePoints(ssmlMaxCodePoints + 1)

		err := newSSMLLimitTestVoice().SynthesizeStream(context.Background(), text, sink)
		if err == nil || !strings.Contains(err.Error(), "input too large") {
			t.Fatalf("SynthesizeStream(SSML of %d code points) = %v, want an input too large error", ssmlMaxCodePoints+1, err)
		}
		if *calls != 0 {
			t.Errorf("ran %d inferences, want 0", *calls)
		}
		if sink.writes != 0 {
			t.Errorf("wrote %d chunks, want 0", sink.writes)
		}
		if sink.closes != 1 {
			t.Errorf("sink closed %d times, want 1", sink.closes)
		}
	})
	t.Run("at the limit", func(t *testing.T) {
		calls := countInference(t)
		sink := &streamCountSink{}
		text := ssmlOfCodePoints(ssmlMaxCodePoints)

		if err := newSSMLLimitTestVoice().SynthesizeStream(context.Background(), text, sink); err != nil {
			t.Fatalf("SynthesizeStream(SSML of %d code points): %v", ssmlMaxCodePoints, err)
		}
		if *calls != 1 || sink.writes != 1 {
			t.Errorf("ran %d inferences and wrote %d chunks, want 1 and 1", *calls, sink.writes)
		}
	})
}

// TestSynthesize_SSMLOverInputLimitIsAnError: the non-streaming SSML path
// has the same limit (both go through Voice.synthesizeSSMLText). The voice
// has no engine, so reaching inference would panic.
func TestSynthesize_SSMLOverInputLimitIsAnError(t *testing.T) {
	_, err := newSSMLLimitTestVoice().Synthesize(context.Background(), ssmlOfCodePoints(ssmlMaxCodePoints+1))
	if err == nil || !strings.Contains(err.Error(), "input too large") {
		t.Fatalf("Synthesize(SSML of %d code points) = %v, want an input too large error", ssmlMaxCodePoints+1, err)
	}
}
