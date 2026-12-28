// Cross-runtime SSML synthesis contract test (#1080).
//
// Loads "synthesis_cases" (and the [synthesis] constants) from
// tests/fixtures/ssml/contract.json and runs every SSML document through
// Voice.Synthesize, the production SSML entry, with a fake phonemizer and a
// fake model behind the internal inferHook seam. The fake model records the
// text and length_scale of each segment and returns a short marker; the
// test then reads the output back as speech / silence steps and compares
// them with the canonical Python PiperVoice._synthesize_ssml_segments:
//   - a segment with text is synthesized at length_scale * segment rate,
//     with no per-segment short-text padding (Strategy C);
//   - a break is round_half_even(sample_rate * break_ms / 1000) samples;
//   - when there is any output, round_half_even(sentence_silence *
//     sample_rate) samples end the document, added by the library.

package piperplus

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"sync"
	"testing"

	"github.com/ayutaz/piper-plus/src/go/phonemize"
)

type ssmlSynthesisStep struct {
	Speech  *string  `json:"speech,omitempty"`
	Rate    *float64 `json:"rate,omitempty"`
	Silence *int     `json:"silence,omitempty"`
}

type ssmlSynthesisCase struct {
	ID              string              `json:"id"`
	SSML            string              `json:"ssml"`
	SampleRate      int                 `json:"sample_rate"`
	SentenceSilence float64             `json:"sentence_silence"`
	Expected        []ssmlSynthesisStep `json:"expected"`
}

type ssmlSynthesisFixture struct {
	Synthesis struct {
		BreakSamples               string `json:"break_samples"`
		SentenceSilenceSamples     string `json:"sentence_silence_samples"`
		SentenceSilenceWhen        string `json:"sentence_silence_when"`
		SentenceSilenceAddedBy     string `json:"sentence_silence_added_by"`
		ShortTextPaddingPerSegment *bool  `json:"short_text_padding_per_segment"`
	} `json:"synthesis"`
	SynthesisCases []ssmlSynthesisCase `json:"synthesis_cases"`
}

func loadSSMLSynthesisFixture(t *testing.T) ssmlSynthesisFixture {
	t.Helper()
	path := filepath.Join("..", "..", "..", "tests", "fixtures", "ssml", "contract.json")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read SSML contract fixture %s: %v", path, err)
	}
	var f ssmlSynthesisFixture
	if err := json.Unmarshal(data, &f); err != nil {
		t.Fatalf("decode SSML contract fixture %s: %v", path, err)
	}
	if len(f.SynthesisCases) == 0 {
		t.Fatal(`fixture "synthesis_cases" is empty`)
	}
	return f
}

// fakeSSMLPhonemizer records the text of each segment and gives one token.
// SynthesizeStream phonemizes sentences in parallel, hence the mutex.
type fakeSSMLPhonemizer struct {
	mu    sync.Mutex
	texts []string
}

func (p *fakeSSMLPhonemizer) PhonemizeWithProsody(text string) (*phonemize.PhonemizeResult, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.texts = append(p.texts, text)
	return &phonemize.PhonemizeResult{Tokens: []string{"a"}}, nil
}

func (p *fakeSSMLPhonemizer) LanguageCode() string { return "en" }

// ssmlMarkerLen is the length of the marker audio the fake model returns.
const ssmlMarkerLen = 3

// newFakeSSMLVoice returns a Voice whose phonemizer and model are fakes. The
// k-th model call (from 1) returns ssmlMarkerLen samples of value k.
func newFakeSSMLVoice(sampleRate int, lengthScale float32) (*Voice, *fakeSSMLPhonemizer, *[]float32) {
	ph := &fakeSSMLPhonemizer{}
	var scales []float32
	v := &Voice{
		config: &VoiceConfig{
			Audio:        AudioConfig{SampleRate: sampleRate},
			Inference:    InferenceConfig{NoiseScale: 0.667, LengthScale: lengthScale, NoiseW: 0.8},
			PhonemeIDMap: map[string][]int64{"_": {0}, "^": {1}, "$": {2}, "a": {5}},
		},
		phonemizer: ph,
	}
	v.inferHook = func(_ context.Context, req *SynthesisRequest) (*SynthesisResult, error) {
		scales = append(scales, req.LengthScale)
		audio := make([]int16, ssmlMarkerLen)
		for i := range audio {
			audio[i] = int16(len(scales))
		}
		return &SynthesisResult{Audio: audio, SampleRate: sampleRate}, nil
	}
	return v, ph, &scales
}

// readSteps turns the output back into steps: a run of marker value k is the
// speech of model call k, a run of zeros is silence.
func readSteps(t *testing.T, audio []int16, texts []string, scales []float32, base float32) []string {
	t.Helper()
	var steps []string
	for i := 0; i < len(audio); {
		j := i
		for j < len(audio) && audio[j] == audio[i] {
			j++
		}
		if audio[i] == 0 {
			steps = append(steps, fmt.Sprintf("silence %d", j-i))
		} else {
			k := int(audio[i]) - 1
			if k >= len(texts) || k >= len(scales) {
				t.Fatalf("marker %d without a recorded call", audio[i])
			}
			for n := j - i; n > 0; n -= ssmlMarkerLen {
				steps = append(steps, fmt.Sprintf("speech %q rate %.4f", texts[k], scales[k]/base))
			}
		}
		i = j
	}
	return steps
}

// expectedSteps formats the fixture steps; adjacent silences are one run
// of zeros in the output, so they are summed.
func expectedSteps(steps []ssmlSynthesisStep) []string {
	var out []string
	pending := -1
	for _, s := range steps {
		if s.Silence != nil {
			if pending < 0 {
				pending = 0
			}
			pending += *s.Silence
			continue
		}
		if pending > 0 {
			out = append(out, fmt.Sprintf("silence %d", pending))
		}
		pending = -1
		out = append(out, fmt.Sprintf("speech %q rate %.4f", *s.Speech, *s.Rate))
	}
	if pending > 0 {
		out = append(out, fmt.Sprintf("silence %d", pending))
	}
	return out
}

func TestSSMLSynthesisContract_Constants(t *testing.T) {
	s := loadSSMLSynthesisFixture(t).Synthesis
	if s.BreakSamples != "round_half_even(sample_rate * break_ms / 1000)" ||
		s.SentenceSilenceSamples != "round_half_even(sentence_silence * sample_rate)" ||
		s.SentenceSilenceWhen != "any_output" || s.SentenceSilenceAddedBy != "library" ||
		s.ShortTextPaddingPerSegment == nil || *s.ShortTextPaddingPerSegment {
		t.Fatalf("fixture synthesis = %+v, the Go synthesizeSSML implements the rules this test knows", s)
	}
}

func TestSSMLSynthesisContract_Cases(t *testing.T) {
	for _, tc := range loadSSMLSynthesisFixture(t).SynthesisCases {
		tc := tc
		for _, base := range []float32{1.0, 2.0} {
			t.Run(fmt.Sprintf("%s/length_scale_%v", tc.ID, base), func(t *testing.T) {
				v, ph, scales := newFakeSSMLVoice(tc.SampleRate, base)
				result, err := v.Synthesize(context.Background(), tc.SSML, WithSentenceSilence(tc.SentenceSilence))
				if err != nil {
					t.Fatalf("Synthesize(%q): %v", tc.SSML, err)
				}
				got := readSteps(t, result.Audio, ph.texts, *scales, base)
				want := expectedSteps(tc.Expected)
				if !reflect.DeepEqual(got, want) {
					t.Errorf("ssml=%q\n  expected %q\n  actual   %q", tc.SSML, want, got)
				}
				if result.SampleRate != tc.SampleRate {
					t.Errorf("sample rate %d, want %d", result.SampleRate, tc.SampleRate)
				}
				wantDur := float64(len(result.Audio)) / float64(tc.SampleRate)
				if math.Abs(result.Duration.Seconds()-wantDur) > 1e-6 {
					t.Errorf("duration %v, want %vs", result.Duration, wantDur)
				}
			})
		}
	}
}

// recordSink records each WriteAudio call.
type recordSink struct{ writes [][]int16 }

func (s *recordSink) WriteAudio(samples []int16, _ int) error {
	s.writes = append(s.writes, append([]int16(nil), samples...))
	return nil
}

func (s *recordSink) Close() error { return nil }

// Plain-text sentence silence is trunc(sentence_silence * sample_rate) with
// the product in binary64 (docs/spec/ssml-contract.toml [synthesis]
// plain_sentence_silence_samples), unlike the SSML path's round half to
// even. In the library it is the silence SynthesizeStream appends to the
// chunk of every sentence but the last, so each fixture text is given twice
// (two sentences). Voice.Synthesize ends every sentence with it,
// the last included (TestPlainSentenceSilenceContract_Synthesize).
func TestPlainSentenceSilenceContract_SynthesizeStream(t *testing.T) {
	path := filepath.Join("..", "..", "..", "tests", "fixtures", "ssml", "contract.json")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read SSML contract fixture %s: %v", path, err)
	}
	var f struct {
		Cases []struct {
			ID              string  `json:"id"`
			Text            string  `json:"text"`
			SampleRate      int     `json:"sample_rate"`
			SentenceSilence float64 `json:"sentence_silence"`
			SilenceSamples  int     `json:"silence_samples"`
		} `json:"plain_sentence_silence_cases"`
	}
	if err := json.Unmarshal(data, &f); err != nil {
		t.Fatalf("decode %s: %v", path, err)
	}
	if len(f.Cases) == 0 {
		t.Fatal(`fixture "plain_sentence_silence_cases" is empty`)
	}
	for _, tc := range f.Cases {
		t.Run(tc.ID, func(t *testing.T) {
			v, ph, _ := newFakeSSMLVoice(tc.SampleRate, 1.0)
			sink := &recordSink{}
			text := tc.Text + " " + tc.Text
			if err := v.SynthesizeStream(context.Background(), text, sink, WithSentenceSilence(tc.SentenceSilence)); err != nil {
				t.Fatalf("SynthesizeStream: %v", err)
			}
			if len(ph.texts) != 2 {
				t.Fatalf("phonemized %d sentences %q, want 2", len(ph.texts), ph.texts)
			}
			// The silence after a sentence is the run of zero samples that
			// ends its chunk (the fake speech has no zero sample); the last
			// sentence has none.
			var silences []int
			for _, w := range sink.writes {
				n := 0
				for n < len(w) && w[len(w)-1-n] == 0 {
					n++
				}
				if n > 0 {
					silences = append(silences, n)
				}
			}
			var want []int
			if tc.SilenceSamples > 0 {
				want = []int{tc.SilenceSamples}
			}
			if !reflect.DeepEqual(silences, want) {
				t.Errorf("%v s at %d Hz: silence writes %v, want %v", tc.SentenceSilence, tc.SampleRate, silences, want)
			}
		})
	}
}

// Voice.Synthesize ends every plain-text sentence with
// trunc(sentence_silence * sample_rate) zero samples, the last included
// (docs/spec/streaming-api-contract.toml [non_streaming], #1503), with the
// counts of the fixture's plain_sentence_silence_cases.
func TestPlainSentenceSilenceContract_Synthesize(t *testing.T) {
	path := filepath.Join("..", "..", "..", "tests", "fixtures", "ssml", "contract.json")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read SSML contract fixture %s: %v", path, err)
	}
	var f struct {
		Cases []struct {
			ID              string  `json:"id"`
			Text            string  `json:"text"`
			SampleRate      int     `json:"sample_rate"`
			SentenceSilence float64 `json:"sentence_silence"`
			SilenceSamples  int     `json:"silence_samples"`
		} `json:"plain_sentence_silence_cases"`
	}
	if err := json.Unmarshal(data, &f); err != nil {
		t.Fatalf("decode %s: %v", path, err)
	}
	if len(f.Cases) == 0 {
		t.Fatal(`fixture "plain_sentence_silence_cases" is empty`)
	}
	for _, tc := range f.Cases {
		t.Run(tc.ID, func(t *testing.T) {
			v, ph, _ := newFakeSSMLVoice(tc.SampleRate, 1.0)
			text := tc.Text + " " + tc.Text
			result, err := v.Synthesize(context.Background(), text, WithSentenceSilence(tc.SentenceSilence))
			if err != nil {
				t.Fatalf("Synthesize: %v", err)
			}
			if len(ph.texts) != 2 {
				t.Fatalf("phonemized %d sentences %q, want 2", len(ph.texts), ph.texts)
			}
			pad := 0
			if v.needsShortTextBreakPad(text) {
				pad = tc.SampleRate * silencePadMs / 1000
			}
			var want []int16
			for k := int16(1); k <= 2; k++ {
				want = append(want, make([]int16, pad)...)
				for i := 0; i < ssmlMarkerLen; i++ {
					want = append(want, k)
				}
				want = append(want, make([]int16, pad+tc.SilenceSamples)...)
			}
			if !reflect.DeepEqual(result.Audio, want) {
				t.Errorf("%v s at %d Hz: %d samples, want %d (%d silence samples after each sentence)",
					tc.SentenceSilence, tc.SampleRate, len(result.Audio), len(want), tc.SilenceSamples)
			}
		})
	}
}
