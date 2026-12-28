package piperplus

// Voice.Synthesize reads plain text one sentence at a time (Issue #1503,
// docs/spec/streaming-api-contract.toml [non_streaming]), as the canonical
// Python PiperVoice.synthesize (= synthesize_stream_raw joined) does: each
// sentence of SplitSentences is phonemized and inferred once, and the
// returned audio is, per sentence in order, the sentence's audio (Strategy C
// silence around it when the whole input is short) followed by
// trunc(sentence_silence * sample_rate) zero samples, the last sentence
// included. Before #1503 Go synthesized the whole text as one utterance.
//
// The texts and their sentences are the split_cases of the shared fixture
// tests/fixtures/text_splitter/contract.json (loadTextSplitterContract), so
// the test follows the splitter contract when it changes. The fake model
// is the Voice's inferHook: the k-th call (from 1) returns
// sentenceMarkerLen samples of value k, so the output can be read back as
// "call k, then n zeros".

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"net/http"
	"net/http/httptest"
	"sort"
	"strings"
	"testing"
)

const sentenceMarkerLen = 5

// nonStreamingFixture names the fixture the split cases come from
// (docs/spec/streaming-api-contract.toml [non_streaming].fixture).
const nonStreamingFixture = "tests/fixtures/text_splitter/contract.json"

// newSentenceTestVoice is newCountTestVoice with the fake model on its
// inferHook. It returns the Voice, the number of model calls so far and the
// requests seen.
func newSentenceTestVoice(sampleRate int) (*Voice, *int, *[]*SynthesisRequest) {
	v := newCountTestVoice()
	v.config.Audio.SampleRate = sampleRate
	calls := 0
	var reqs []*SynthesisRequest
	v.inferHook = func(_ context.Context, req *SynthesisRequest) (*SynthesisResult, error) {
		calls++
		reqs = append(reqs, req)
		audio := make([]int16, sentenceMarkerLen)
		for i := range audio {
			audio[i] = int16(calls)
		}
		// One duration per phoneme ID, so the result carries the alignment
		// the timing reads.
		durations := make([]float32, len(req.PhonemeIDs))
		for i := range durations {
			durations[i] = 1
		}
		return &SynthesisResult{
			Audio:      audio,
			SampleRate: sampleRate,
			Durations:  durations,
			PhonemeIDs: append([]int64(nil), req.PhonemeIDs...),
		}, nil
	}
	return v, &calls, &reqs
}

// expectedSentenceAudio is the audio the [non_streaming] rule gives for n
// sentences: per sentence, Strategy C silence (when pad) around the marker
// of model call k, then silence samples of sentence silence.
func expectedSentenceAudio(n, sampleRate int, sentenceSilence float64, pad bool) []int16 {
	padSamples := 0
	if pad {
		padSamples = sampleRate * silencePadMs / 1000
	}
	silence := int(sentenceSilence * float64(sampleRate))
	var out []int16
	for k := 1; k <= n; k++ {
		out = append(out, make([]int16, padSamples)...)
		for i := 0; i < sentenceMarkerLen; i++ {
			out = append(out, int16(k))
		}
		out = append(out, make([]int16, padSamples)...)
		if silence > 0 {
			out = append(out, make([]int16, silence)...)
		}
	}
	return out
}

// firstAudioDiff describes the first sample where got and want differ.
func firstAudioDiff(got, want []int16) string {
	for i := 0; i < len(got) && i < len(want); i++ {
		if got[i] != want[i] {
			return fmt.Sprintf("sample %d = %d, want %d", i, got[i], want[i])
		}
	}
	return fmt.Sprintf("%d samples, want %d", len(got), len(want))
}

func sameAudio(got, want []int16) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		if got[i] != want[i] {
			return false
		}
	}
	return true
}

func TestSynthesize_OneInferencePerSplitCaseSentence(t *testing.T) {
	contract := loadTextSplitterContract(t) // reads nonStreamingFixture
	if len(contract.SplitCases) == 0 {
		t.Fatalf("split_cases of %s is empty", nonStreamingFixture)
	}
	const rate = 22050
	for _, tc := range contract.SplitCases {
		t.Run(tc.Input, func(t *testing.T) {
			v, calls, _ := newSentenceTestVoice(rate)

			result, err := v.Synthesize(context.Background(), tc.Input)

			if len(tc.Expected) == 0 {
				if !errors.Is(err, ErrEmptyText) {
					t.Errorf("Synthesize(%q) error = %v, want ErrEmptyText (no sentence)", tc.Input, err)
				}
				if *calls != 0 {
					t.Errorf("Synthesize(%q) ran %d inferences, want 0", tc.Input, *calls)
				}
				return
			}
			if err != nil {
				t.Fatalf("Synthesize(%q): %v", tc.Input, err)
			}
			if want := len(tc.Expected); *calls != want {
				t.Fatalf("Synthesize(%q) ran %d inferences, want %d (one per sentence of %q)",
					tc.Input, *calls, want, tc.Expected)
			}
			// Default sentence_silence 0.2 s after every sentence, the last
			// included; Strategy C decided once on the whole input.
			pad := v.needsShortTextBreakPad(tc.Input)
			want := expectedSentenceAudio(len(tc.Expected), rate, 0.2, pad)
			if !sameAudio(result.Audio, want) {
				t.Errorf("Synthesize(%q) audio: %s", tc.Input, firstAudioDiff(result.Audio, want))
			}
			if result.SampleRate != rate {
				t.Errorf("sample rate %d, want %d", result.SampleRate, rate)
			}
			if len(result.Sentences) != len(tc.Expected) {
				t.Errorf("%d sentence spans, want %d", len(result.Sentences), len(tc.Expected))
			}
		})
	}
}

// Each sentence is phonemized on its own: the phonemizer sees the sentences
// of split_cases in order, not the whole text.
func TestSynthesize_PhonemizesEachSentence(t *testing.T) {
	ph := &fakeSSMLPhonemizer{}
	v, calls, _ := newSentenceTestVoice(22050)
	v.phonemizer = ph
	v.config.PhonemeIDMap["a"] = []int64{5}
	for _, tc := range loadTextSplitterContract(t).SplitCases {
		if len(tc.Expected) < 2 || strings.Contains(tc.Input, "[[") {
			// Inline [[ ]] text reaches the phonemizer in pieces.
			continue
		}
		ph.texts = nil
		*calls = 0
		if _, err := v.Synthesize(context.Background(), tc.Input); err != nil {
			t.Fatalf("Synthesize(%q): %v", tc.Input, err)
		}
		// G2P runs in parallel, so the calls come in any order; the
		// marker order of the audio pins the sentence order.
		got := append([]string(nil), ph.texts...)
		want := append([]string(nil), tc.Expected...)
		sort.Strings(got)
		sort.Strings(want)
		if strings.Join(got, "\x00") != strings.Join(want, "\x00") {
			t.Errorf("Synthesize(%q) phonemized %q, want %q", tc.Input, ph.texts, tc.Expected)
		}
	}
}

// sentence_silence 0 adds nothing: the sentences are joined as they are,
// with no crossfade (unlike SynthesizeStream).
func TestSynthesize_ZeroSentenceSilenceJoinsSentencesAsTheyAre(t *testing.T) {
	v, calls, _ := newSentenceTestVoice(16000)
	text := "It costs 3.14 dollars. Thanks. Version 2.0.1 is out."
	result, err := v.Synthesize(context.Background(), text, WithSentenceSilence(0))
	if err != nil {
		t.Fatal(err)
	}
	if *calls != 3 {
		t.Fatalf("%d inferences, want 3", *calls)
	}
	want := expectedSentenceAudio(3, 16000, 0, false)
	if !sameAudio(result.Audio, want) {
		t.Errorf("audio: %s", firstAudioDiff(result.Audio, want))
	}
}

// The sentence silence is trunc(sentence_silence * sample_rate) in binary64.
func TestSynthesize_SentenceSilenceIsTruncated(t *testing.T) {
	v, _, _ := newSentenceTestVoice(16000)
	text := "It costs 3.14 dollars. Thanks."
	result, err := v.Synthesize(context.Background(), text, WithSentenceSilence(0.005))
	if err != nil {
		t.Fatal(err)
	}
	// 0.005 * 16000 = 80.00000000000001 in binary64: 80 samples.
	want := expectedSentenceAudio(2, 16000, 0.005, false)
	if !sameAudio(result.Audio, want) {
		t.Errorf("audio: %s", firstAudioDiff(result.Audio, want))
	}
}

// Strategy C is decided once on the whole input: a short two-sentence input
// gets 300 ms around every sentence, and a long input whose sentences are
// short gets none.
func TestSynthesize_StrategyCDecidedOnTheWholeInput(t *testing.T) {
	const rate = 22050
	t.Run("short input", func(t *testing.T) {
		v, calls, _ := newSentenceTestVoice(rate)
		result, err := v.Synthesize(context.Background(), "Hi. Yo.")
		if err != nil {
			t.Fatal(err)
		}
		if *calls != 2 {
			t.Fatalf("%d inferences, want 2", *calls)
		}
		want := expectedSentenceAudio(2, rate, 0.2, true)
		if !sameAudio(result.Audio, want) {
			t.Errorf("audio: %s", firstAudioDiff(result.Audio, want))
		}
	})
	t.Run("long input of short sentences", func(t *testing.T) {
		v, calls, _ := newSentenceTestVoice(rate)
		result, err := v.Synthesize(context.Background(), "Hi. Yo. Ok. No. Go.")
		if err != nil {
			t.Fatal(err)
		}
		if *calls != 5 {
			t.Fatalf("%d inferences, want 5", *calls)
		}
		want := expectedSentenceAudio(5, rate, 0.2, false)
		if !sameAudio(result.Audio, want) {
			t.Errorf("audio: %s", firstAudioDiff(result.Audio, want))
		}
	})
}

// SSML stays one unit: its segments are inferred, but the document is not
// split into sentences, and it ends with one sentence silence.
func TestSynthesize_SSMLIsNotSplitIntoSentences(t *testing.T) {
	v, calls, _ := newSentenceTestVoice(22050)
	result, err := v.Synthesize(context.Background(), "<speak>Hello. World! Again.</speak>")
	if err != nil {
		t.Fatal(err)
	}
	if *calls != 1 {
		t.Errorf("SSML ran %d inferences, want 1", *calls)
	}
	if len(result.Audio) != sentenceMarkerLen+int(math.RoundToEven(0.2*22050)) {
		t.Errorf("SSML audio %d samples", len(result.Audio))
	}
}

// The sentence spans place each sentence's alignment in the joined audio:
// Offset is the sample where the sentence's speech starts, after the audio
// and silence of the sentences before it (and Strategy C's leading
// silence), as phoneme-timing-contract.toml [concatenation] counts emitted
// samples.
func TestSynthesize_SentenceSpansFollowEmittedSamples(t *testing.T) {
	const rate = 22050
	silence := int(0.2 * rate)
	t.Run("long input", func(t *testing.T) {
		v, _, reqs := newSentenceTestVoice(rate)
		result, err := v.Synthesize(context.Background(), "It costs 3.14 dollars. Thanks.")
		if err != nil {
			t.Fatal(err)
		}
		if len(result.Sentences) != 2 {
			t.Fatalf("%d spans, want 2", len(result.Sentences))
		}
		for k, s := range result.Sentences {
			if want := k * (sentenceMarkerLen + silence); s.Offset != want {
				t.Errorf("span %d offset %d, want %d", k, s.Offset, want)
			}
			if s.Length != sentenceMarkerLen {
				t.Errorf("span %d length %d, want %d", k, s.Length, sentenceMarkerLen)
			}
			if fmt.Sprint(s.PhonemeIDs) != fmt.Sprint((*reqs)[k].PhonemeIDs) || len(s.Durations) != len(s.PhonemeIDs) {
				t.Errorf("span %d ids %v / %d durations, want the ids of inference %d", k, s.PhonemeIDs, len(s.Durations), k)
			}
		}
		// Several inferences: no single duration tensor at the top level.
		if result.Durations != nil || result.PhonemeIDs != nil {
			t.Error("a multi-sentence result has top-level Durations / PhonemeIDs")
		}
	})
	t.Run("short input", func(t *testing.T) {
		v, _, _ := newSentenceTestVoice(rate)
		result, err := v.Synthesize(context.Background(), "Hi. Yo.")
		if err != nil {
			t.Fatal(err)
		}
		pad := rate * silencePadMs / 1000
		for k, s := range result.Sentences {
			if want := pad + k*(2*pad+sentenceMarkerLen+silence); s.Offset != want {
				t.Errorf("span %d offset %d, want %d", k, s.Offset, want)
			}
		}
	})
	t.Run("one sentence keeps the top-level alignment", func(t *testing.T) {
		v, _, _ := newSentenceTestVoice(rate)
		result, err := v.Synthesize(context.Background(), "It costs 3.14 dollars.")
		if err != nil {
			t.Fatal(err)
		}
		if len(result.Sentences) != 1 || result.Durations == nil || result.PhonemeIDs == nil {
			t.Errorf("one sentence: %d spans, durations %v, ids %v", len(result.Sentences), result.Durations, result.PhonemeIDs)
		}
	})
}

// SentenceSpans is one span at 0 for a result without Sentences (from
// SynthesizeFromIDs).
func TestSynthesisResult_SentenceSpansOfASingleInference(t *testing.T) {
	r := &SynthesisResult{Audio: make([]int16, 10), Durations: []float32{1}, PhonemeIDs: []int64{5}}
	spans := r.SentenceSpans()
	if len(spans) != 1 || spans[0].Offset != 0 || spans[0].Length != 10 ||
		len(spans[0].Durations) != 1 || len(spans[0].PhonemeIDs) != 1 {
		t.Errorf("SentenceSpans() = %+v", spans)
	}
}

// The HTTP /synthesize handler returns Voice.Synthesize's audio: one
// inference per sentence, each followed by the default sentence silence.
func TestHandler_Synthesize_GoesBySentence(t *testing.T) {
	const rate = 22050
	v, calls, _ := newSentenceTestVoice(rate)
	s := NewServer(v, slog.New(slog.NewTextHandler(io.Discard, nil)))

	req := httptest.NewRequest(http.MethodPost, "/synthesize",
		strings.NewReader(`{"text": "It costs 3.14 dollars. Thanks."}`))
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	s.Handler().ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Fatalf("status %d: %s", w.Code, w.Body.String())
	}
	if *calls != 2 {
		t.Errorf("%d inferences, want 2", *calls)
	}
	body := w.Body.Bytes()
	if len(body) < 44 {
		t.Fatalf("response is %d bytes", len(body))
	}
	pcm := body[44:]
	got := make([]int16, len(pcm)/2)
	for i := range got {
		got[i] = int16(uint16(pcm[2*i]) | uint16(pcm[2*i+1])<<8)
	}
	want := expectedSentenceAudio(2, rate, 0.2, false)
	if !sameAudio(got, want) {
		t.Errorf("response audio: %s", firstAudioDiff(got, want))
	}
}
