package piperplus

import (
	"context"
	"errors"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"github.com/ayutaz/piper-plus/src/go/piperplus/ssml"
)

func TestSSMLSynthesisAppliesRateAndBreak(t *testing.T) {
	var texts []string
	var rates []float32
	result, err := synthesizeSSML(context.Background(), `<speak>A<break time="500ms"/><prosody rate="slow">B</prosody></speak>`, 1000, 0, func(text string, rate float32) (*SynthesisResult, error) {
		texts = append(texts, text)
		rates = append(rates, rate)
		return &SynthesisResult{Audio: []int16{7, 8}, SampleRate: 1000}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(texts, []string{"A", "B"}) || !reflect.DeepEqual(rates, []float32{1, 1.25}) {
		t.Fatalf("calls: %v %v", texts, rates)
	}
	if len(result.Audio) != 504 || result.Audio[1] != 8 || result.Audio[502] != 7 {
		t.Fatalf("break was not inserted: %v samples", len(result.Audio))
	}
	for _, sample := range result.Audio[2:502] {
		if sample != 0 {
			t.Fatal("break contains speech")
		}
	}
}

func TestSSMLSynthesisHonorsCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := synthesizeSSML(ctx, `<speak>A</speak>`, 1000, 0, func(string, float32) (*SynthesisResult, error) { t.Fatal("called after cancellation"); return nil, nil })
	if err == nil {
		t.Fatal("expected cancellation")
	}
}

// Voice.Synthesize, the production SSML entry, rejects an SSML input over
// the size limit with ssml.ErrInputTooLarge before any segment is
// synthesized (docs/spec/ssml-contract.toml [size_limit], #1080).
func TestSSMLSynthesisRejectsOversizedInput(t *testing.T) {
	// The scales are valid so the size limit, not the scale check, rejects
	// the input.
	v := &Voice{config: &VoiceConfig{Inference: InferenceConfig{NoiseScale: 0.667, LengthScale: 1.0, NoiseW: 0.8}}}
	text := "<speak>" + strings.Repeat("a", ssml.MaxInputCodePoints) + "</speak>"
	_, err := v.Synthesize(context.Background(), text)
	if !errors.Is(err, ssml.ErrInputTooLarge) {
		t.Fatalf("Synthesize(oversized SSML) error = %v, want ssml.ErrInputTooLarge", err)
	}

	called := false
	_, err = synthesizeSSML(context.Background(), text, 1000, 0, func(string, float32) (*SynthesisResult, error) {
		called = true
		return &SynthesisResult{SampleRate: 1000}, nil
	})
	if !errors.Is(err, ssml.ErrInputTooLarge) || called {
		t.Fatalf("synthesizeSSML(oversized SSML) error = %v, called = %v", err, called)
	}
}

// A <break> is round(sample_rate * ms / 1000) samples with round half to
// even, as Python's _synthesize_ssml_segments and C# / WASM do
// (docs/spec/ssml-contract.toml). Checked through Voice.Synthesize, the
// public SSML entry; a break-only document needs no model. Sentence silence
// is set to 0 so only the break is counted.
func TestSSMLSynthesisBreakSamplesRoundHalfToEven(t *testing.T) {
	v := &Voice{config: &VoiceConfig{
		Audio:     AudioConfig{SampleRate: 22050},
		Inference: InferenceConfig{NoiseScale: 0.667, LengthScale: 1.0, NoiseW: 0.8},
	}}
	for _, tc := range []struct {
		ms   int
		want int
	}{
		{10, 220},  // 220.5 -> 220
		{30, 662},  // 661.5 -> 662
		{50, 1102}, // 1102.5 -> 1102
		{1000, 22050},
	} {
		want := tc.want
		text := `<speak><break time="` + strconv.Itoa(tc.ms) + `ms"/></speak>`
		result, err := v.Synthesize(context.Background(), text, WithSentenceSilence(0))
		if err != nil {
			t.Fatalf("Synthesize(%q): %v", text, err)
		}
		if len(result.Audio) != want {
			t.Errorf("%d ms at 22050 Hz: %d samples, want %d", tc.ms, len(result.Audio), want)
		}
	}
}
