//go:build integration

package piperplus

import (
	"context"
	"math"
	"testing"
)

// canonicalVowelIDs is `^ a _ i _ u _ e _ o _ $` in the multilingual test
// model (same fixture as tests/scripts/test_cpp_cli_phoneme_ids.py).
var canonicalVowelIDs = []int64{1, 10, 0, 11, 0, 12, 0, 13, 0, 14, 0, 2}

// longestZeroRun returns the length of the longest run of exactly-zero
// samples. Model output practically never holds a long run of exact zeros,
// while inserted phoneme silence is filled with them.
func longestZeroRun(audio []int16) int {
	best, cur := 0, 0
	for _, s := range audio {
		if s == 0 {
			cur++
			if cur > best {
				best = cur
			}
		} else {
			cur = 0
		}
	}
	return best
}

func vowelRequest() *SynthesisRequest {
	return &SynthesisRequest{
		PhonemeIDs:  append([]int64(nil), canonicalVowelIDs...),
		NoiseScale:  0,
		LengthScale: 1.0,
		NoiseW:      0,
	}
}

// Issue #1032: WithPhonemeSilenceLoad (what the CLI's --phoneme-silence sets)
// must reach the audio of SynthesizeFromIDs, the CLI's JSONL path.
func TestVoice_PhonemeSilenceLoad_LengthensIDAudio(t *testing.T) {
	modelPath := testModelPath(t)
	ctx := context.Background()

	plain, err := LoadVoice(ctx, modelPath)
	if err != nil {
		t.Fatalf("LoadVoice failed: %v", err)
	}
	defer plain.Close()
	base, err := plain.SynthesizeFromIDs(ctx, vowelRequest())
	if err != nil {
		t.Fatalf("SynthesizeFromIDs (no silence) failed: %v", err)
	}

	const seconds = 0.5
	silenced, err := LoadVoice(ctx, modelPath, WithPhonemeSilenceLoad(map[string]float64{"a": seconds}))
	if err != nil {
		t.Fatalf("LoadVoice with phoneme silence failed: %v", err)
	}
	defer silenced.Close()
	got, err := silenced.SynthesizeFromIDs(ctx, vowelRequest())
	if err != nil {
		t.Fatalf("SynthesizeFromIDs (silence) failed: %v", err)
	}

	gap := int(math.Round(seconds * float64(got.SampleRate)))
	if len(got.Audio) <= len(base.Audio)+gap/2 {
		t.Errorf("phoneme silence did not lengthen audio: base=%d samples, with silence=%d samples (gap %d)",
			len(base.Audio), len(got.Audio), gap)
	}
	if run := longestZeroRun(got.Audio); run < gap {
		t.Errorf("longest zero run = %d samples, want >= %d (the requested silence)", run, gap)
	}
}

// A per-request map (WithPhonemeSilence / SynthesisRequest.PhonemeSilence)
// must also take effect, and must override the load-time default.
func TestVoice_PhonemeSilence_PerRequestOverridesLoadDefault(t *testing.T) {
	modelPath := testModelPath(t)
	ctx := context.Background()

	voice, err := LoadVoice(ctx, modelPath, WithPhonemeSilenceLoad(map[string]float64{"a": 0.5}))
	if err != nil {
		t.Fatalf("LoadVoice failed: %v", err)
	}
	defer voice.Close()

	disabled := vowelRequest()
	disabled.PhonemeSilence = map[string]float64{} // non-nil empty map: no silence
	off, err := voice.SynthesizeFromIDs(ctx, disabled)
	if err != nil {
		t.Fatalf("SynthesizeFromIDs (override off) failed: %v", err)
	}
	if run := longestZeroRun(off.Audio); run >= off.SampleRate/4 {
		t.Errorf("empty per-request map should disable the load default; zero run = %d samples", run)
	}

	longer := vowelRequest()
	longer.PhonemeSilence = map[string]float64{"a": 1.0}
	on, err := voice.SynthesizeFromIDs(ctx, longer)
	if err != nil {
		t.Fatalf("SynthesizeFromIDs (override 1.0s) failed: %v", err)
	}
	if run := longestZeroRun(on.Audio); run < on.SampleRate {
		t.Errorf("per-request 1.0s silence: zero run = %d samples, want >= %d", run, on.SampleRate)
	}
}

// Text synthesis (the CLI's --text and batch text lines) must apply it too.
func TestVoice_Synthesize_WithPhonemeSilence(t *testing.T) {
	modelPath := testModelPath(t)
	ctx := context.Background()

	voice, err := LoadVoice(ctx, modelPath)
	if err != nil {
		t.Fatalf("LoadVoice failed: %v", err)
	}
	defer voice.Close()

	const text = "hello world, this is a test"
	opts := []SynthesisOption{WithLanguage("en"), WithNoiseScale(0), WithNoiseW(0)}
	base, err := voice.Synthesize(ctx, text, opts...)
	if err != nil {
		t.Fatalf("Synthesize failed: %v", err)
	}

	const seconds = 0.5
	got, err := voice.Synthesize(ctx, text, append(opts, WithPhonemeSilence(map[string]float64{" ": seconds}))...)
	if err != nil {
		t.Fatalf("Synthesize with phoneme silence failed: %v", err)
	}
	gap := int(math.Round(seconds * float64(got.SampleRate)))
	if len(got.Audio) <= len(base.Audio)+gap/2 {
		t.Errorf("phoneme silence did not lengthen text audio: base=%d, with silence=%d", len(base.Audio), len(got.Audio))
	}
	if run := longestZeroRun(got.Audio); run < gap {
		t.Errorf("longest zero run = %d samples, want >= %d", run, gap)
	}
	if got.Durations != nil {
		t.Error("segmented phoneme-silence output must not report a single duration tensor")
	}
}
