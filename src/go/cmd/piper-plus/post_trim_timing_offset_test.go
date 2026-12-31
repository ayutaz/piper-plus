package main

// --output-timing points every entry of a sentence into the audio the CLI
// writes for it, AFTER the post-trims (docs/spec/phoneme-timing-contract.toml
// [calculation.post_trim_offset], Issue #1447): the sentence's walk over its
// fed IDs is shifted by (Offset - FrontTrimSamples) samples, where
// FrontTrimSamples is what the Strategy A durations-based trim cut from the
// start of the model's audio. Before #1447 the CLI shifted by Offset only,
// so a padded short sentence's entries were late by the cut.
//
// The cases are tests/fixtures/phoneme_timing/post_trim_offset_cases.json.
// The library side (the engine's trim reporting FrontTrimSamples, and the
// sentence offsets) is tested in
// piperplus/post_trim_timing_offset_test.go; here the fake voice returns
// the result the library gives for the case, and the CLI writes the timing
// file through runTextMode (--text, a result with Sentences) and, for a
// single inference, writeTimingFile with the top-level alignment (as from
// SynthesizeFromIDs, a JSONL phoneme_ids line).

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/ayutaz/piper-plus/src/go/piperplus"
)

type cliPostTrimEntry struct {
	PhonemeID  int64   `json:"phoneme_id"`
	StartMs    float64 `json:"start_ms"`
	EndMs      float64 `json:"end_ms"`
	DurationMs float64 `json:"duration_ms"`
}

type cliPostTrimCase struct {
	Name   string `json:"name"`
	Inputs struct {
		Durations         []float32 `json:"durations"`
		SampleRate        int       `json:"sample_rate"`
		HopLength         int       `json:"hop_length"`
		UnitOffsetSamples int       `json:"unit_offset_samples"`
	} `json:"inputs"`
	Expected struct {
		PhonemeIDsFed    []int64            `json:"phoneme_ids_fed"`
		FrontTrimSamples int                `json:"front_trim_samples"`
		UnitAudioSamples int                `json:"unit_audio_samples"`
		Entries          []cliPostTrimEntry `json:"entries"`
	} `json:"expected"`
}

func loadCLIPostTrimCases(t *testing.T) ([]cliPostTrimCase, float64) {
	t.Helper()
	path := filepath.Join("..", "..", "..", "..", "tests", "fixtures", "phoneme_timing", "post_trim_offset_cases.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	var fx struct {
		ToleranceMs float64           `json:"tolerance_ms"`
		Cases       []cliPostTrimCase `json:"cases"`
	}
	if err := json.Unmarshal(raw, &fx); err != nil {
		t.Fatalf("decode fixture: %v", err)
	}
	if len(fx.Cases) == 0 || fx.ToleranceMs <= 0 {
		t.Fatalf("fixture: %d cases, tolerance %v", len(fx.Cases), fx.ToleranceMs)
	}
	return fx.Cases, fx.ToleranceMs
}

// cliPostTrimVoice names every fed ID "i<id>" (PAD / BOS / EOS as "_" / "^"
// / "$"), so the entries can be read back as IDs.
func cliPostTrimVoice(c cliPostTrimCase, result *piperplus.SynthesisResult) *fakeCLIVoice {
	idMap := map[string][]int64{"_": {0}, "^": {1}, "$": {2}}
	for _, id := range c.Expected.PhonemeIDsFed {
		if !piperplus.IsSpecialPhonemeID(id) {
			idMap[fmt.Sprintf("i%d", id)] = []int64{id}
		}
	}
	fake := newFakeCLIVoice(result)
	fake.cfg.Audio = piperplus.AudioConfig{SampleRate: c.Inputs.SampleRate, HopSize: c.Inputs.HopLength}
	fake.cfg.PhonemeIDMap = idMap
	return fake
}

func readCLIPostTrimEntries(t *testing.T, path string) []cliPostTrimEntry {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read timing: %v", err)
	}
	var timing piperplus.TimingResult
	if err := json.Unmarshal(data, &timing); err != nil {
		t.Fatalf("decode timing: %v", err)
	}
	out := make([]cliPostTrimEntry, 0, len(timing.Phonemes))
	for _, p := range timing.Phonemes {
		id, err := strconv.ParseInt(strings.TrimPrefix(p.Phoneme, "i"), 10, 64)
		if err != nil {
			t.Fatalf("entry %+v: %v", p, err)
		}
		out = append(out, cliPostTrimEntry{PhonemeID: id, StartMs: p.StartMs, EndMs: p.EndMs, DurationMs: p.DurationMs})
	}
	return out
}

func compareCLIPostTrimEntries(t *testing.T, got, want []cliPostTrimEntry, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%d entries %+v, want %d %+v", len(got), got, len(want), want)
	}
	for i := range want {
		g, w := got[i], want[i]
		if g.PhonemeID != w.PhonemeID ||
			math.Abs(g.StartMs-w.StartMs) > tol ||
			math.Abs(g.EndMs-w.EndMs) > tol ||
			math.Abs(g.DurationMs-w.DurationMs) > tol {
			t.Errorf("entry %d = %+v, want %+v (start off by %.6f ms)", i, g, w, g.StartMs-w.StartMs)
		}
	}
}

func TestOutputTiming_PostTrimOffsetFixture(t *testing.T) {
	cases, tol := loadCLIPostTrimCases(t)
	for _, c := range cases {
		durations := append([]float32(nil), c.Inputs.Durations...)
		fed := append([]int64(nil), c.Expected.PhonemeIDsFed...)
		audioLen := c.Inputs.UnitOffsetSamples + c.Expected.UnitAudioSamples

		t.Run(c.Name+"/text", func(t *testing.T) {
			dir := t.TempDir()
			timingPath := filepath.Join(dir, "timing.json")
			setCLIFlags(t, "Hai.", dir, timingPath, 0)
			result := &piperplus.SynthesisResult{
				Audio:      make([]int16, audioLen),
				SampleRate: c.Inputs.SampleRate,
				Sentences: []piperplus.SentenceSpan{{
					Offset:           c.Inputs.UnitOffsetSamples,
					Length:           c.Expected.UnitAudioSamples,
					Durations:        durations,
					PhonemeIDs:       fed,
					FrontTrimSamples: c.Expected.FrontTrimSamples,
				}},
			}
			if err := runTextMode(context.Background(), cliPostTrimVoice(c, result), quietLogger()); err != nil {
				t.Fatalf("runTextMode: %v", err)
			}
			compareCLIPostTrimEntries(t, readCLIPostTrimEntries(t, timingPath), c.Expected.Entries, tol)
		})

		if c.Inputs.UnitOffsetSamples != 0 {
			continue // a single inference starts the output
		}
		t.Run(c.Name+"/single_inference", func(t *testing.T) {
			dir := t.TempDir()
			timingPath := filepath.Join(dir, "timing.json")
			setCLIFlags(t, "", dir, timingPath, 0)
			result := &piperplus.SynthesisResult{
				Audio:            make([]int16, audioLen),
				SampleRate:       c.Inputs.SampleRate,
				Durations:        durations,
				PhonemeIDs:       fed,
				FrontTrimSamples: c.Expected.FrontTrimSamples,
			}
			fake := cliPostTrimVoice(c, result)
			if err := writeTimingFile(result, fake, quietLogger(), timingPath); err != nil {
				t.Fatalf("writeTimingFile: %v", err)
			}
			compareCLIPostTrimEntries(t, readCLIPostTrimEntries(t, timingPath), c.Expected.Entries, tol)
		})
	}
}
