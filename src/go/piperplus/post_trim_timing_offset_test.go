package piperplus

// One inference's phoneme timing points into the audio the caller gets for
// it, AFTER the post-trims (docs/spec/phoneme-timing-contract.toml
// [calculation.post_trim_offset], Issue #1447). The walk runs over the IDs
// the model was fed (Strategy A padding included) and their durations, and
// every entry is shifted by
// (unit_offset_samples - front_trim_samples) / sample_rate * 1000 ms, where
// front_trim_samples is what the Strategy A durations-based trim cut from
// the START of the model's audio (BOS and the front pads). Before #1447 the
// trim's front cut was not subtracted, so the entries of a padded short
// sentence were late by that cut (19-85 ms).
//
// The cases are tests/fixtures/phoneme_timing/post_trim_offset_cases.json
// (scripts/regenerate_post_trim_timing_fixture.py, computed from the formula
// independently of any runtime). The fake model stands in for the ONNX
// session only: it is the Voice's inferHook running the engine's own
// padPhonemeIDs and finishSynthesis (the code OnnxEngine.Synthesize runs
// before and after the session) on model audio of
// expected.model_audio_samples samples and the case's durations. Unit
// offset 0 goes through SynthesizeFromIDs; Strategy C's 300 ms (6615) and a
// later sentence go through Synthesize's plain-text path, so the offset
// comes from the production concatenation.

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ayutaz/piper-plus/src/go/phonemize"
)

type postTrimTimingEntry struct {
	PhonemeID  int64   `json:"phoneme_id"`
	StartMs    float64 `json:"start_ms"`
	EndMs      float64 `json:"end_ms"`
	DurationMs float64 `json:"duration_ms"`
}

type postTrimTimingCase struct {
	Name   string `json:"name"`
	Inputs struct {
		PhonemeIDs        []int64   `json:"phoneme_ids"`
		Durations         []float32 `json:"durations"`
		SampleRate        int       `json:"sample_rate"`
		HopLength         int       `json:"hop_length"`
		UnitOffsetSamples int       `json:"unit_offset_samples"`
	} `json:"inputs"`
	Expected struct {
		PhonemeIDsFed     []int64               `json:"phoneme_ids_fed"`
		WasPadded         bool                  `json:"was_padded"`
		ModelAudioSamples int                   `json:"model_audio_samples"`
		FrontTrimSamples  int                   `json:"front_trim_samples"`
		UnitAudioSamples  int                   `json:"unit_audio_samples"`
		Entries           []postTrimTimingEntry `json:"entries"`
		UnitStartMs       float64               `json:"unit_start_ms"`
	} `json:"expected"`
}

type postTrimTimingFixture struct {
	ToleranceMs float64              `json:"tolerance_ms"`
	Cases       []postTrimTimingCase `json:"cases"`
}

// postTrimTimingFixturePath is the fixture of [calculation.post_trim_offset].
const postTrimTimingFixturePath = "tests/fixtures/phoneme_timing/post_trim_offset_cases.json"

func loadPostTrimTimingFixture(t *testing.T) postTrimTimingFixture {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("..", "..", "..", filepath.FromSlash(postTrimTimingFixturePath)))
	if err != nil {
		t.Fatalf("read %s: %v", postTrimTimingFixturePath, err)
	}
	var fx postTrimTimingFixture
	if err := json.Unmarshal(raw, &fx); err != nil {
		t.Fatalf("decode %s: %v", postTrimTimingFixturePath, err)
	}
	if len(fx.Cases) == 0 || fx.ToleranceMs <= 0 {
		t.Fatalf("%s: %d cases, tolerance %v", postTrimTimingFixturePath, len(fx.Cases), fx.ToleranceMs)
	}
	return fx
}

// postTrimSentenceSilence is the sentence silence of the later-unit cases.
const postTrimSentenceSilence = 0.2

// postTrimFirstSentenceSamples is the audio of the sentence before the
// fixture's sentence in the later-unit cases; with postTrimSentenceSilence
// after it, it puts the fixture's sentence at its unit_offset_samples.
func postTrimFirstSentenceSamples(c postTrimTimingCase) int {
	return c.Inputs.UnitOffsetSamples - int(postTrimSentenceSilence*float64(c.Inputs.SampleRate))
}

// postTrimTimingVoice is a Voice whose phonemizer reads "Hai." as the
// case's body (one letter per phoneme) and any other text as 20 "Z" (ID 20),
// and whose model is the fake described at the top of the file.
func postTrimTimingVoice(t *testing.T, c postTrimTimingCase) *Voice {
	t.Helper()
	ids := c.Inputs.PhonemeIDs
	idMap := map[string][]int64{"_": {0}, "^": {1}, "$": {2}, "Z": {20}}
	var body []string
	for _, id := range ids[1 : len(ids)-1] {
		if id == 0 {
			continue // PostProcessIDs intersperses the pads
		}
		// One letter per ID: a single character is its own phoneme key.
		name := string(rune('A' + len(body)))
		idMap[name] = []int64{id}
		body = append(body, name)
	}
	engine := &OnnxEngine{
		sampleRate: c.Inputs.SampleRate,
		hopSize:    c.Inputs.HopLength,
		logger:     slog.New(slog.NewTextHandler(io.Discard, nil)),
	}
	v := &Voice{
		engine: engine,
		config: &VoiceConfig{
			Audio:         AudioConfig{SampleRate: c.Inputs.SampleRate, HopSize: c.Inputs.HopLength},
			PhonemeType:   PhonemeTypeMultilingual,
			NumLanguages:  2,
			LanguageIDMap: map[string]int64{"ja": 0, "en": 1},
			PhonemeIDMap:  idMap,
			Inference:     InferenceConfig{NoiseScale: 0.4, LengthScale: 1.0, NoiseW: 0.5},
		},
		phonemizer: postTrimStubPhonemizer{body: body},
	}
	v.inferHook = func(_ context.Context, req *SynthesisRequest) (*SynthesisResult, error) {
		fed, wasPadded, frontPad, backPad := padPhonemeIDs(req.PhonemeIDs)
		if !slices.Equal(req.PhonemeIDs, ids) {
			// The sentence before the fixture's: plain audio of the length
			// that puts the fixture's sentence at its offset, no durations.
			n := postTrimFirstSentenceSamples(c)
			return engine.finishSynthesis(postTrimModelAudio(n), nil, fed, wasPadded, frontPad, backPad, 0)
		}
		if !slices.Equal(fed, c.Expected.PhonemeIDsFed) {
			t.Errorf("%s: fed %v, want %v", c.Name, fed, c.Expected.PhonemeIDsFed)
		}
		if len(c.Inputs.Durations) != len(fed) {
			t.Fatalf("%s: %d durations for %d fed ids", c.Name, len(c.Inputs.Durations), len(fed))
		}
		durations := append([]float32(nil), c.Inputs.Durations...)
		return engine.finishSynthesis(postTrimModelAudio(c.Expected.ModelAudioSamples), durations,
			fed, wasPadded, frontPad, backPad, 0)
	}
	return v
}

// postTrimModelAudio is n samples of a waveform without silence, so no
// trim but the durations-based ones changes its length.
func postTrimModelAudio(n int) []float32 {
	audio := make([]float32, n)
	for i := range audio {
		audio[i] = 0.5 + 0.25*float32(math.Sin(float64(i)/7))
	}
	return audio
}

type postTrimStubPhonemizer struct{ body []string }

func (p postTrimStubPhonemizer) PhonemizeWithProsody(text string) (*phonemize.PhonemizeResult, error) {
	tokens := p.body
	if !strings.HasPrefix(text, "Hai") {
		tokens = slices.Repeat([]string{"Z"}, 20)
	}
	return &phonemize.PhonemizeResult{
		Tokens:   append([]string(nil), tokens...),
		Prosody:  make([]*phonemize.ProsodyInfo, len(tokens)),
		EOSToken: "$",
	}, nil
}

func (postTrimStubPhonemizer) LanguageCode() string { return "en" }

// postTrimSynthesize runs the case through the production entry its unit
// offset calls for and returns the result and the span of its sentence.
func postTrimSynthesize(t *testing.T, c postTrimTimingCase) (*SynthesisResult, SentenceSpan) {
	t.Helper()
	v := postTrimTimingVoice(t, c)
	ctx := context.Background()
	strategyC := c.Inputs.SampleRate * silencePadMs / 1000
	switch c.Inputs.UnitOffsetSamples {
	case 0:
		result, err := v.SynthesizeFromIDs(ctx, &SynthesisRequest{
			PhonemeIDs:  c.Inputs.PhonemeIDs,
			NoiseScale:  0.4,
			LengthScale: 1.0,
			NoiseW:      0.5,
		})
		if err != nil {
			t.Fatalf("%s: SynthesizeFromIDs: %v", c.Name, err)
		}
		return result, result.SentenceSpans()[0]
	case strategyC:
		// A short input: Strategy C puts 300 ms before the sentence.
		result, err := v.Synthesize(ctx, "Hai.")
		if err != nil {
			t.Fatalf("%s: Synthesize: %v", c.Name, err)
		}
		spans := result.SentenceSpans()
		if len(spans) != 1 {
			t.Fatalf("%s: %d sentences, want 1", c.Name, len(spans))
		}
		return result, spans[0]
	default:
		// A sentence before it (long input: no Strategy C), then the
		// sentence silence.
		if postTrimFirstSentenceSamples(c) <= 0 {
			t.Fatalf("%s: unit offset %d is not reachable with one sentence before it", c.Name, c.Inputs.UnitOffsetSamples)
		}
		result, err := v.Synthesize(ctx, "This is the sentence before it. Hai.",
			WithSentenceSilence(postTrimSentenceSilence))
		if err != nil {
			t.Fatalf("%s: Synthesize: %v", c.Name, err)
		}
		spans := result.SentenceSpans()
		if len(spans) != 2 {
			t.Fatalf("%s: %d sentences, want 2", c.Name, len(spans))
		}
		return result, spans[1]
	}
}

// postTrimEntries is the timing a library caller builds from a span with the
// exported helpers: the walk over the fed IDs and their durations
// (DurationsToTiming), PAD / BOS / EOS dropped after it
// (DropSpecialIDEntries), then the [calculation.post_trim_offset] shift.
func postTrimEntries(t *testing.T, span SentenceSpan, sampleRate, hopLength int) []postTrimTimingEntry {
	t.Helper()
	tokens := make([]string, len(span.PhonemeIDs))
	for i, id := range span.PhonemeIDs {
		tokens[i] = fmt.Sprint(id)
	}
	timing, err := DurationsToTiming(span.Durations, tokens, sampleRate, hopLength)
	if err != nil {
		t.Fatalf("DurationsToTiming: %v", err)
	}
	DropSpecialIDEntries(timing, span.PhonemeIDs)
	if got, want := span.TimingOffset(), span.Offset-span.FrontTrimSamples; got != want {
		t.Errorf("TimingOffset() = %d, want Offset - FrontTrimSamples = %d", got, want)
	}
	offsetMs := float64(span.Offset-span.FrontTrimSamples) / float64(sampleRate) * 1000
	out := make([]postTrimTimingEntry, 0, len(timing.Phonemes))
	for _, p := range timing.Phonemes {
		var id int64
		if _, err := fmt.Sscan(p.Phoneme, &id); err != nil {
			t.Fatalf("entry name %q: %v", p.Phoneme, err)
		}
		out = append(out, postTrimTimingEntry{
			PhonemeID:  id,
			StartMs:    p.StartMs + offsetMs,
			EndMs:      p.EndMs + offsetMs,
			DurationMs: p.DurationMs,
		})
	}
	return out
}

func comparePostTrimEntries(t *testing.T, name string, got, want []postTrimTimingEntry, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d entries %+v, want %d %+v", name, len(got), got, len(want), want)
	}
	for i := range want {
		g, w := got[i], want[i]
		if g.PhonemeID != w.PhonemeID ||
			math.Abs(g.StartMs-w.StartMs) > tol ||
			math.Abs(g.EndMs-w.EndMs) > tol ||
			math.Abs(g.DurationMs-w.DurationMs) > tol {
			t.Errorf("%s: entry %d = %+v, want %+v (start off by %.6f ms)", name, i, g, w, g.StartMs-w.StartMs)
		}
	}
}

func TestPostTrimTimingOffset_FixtureThroughSynthesis(t *testing.T) {
	fx := loadPostTrimTimingFixture(t)
	for _, c := range fx.Cases {
		t.Run(c.Name, func(t *testing.T) {
			result, span := postTrimSynthesize(t, c)
			if !slices.Equal(span.PhonemeIDs, c.Expected.PhonemeIDsFed) {
				t.Errorf("span phoneme IDs %v, want the fed %v", span.PhonemeIDs, c.Expected.PhonemeIDsFed)
			}
			if span.Offset != c.Inputs.UnitOffsetSamples {
				t.Errorf("span offset %d, want unit_offset_samples %d", span.Offset, c.Inputs.UnitOffsetSamples)
			}
			if span.Length != c.Expected.UnitAudioSamples {
				t.Errorf("span length %d, want unit_audio_samples %d", span.Length, c.Expected.UnitAudioSamples)
			}
			if span.FrontTrimSamples != c.Expected.FrontTrimSamples {
				t.Errorf("span front trim %d, want front_trim_samples %d", span.FrontTrimSamples, c.Expected.FrontTrimSamples)
			}
			if c.Inputs.UnitOffsetSamples == 0 && result.FrontTrimSamples != c.Expected.FrontTrimSamples {
				t.Errorf("result front trim %d, want %d", result.FrontTrimSamples, c.Expected.FrontTrimSamples)
			}
			got := postTrimEntries(t, span, c.Inputs.SampleRate, c.Inputs.HopLength)
			comparePostTrimEntries(t, c.Name, got, c.Expected.Entries, fx.ToleranceMs)
			// Every entry lies inside the sentence's delivered audio.
			startMs := float64(span.Offset) / float64(c.Inputs.SampleRate) * 1000
			endMs := float64(span.Offset+span.Length) / float64(c.Inputs.SampleRate) * 1000
			for _, e := range got {
				if e.StartMs < startMs-fx.ToleranceMs || e.EndMs > endMs+fx.ToleranceMs {
					t.Errorf("entry %+v outside the delivered audio [%.6f, %.6f] ms", e, startMs, endMs)
				}
			}
		})
	}
}
