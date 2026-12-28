package main

// The non-streaming text paths of the CLI (--text, --batch text lines,
// JSONL "text" entries) write Voice.Synthesize's audio as it is (#1503):
// the library reads plain text one sentence at a time and ends every
// sentence, the last included, with --sentence-silence
// (docs/spec/streaming-api-contract.toml [non_streaming]; the library side
// is tested in piperplus/synthesize_sentences_test.go). Before #1503 the
// CLI appended --sentence-silence once after the whole utterance; adding it
// again now would double the last sentence's silence. A phoneme_ids entry
// is one utterance and still gets --sentence-silence from the CLI.
//
// --output-timing places each sentence's phonemes at the PCM samples before
// its speech (docs/spec/phoneme-timing-contract.toml [concatenation]).

import (
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/ayutaz/piper-plus/src/go/piperplus"
)

// fakeCLIVoice stands in for *piperplus.Voice in the CLI modes. Synthesize
// returns result for any text and records the text and the resolved
// options; SynthesizeFromIDs returns ids.
type fakeCLIVoice struct {
	cfg     *piperplus.VoiceConfig
	result  *piperplus.SynthesisResult
	ids     *piperplus.SynthesisResult
	texts   []string
	options []piperplus.SynthesisOptions
}

func (f *fakeCLIVoice) Synthesize(_ context.Context, text string, opts ...piperplus.SynthesisOption) (*piperplus.SynthesisResult, error) {
	f.texts = append(f.texts, text)
	f.options = append(f.options, piperplus.ResolveSynthesisOptions(f.cfg, opts...))
	r := *f.result
	return &r, nil
}

func (f *fakeCLIVoice) SynthesizeFromIDs(context.Context, *piperplus.SynthesisRequest) (*piperplus.SynthesisResult, error) {
	r := *f.ids
	return &r, nil
}

func (f *fakeCLIVoice) SynthesizeStream(context.Context, string, piperplus.AudioSink, ...piperplus.SynthesisOption) error {
	panic("the non-streaming path must not stream")
}

func (f *fakeCLIVoice) Config() *piperplus.VoiceConfig                 { return f.cfg }
func (f *fakeCLIVoice) ResolveInputLanguageID(id int64) (int64, error) { return id, nil }
func (f *fakeCLIVoice) ResolveInputLanguageCode(string) (int64, error) { return 0, nil }
func (f *fakeCLIVoice) DurationsUnavailable() error                    { return nil }

const nonStreamRate = 22050

// twoSentenceResult is what Voice.Synthesize returns for a two-sentence
// text with sentence silence seconds: per sentence 5 samples of speech
// (value 1, then 2) and the silence, with each sentence's alignment.
func twoSentenceResult(seconds float64) *piperplus.SynthesisResult {
	silence := int(seconds * nonStreamRate)
	var audio []int16
	var spans []piperplus.SentenceSpan
	for k := int16(1); k <= 2; k++ {
		spans = append(spans, piperplus.SentenceSpan{
			Offset:     len(audio),
			Length:     5,
			Durations:  []float32{1, 2, 3},
			PhonemeIDs: []int64{1, 10, 11},
		})
		audio = append(audio, k, k, k, k, k)
		audio = append(audio, make([]int16, silence)...)
	}
	return &piperplus.SynthesisResult{Audio: audio, SampleRate: nonStreamRate, Sentences: spans}
}

func newFakeCLIVoice(result *piperplus.SynthesisResult) *fakeCLIVoice {
	return &fakeCLIVoice{
		cfg: &piperplus.VoiceConfig{
			Audio:        piperplus.AudioConfig{SampleRate: nonStreamRate, HopSize: 256},
			PhonemeIDMap: map[string][]int64{"^": {1}, "a": {10}, "b": {11}},
			Inference:    piperplus.InferenceConfig{NoiseScale: 0.667, LengthScale: 1, NoiseW: 0.8},
		},
		result: result,
	}
}

// setCLIFlags sets the flag globals for one run and restores them after.
func setCLIFlags(t *testing.T, text, dir, timing string, silence float64) {
	t.Helper()
	saved := []any{textInput, outputDir, outputFile, timingOutput, timingFormat, streaming, outputRaw, sentenceSilence, batchFile}
	t.Cleanup(func() {
		textInput, outputDir, outputFile = saved[0].(string), saved[1].(string), saved[2].(string)
		timingOutput, timingFormat = saved[3].(string), saved[4].(string)
		streaming, outputRaw = saved[5].(bool), saved[6].(bool)
		sentenceSilence, batchFile = saved[7].(float64), saved[8].(string)
	})
	textInput, outputDir, outputFile = text, dir, ""
	timingOutput, timingFormat = timing, "json"
	streaming, outputRaw = false, false
	sentenceSilence = silence
}

func readWAVSamples(t *testing.T, path string) []int16 {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	if len(data) < 44 {
		t.Fatalf("%s is %d bytes", path, len(data))
	}
	return pcmInt16(t, data[44:])
}

func equalSamples(a, b []int16) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func quietLogger() *slog.Logger { return slog.New(slog.NewTextHandler(io.Discard, nil)) }

// --text: one Voice.Synthesize call with the whole text and
// --sentence-silence, its audio written as it is.
func TestRunTextMode_WritesSynthesizeAudioWithoutAddedSilence(t *testing.T) {
	dir := t.TempDir()
	setCLIFlags(t, "Hello. World!", dir, "", 0.2)
	fake := newFakeCLIVoice(twoSentenceResult(0.2))

	if err := runTextMode(context.Background(), fake, quietLogger()); err != nil {
		t.Fatalf("runTextMode: %v", err)
	}

	if len(fake.texts) != 1 || fake.texts[0] != "Hello. World!" {
		t.Fatalf("Synthesize got %q, want the whole text once", fake.texts)
	}
	if got := fake.options[0].SentenceSilence; got != 0.2 {
		t.Errorf("Synthesize got sentence silence %v, want --sentence-silence 0.2", got)
	}
	got := readWAVSamples(t, filepath.Join(dir, "output.wav"))
	if want := fake.result.Audio; !equalSamples(got, want) {
		t.Errorf("output.wav has %d samples, want Voice.Synthesize's %d (no silence added by the CLI)", len(got), len(want))
	}
}

// --batch: a text line is Voice.Synthesize's audio as it is; a phoneme_ids
// line (one utterance) still ends with --sentence-silence.
func TestRunBatchMode_TextLineWrittenAsSynthesized(t *testing.T) {
	dir := t.TempDir()
	setCLIFlags(t, "", dir, "", 0.2)
	batch := filepath.Join(t.TempDir(), "batch.txt")
	if err := os.WriteFile(batch, []byte("Hello. World!\n{\"text\": \"One. Two.\"}\n{\"phoneme_ids\": [1, 10, 2]}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	batchFile = batch
	fake := newFakeCLIVoice(twoSentenceResult(0.2))
	fake.ids = &piperplus.SynthesisResult{Audio: []int16{9, 9, 9}, SampleRate: nonStreamRate}

	if err := runBatchMode(context.Background(), fake, quietLogger()); err != nil {
		t.Fatalf("runBatchMode: %v", err)
	}

	if len(fake.texts) != 2 || fake.texts[0] != "Hello. World!" || fake.texts[1] != "One. Two." {
		t.Fatalf("Synthesize got %q", fake.texts)
	}
	for _, name := range []string{"line_001.wav", "line_002.wav"} {
		if got := readWAVSamples(t, filepath.Join(dir, name)); !equalSamples(got, fake.result.Audio) {
			t.Errorf("%s has %d samples, want Voice.Synthesize's %d", name, len(got), len(fake.result.Audio))
		}
	}
	got := readWAVSamples(t, filepath.Join(dir, "line_003.wav"))
	if want := 3 + int(0.2*nonStreamRate); len(got) != want {
		t.Errorf("phoneme_ids line has %d samples, want %d (the utterance and --sentence-silence)", len(got), want)
	}
}

// --output-timing: the second sentence's phonemes start after the first
// sentence's audio and silence; the total is the whole output.
func TestRunTextMode_TimingOffsetsFollowEmittedSamples(t *testing.T) {
	dir := t.TempDir()
	timingPath := filepath.Join(dir, "timing.json")
	setCLIFlags(t, "Hello. World!", dir, timingPath, 0.2)
	fake := newFakeCLIVoice(twoSentenceResult(0.2))

	if err := runTextMode(context.Background(), fake, quietLogger()); err != nil {
		t.Fatalf("runTextMode: %v", err)
	}

	data, err := os.ReadFile(timingPath)
	if err != nil {
		t.Fatalf("read timing: %v", err)
	}
	var timing piperplus.TimingResult
	if err := json.Unmarshal(data, &timing); err != nil {
		t.Fatalf("decode timing: %v", err)
	}
	// Per sentence: BOS (dropped), a (1 frame... from cursor 1), b.
	frameMs := 256.0 / nonStreamRate * 1000
	secondMs := float64(5+int(0.2*nonStreamRate)) / nonStreamRate * 1000
	want := []piperplus.PhonemeTimingInfo{
		{Phoneme: "a", StartMs: 1 * frameMs, EndMs: 3 * frameMs},
		{Phoneme: "b", StartMs: 3 * frameMs, EndMs: 6 * frameMs},
		{Phoneme: "a", StartMs: secondMs + 1*frameMs, EndMs: secondMs + 3*frameMs},
		{Phoneme: "b", StartMs: secondMs + 3*frameMs, EndMs: secondMs + 6*frameMs},
	}
	if len(timing.Phonemes) != len(want) {
		t.Fatalf("timing has %d entries %+v, want %d", len(timing.Phonemes), timing.Phonemes, len(want))
	}
	for i, w := range want {
		g := timing.Phonemes[i]
		if g.Phoneme != w.Phoneme || math.Abs(g.StartMs-w.StartMs) > 1e-6 || math.Abs(g.EndMs-w.EndMs) > 1e-6 {
			t.Errorf("entry %d = %+v, want %s %.6f-%.6f", i, g, w.Phoneme, w.StartMs, w.EndMs)
		}
	}
	if wantTotal := float64(len(fake.result.Audio)) / nonStreamRate * 1000; math.Abs(timing.TotalDurationMs-wantTotal) > 1e-6 {
		t.Errorf("total_duration_ms = %v, want %v (the output, last silence included)", timing.TotalDurationMs, wantTotal)
	}
}

// A sentence without durations leaves the whole result without timing.
func TestWriteTimingFile_NoTimingWhenASentenceLacksDurations(t *testing.T) {
	dir := t.TempDir()
	timingPath := filepath.Join(dir, "timing.json")
	setCLIFlags(t, "", dir, timingPath, 0.2)
	result := twoSentenceResult(0.2)
	result.Sentences[1].Durations = nil
	fake := newFakeCLIVoice(result)

	if err := writeTimingFile(result, fake, quietLogger(), timingPath); err != nil {
		t.Fatalf("writeTimingFile: %v", err)
	}
	if _, err := os.Stat(timingPath); !os.IsNotExist(err) {
		t.Errorf("timing written for a result with a sentence without durations (stat err %v)", err)
	}
}
