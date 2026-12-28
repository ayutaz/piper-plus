package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ayutaz/piper-plus/src/go/piperplus"
)

// fakeStreamer stands in for *piperplus.Voice: each "sentence" is written to
// the sink as one chunk, and before writing the next one it records how many
// bytes the output already holds, so the test sees whether a sentence
// reached stdout before the next sentence was synthesized.
type fakeStreamer struct {
	out       *bytes.Buffer
	chunks    [][]int16
	rate      int
	seenBytes []int
	text      string
	opts      int
}

func (f *fakeStreamer) SynthesizeStream(_ context.Context, text string, sink piperplus.AudioSink, opts ...piperplus.SynthesisOption) error {
	f.text, f.opts = text, len(opts)
	for _, c := range f.chunks {
		f.seenBytes = append(f.seenBytes, f.out.Len())
		if err := sink.WriteAudio(c, f.rate); err != nil {
			return err
		}
	}
	return sink.Close()
}

func pcmInt16(t *testing.T, b []byte) []int16 {
	t.Helper()
	if len(b)%2 != 0 {
		t.Fatalf("raw PCM has an odd byte count %d", len(b))
	}
	out := make([]int16, len(b)/2)
	for i := range out {
		out[i] = int16(binary.LittleEndian.Uint16(b[2*i:]))
	}
	return out
}

// TestStreamText_WritesEachSentenceBeforeTheNext checks the --streaming
// output path (Issue #1089): every chunk SynthesizeStream hands over reaches
// the output, as raw PCM int16 LE without a WAV header, before the next
// sentence is synthesized, and the stream ends with --sentence-silence.
func TestStreamText_WritesEachSentenceBeforeTheNext(t *testing.T) {
	saved := sentenceSilence
	t.Cleanup(func() { sentenceSilence = saved })
	sentenceSilence = 0.01

	var out bytes.Buffer
	fake := &fakeStreamer{out: &out, rate: 22050, chunks: [][]int16{{1, 2, 3}, {4, 5}, {-6}}}
	if err := streamText(context.Background(), fake, &out, "One. Two. Three.", piperplus.WithSentenceSilence(0.01)); err != nil {
		t.Fatalf("streamText: %v", err)
	}

	if fake.text != "One. Two. Three." || fake.opts != 1 {
		t.Errorf("SynthesizeStream got text %q and %d options", fake.text, fake.opts)
	}
	// Bytes already written when chunk k was about to be written.
	if want := []int{0, 6, 10}; !equalInts(fake.seenBytes, want) {
		t.Errorf("output size before each chunk = %v, want %v (each sentence written as it arrives)", fake.seenBytes, want)
	}
	got := pcmInt16(t, out.Bytes())
	silence := int(sentenceSilence * 22050)
	want := append([]int16{1, 2, 3, 4, 5, -6}, make([]int16, silence)...)
	if len(got) != len(want) {
		t.Fatalf("wrote %d samples, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("sample %d = %d, want %d", i, got[i], want[i])
		}
	}
	if bytes.HasPrefix(out.Bytes(), []byte("RIFF")) {
		t.Error("raw PCM output starts with a WAV header")
	}
}

// TestStreamText_NoSentenceNoSilence: blank input writes nothing at all.
func TestStreamText_NoSentenceNoSilence(t *testing.T) {
	var out bytes.Buffer
	fake := &fakeStreamer{out: &out, rate: 22050}
	if err := streamText(context.Background(), fake, &out, "  "); err != nil {
		t.Fatalf("streamText: %v", err)
	}
	if out.Len() != 0 {
		t.Errorf("wrote %d bytes for blank input, want 0", out.Len())
	}
}

// TestStreamText_SSMLGetsNoTrailingSilence: an SSML document is one chunk
// that the library already ends with the sentence silence
// (docs/spec/ssml-contract.toml [synthesis], sentence_silence_added_by =
// "library"; #1080), so --streaming adds none after it, as the
// non-streaming output does not.
func TestStreamText_SSMLGetsNoTrailingSilence(t *testing.T) {
	saved := sentenceSilence
	t.Cleanup(func() { sentenceSilence = saved })
	sentenceSilence = 0.01

	var out bytes.Buffer
	fake := &fakeStreamer{out: &out, rate: 22050, chunks: [][]int16{{1, 2, 3}}}
	if err := streamText(context.Background(), fake, &out, "<speak>One.</speak>"); err != nil {
		t.Fatalf("streamText: %v", err)
	}
	got := pcmInt16(t, out.Bytes())
	if want := []int16{1, 2, 3}; len(got) != len(want) {
		t.Fatalf("wrote %d samples after SSML, want %d (no CLI silence after SSML)", len(got), len(want))
	}
}

func equalInts(a, b []int) bool {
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

func TestCheckStreamingFlags(t *testing.T) {
	changed := func(names ...string) func(string) bool {
		return func(name string) bool {
			for _, n := range names {
				if n == name {
					return true
				}
			}
			return false
		}
	}
	if err := checkStreamingFlags(true, changed()); err != nil {
		t.Errorf("--streaming alone: %v", err)
	}
	// --output-raw is allowed: --streaming wins (rule 3).
	if err := checkStreamingFlags(true, changed("output-raw")); err != nil {
		t.Errorf("--streaming with --output-raw: %v", err)
	}
	for _, flag := range []string{"--output-file", "--output-dir", "--output-timing"} {
		name := strings.TrimPrefix(flag, "--")
		if err := checkStreamingFlags(false, changed(name)); err != nil {
			t.Errorf("%s alone: %v", flag, err)
		}
		err := checkStreamingFlags(true, changed(name))
		if err == nil || !strings.HasPrefix(err.Error(), "--streaming cannot be combined with "+flag) {
			t.Errorf("--streaming with %s: got %v, want a rejection naming %s", flag, err, flag)
		}
	}
}

// resetStreamingCLIState clears the flags these tests set. Flag values and
// their Changed marks persist across Execute calls in one test binary, and
// a Changed --output-dir left by another test would make --streaming fail.
func resetStreamingCLIState(t *testing.T) {
	t.Helper()
	for _, name := range []string{"streaming", "output-raw", "output-file", "output-dir", "output-timing", "text", "model"} {
		f := rootCmd.Flags().Lookup(name)
		if f == nil {
			f = rootCmd.PersistentFlags().Lookup(name)
		}
		if f == nil {
			t.Fatalf("flag --%s is not defined", name)
		}
		if err := f.Value.Set(f.DefValue); err != nil {
			t.Fatalf("reset --%s: %v", name, err)
		}
		f.Changed = false
	}
}

// runStreamingCLI runs the root command with args and no default model, so
// a rejection seen here came before any model was resolved or loaded.
func runStreamingCLI(t *testing.T, args ...string) error {
	t.Helper()
	t.Setenv("PIPER_PLUS_DEFAULT_MODEL", "")
	resetStreamingCLIState(t)
	rootCmd.SetArgs(args)
	t.Cleanup(func() {
		rootCmd.SetArgs(nil)
		resetStreamingCLIState(t)
	})
	return rootCmd.Execute()
}

// TestRootCmd_RejectsStreamingWithOutputFlags (rule 5 of #1089): an
// explicit --output-file, --output-dir or --output-timing is rejected with
// --streaming before any model is loaded (the model path given does not
// exist, so a later check would fail differently), with a message that
// starts with "--streaming cannot be combined with --<flag>". An explicit
// value equal to the default (--output-dir .) is rejected too.
func TestRootCmd_RejectsStreamingWithOutputFlags(t *testing.T) {
	for _, tc := range []struct{ flag, value string }{
		{"--output-file", "out.wav"},
		{"--output-file", "-"},
		{"--output-dir", "out"},
		{"--output-dir", "."},
		{"--output-timing", "timing.json"},
	} {
		t.Run(tc.flag+"="+tc.value, func(t *testing.T) {
			err := runStreamingCLI(t, "--streaming", tc.flag, tc.value,
				"--model", filepath.Join(t.TempDir(), "missing.onnx"), "--text", "Hello.")
			want := "--streaming cannot be combined with " + tc.flag
			if err == nil || !strings.HasPrefix(err.Error(), want) {
				t.Fatalf("got %v, want an error starting with %q", err, want)
			}
		})
	}
}

// TestRootCmd_StreamingAcceptsDefaultsAndOutputRaw: the default
// --output-dir (".", not given) is not a reason to reject, and --output-raw
// is allowed with --streaming (rule 3). Both runs get as far as the model
// check.
func TestRootCmd_StreamingAcceptsDefaultsAndOutputRaw(t *testing.T) {
	for _, args := range [][]string{
		{"--streaming", "--text", "Hello."},
		{"--streaming", "--output-raw", "--text", "Hello."},
	} {
		t.Run(strings.Join(args, " "), func(t *testing.T) {
			err := runStreamingCLI(t, args...)
			if err == nil || !strings.Contains(err.Error(), "model path required") {
				t.Fatalf("got %v, want to reach the model check", err)
			}
		})
	}
}

// fakeJSONLStreamer is fakeStreamer that also takes phoneme_ids.
type fakeJSONLStreamer struct {
	fakeStreamer
	streamCalls int
	idCalls     int
	idAudio     []int16
	req         *piperplus.SynthesisRequest
}

func (f *fakeJSONLStreamer) SynthesizeStream(ctx context.Context, text string, sink piperplus.AudioSink, opts ...piperplus.SynthesisOption) error {
	f.streamCalls++
	if strings.TrimSpace(text) == "" {
		// As Voice.SynthesizeStream: no sentence, no chunk.
		return sink.Close()
	}
	return f.fakeStreamer.SynthesizeStream(ctx, text, sink, opts...)
}

func (f *fakeJSONLStreamer) SynthesizeFromIDs(_ context.Context, req *piperplus.SynthesisRequest) (*piperplus.SynthesisResult, error) {
	f.idCalls++
	f.req = req
	return &piperplus.SynthesisResult{Audio: f.idAudio, SampleRate: f.rate}, nil
}

// Config is a voice without a config.json "inference" section.
func (f *fakeJSONLStreamer) Config() *piperplus.VoiceConfig { return nil }

func (f *fakeJSONLStreamer) ResolveInputLanguageID(id int64) (int64, error) { return id, nil }

func (f *fakeJSONLStreamer) ResolveInputLanguageCode(string) (int64, error) { return 0, nil }

// TestStreamLine_BlankTextWritesNothing (rule 8): blank text, as --text or
// a {"text": "   "} JSONL entry, gives no chunk and no silence, and is not
// an error. (A blank --batch line is skipped before it is streamed.)
func TestStreamLine_BlankTextWritesNothing(t *testing.T) {
	saved := sentenceSilence
	t.Cleanup(func() { sentenceSilence = saved })
	sentenceSilence = 0.2

	for _, line := range []string{`{"text": "   "}`, `{"text": "\t \n"}`} {
		t.Run(line, func(t *testing.T) {
			var out bytes.Buffer
			fake := &fakeJSONLStreamer{fakeStreamer: fakeStreamer{out: &out, rate: 22050, chunks: [][]int16{{1}}}}
			if err := streamLine(context.Background(), fake, &out, line); err != nil {
				t.Fatalf("streamLine(%s): %v", line, err)
			}
			if out.Len() != 0 {
				t.Errorf("wrote %d bytes for blank text, want 0", out.Len())
			}
			if fake.streamCalls != 1 || fake.idCalls != 0 {
				t.Errorf("SynthesizeStream ran %d times and SynthesizeFromIDs %d times, want 1 and 0", fake.streamCalls, fake.idCalls)
			}
		})
	}

	var out bytes.Buffer
	fake := &fakeJSONLStreamer{fakeStreamer: fakeStreamer{out: &out, rate: 22050, chunks: [][]int16{{1}}}}
	if err := streamText(context.Background(), fake, &out, "   "); err != nil {
		t.Fatalf("streamText(blank): %v", err)
	}
	if out.Len() != 0 {
		t.Errorf("--text of blanks wrote %d bytes, want 0", out.Len())
	}
}

// TestStreamLine_TextAndPhonemeIDs (rule 4): a text line or {"text"} entry
// is streamed by sentence and ends with --sentence-silence; a phoneme_ids
// entry is one chunk followed by --sentence-silence, with the CLI speaker
// embedding (rule 6).
func TestStreamLine_TextAndPhonemeIDs(t *testing.T) {
	savedSilence, savedEmb := sentenceSilence, resolvedSpeakerEmbedding
	t.Cleanup(func() { sentenceSilence, resolvedSpeakerEmbedding = savedSilence, savedEmb })
	sentenceSilence = 0.01
	resolvedSpeakerEmbedding = []float32{0.5, -0.5}
	silence := make([]int16, int(sentenceSilence*22050))

	for _, tc := range []struct {
		line       string
		wantStream int
		wantIDs    int
		want       []int16
	}{
		{"One. Two.", 1, 0, append([]int16{1, 2, 3}, silence...)},
		{`{"text": "One. Two."}`, 1, 0, append([]int16{1, 2, 3}, silence...)},
		{`{"phoneme_ids": [1, 8, 2]}`, 0, 1, append([]int16{7, 8}, silence...)},
	} {
		t.Run(tc.line, func(t *testing.T) {
			var out bytes.Buffer
			fake := &fakeJSONLStreamer{
				fakeStreamer: fakeStreamer{out: &out, rate: 22050, chunks: [][]int16{{1, 2}, {3}}},
				idAudio:      []int16{7, 8},
			}
			if err := streamLine(context.Background(), fake, &out, tc.line); err != nil {
				t.Fatalf("streamLine: %v", err)
			}
			if fake.streamCalls != tc.wantStream || fake.idCalls != tc.wantIDs {
				t.Errorf("SynthesizeStream ran %d times and SynthesizeFromIDs %d times, want %d and %d",
					fake.streamCalls, fake.idCalls, tc.wantStream, tc.wantIDs)
			}
			if got := pcmInt16(t, out.Bytes()); fmt.Sprint(got) != fmt.Sprint(tc.want) {
				t.Errorf("wrote %d samples, want %d starting %v", len(got), len(tc.want), tc.want[:2])
			}
			if tc.wantIDs > 0 && (fake.req == nil || len(fake.req.SpeakerEmbedding) != 2) {
				t.Errorf("phoneme_ids request %+v does not carry the CLI speaker embedding", fake.req)
			}
		})
	}
}

// TestRootCmd_RejectsStreamingWithTiming: the pair is rejected before any
// model is loaded.
func TestRootCmd_RejectsStreamingWithTiming(t *testing.T) {
	err := runStreamingCLI(t, "--streaming", "--output-timing", "timing.json", "--text", "Hello.")
	if err == nil || !strings.Contains(err.Error(), "--streaming cannot be combined with --output-timing") {
		t.Fatalf("expected --streaming/--output-timing rejection, got %v", err)
	}
}

// TestStreamingFlagHelp pins the help text: --streaming is sentence-by-sentence
// synthesis, not just the raw PCM format of --output-raw.
func TestStreamingFlagHelp(t *testing.T) {
	f := rootCmd.Flags().Lookup("streaming")
	if f == nil {
		t.Fatal("--streaming is not defined")
	}
	for _, want := range []string{"sentence by sentence", "raw PCM int16", "stdout", "--output-file", "--output-dir", "--output-timing"} {
		if !strings.Contains(f.Usage, want) {
			t.Errorf("--streaming usage %q does not mention %q", f.Usage, want)
		}
	}
}
