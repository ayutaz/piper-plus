package main

import (
	"bytes"
	"context"
	"encoding/binary"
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
	if err := checkStreamingFlags(true, ""); err != nil {
		t.Errorf("--streaming alone: %v", err)
	}
	if err := checkStreamingFlags(false, "t.json"); err != nil {
		t.Errorf("--output-timing alone: %v", err)
	}
	if err := checkStreamingFlags(true, "t.json"); err == nil {
		t.Error("--streaming with --output-timing was accepted")
	}
}

// TestRootCmd_RejectsStreamingWithTiming: the pair is rejected before any
// model is loaded.
func TestRootCmd_RejectsStreamingWithTiming(t *testing.T) {
	rootCmd.SetArgs([]string{"--streaming", "--output-timing", "timing.json", "--text", "Hello."})
	t.Cleanup(func() {
		rootCmd.SetArgs(nil)
		streaming = false
		timingOutput = ""
		textInput = ""
	})

	err := rootCmd.Execute()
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
	for _, want := range []string{"sentence by sentence", "raw PCM int16", "stdout"} {
		if !strings.Contains(f.Usage, want) {
			t.Errorf("--streaming usage %q does not mention %q", f.Usage, want)
		}
	}
}
