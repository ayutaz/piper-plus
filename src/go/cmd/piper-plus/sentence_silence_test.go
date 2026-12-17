package main

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/ayutaz/piper-plus/src/go/piperplus"
)

// writeResultSamples writes result through writeResult as a WAV file with
// --sentence-silence set to seconds and returns the number of PCM samples
// in the file.
func writeResultSamples(t *testing.T, result *piperplus.SynthesisResult, seconds float64) int {
	t.Helper()
	savedSilence, savedStreaming, savedRaw := sentenceSilence, streaming, outputRaw
	t.Cleanup(func() { sentenceSilence, streaming, outputRaw = savedSilence, savedStreaming, savedRaw })
	sentenceSilence, streaming, outputRaw = seconds, false, false

	dir := t.TempDir()
	if err := writeResult(t.Context(), result, "", dir, "out.wav"); err != nil {
		t.Fatalf("writeResult: %v", err)
	}
	data, err := os.ReadFile(filepath.Join(dir, "out.wav"))
	if err != nil {
		t.Fatalf("read wav: %v", err)
	}
	if len(data) < 44 {
		t.Fatalf("wav is %d bytes, shorter than its header", len(data))
	}
	dataSize := binary.LittleEndian.Uint32(data[40:44])
	if int(dataSize) != len(data)-44 {
		t.Fatalf("data chunk size %d, file has %d PCM bytes", dataSize, len(data)-44)
	}
	return int(dataSize) / 2
}

// The Rust, C# and C++ CLIs end every non-streaming utterance with
// --sentence-silence seconds of silence (default 0.2). The Go CLI must too;
// before this it ignored the flag outside the library's SynthesizeStream.
func TestWriteResult_AppendsSentenceSilence(t *testing.T) {
	result := &piperplus.SynthesisResult{
		Audio:      []int16{1, 2, 3, 4},
		SampleRate: 22050,
		Duration:   4 * time.Second / 22050,
	}

	if got, want := writeResultSamples(t, result, 0.2), 4+4410; got != want {
		t.Errorf("--sentence-silence 0.2: %d samples, want %d", got, want)
	}
	if got := writeResultSamples(t, result, 0); got != 4 {
		t.Errorf("--sentence-silence 0: %d samples, want 4", got)
	}
	if len(result.Audio) != 4 {
		t.Errorf("writeResult changed the caller's result: %d samples", len(result.Audio))
	}
}
