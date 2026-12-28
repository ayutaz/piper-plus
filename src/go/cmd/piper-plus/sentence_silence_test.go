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
	if err := writeResult(t.Context(), result, "", dir, "out.wav", sentenceSilence); err != nil {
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

// Voice.Synthesize already ends an SSML document with the sentence silence
// (docs/spec/ssml-contract.toml [synthesis], sentence_silence_added_by =
// "library", #1080) and, since #1503, every plain-text sentence, so the
// non-streaming CLI adds none after text; phoneme IDs still get
// --sentence-silence. textTrailingSilence is the tail --streaming adds
// after the last chunk: plain text only.
func TestTrailingSilence_NotAddedTwiceForSSML(t *testing.T) {
	saved := sentenceSilence
	t.Cleanup(func() { sentenceSilence = saved })
	sentenceSilence = 0.2

	for _, tc := range []struct {
		text string
		want float64
	}{
		{"Hello", 0.2},
		{"<speak>Hello</speak>", 0},
		{"\u3000<speak version=\"1.0\">Hello</speak>", 0},
		{"\x01<speak>Hello</speak>", 0}, // control characters are removed first
		{"<speaker>Hello</speaker>", 0.2},
		{"<speak/>Hello", 0.2},
	} {
		if got := textTrailingSilence(tc.text); got != tc.want {
			t.Errorf("textTrailingSilence(%q) = %v, want %v", tc.text, got, tc.want)
		}
	}

	if got := jsonlTrailingSilence(&jsonlInput{Text: "<speak>A</speak>"}); got != 0 {
		t.Errorf("JSONL SSML text: %v, want 0", got)
	}
	if got := jsonlTrailingSilence(&jsonlInput{Text: "A"}); got != 0 {
		t.Errorf("JSONL plain text: %v, want 0 (Voice.Synthesize adds it per sentence)", got)
	}
	if got := jsonlTrailingSilence(&jsonlInput{PhonemeIDs: []int64{1, 5, 2}, Text: "<speak>A</speak>"}); got != 0.2 {
		t.Errorf("JSONL phoneme_ids: %v, want 0.2 (the text is not synthesized)", got)
	}
	if got := lineTrailingSilence(`{"text": "<speak>A</speak>"}`); got != 0 {
		t.Errorf("batch JSONL SSML line: %v, want 0", got)
	}
	if got := lineTrailingSilence("<speak>A</speak>"); got != 0 {
		t.Errorf("batch SSML line: %v, want 0", got)
	}
	if got := lineTrailingSilence("A"); got != 0 {
		t.Errorf("batch plain line: %v, want 0 (Voice.Synthesize adds it per sentence)", got)
	}
	if got := lineTrailingSilence(`{"phoneme_ids": [1, 5, 2]}`); got != 0.2 {
		t.Errorf("batch JSONL phoneme_ids line: %v, want 0.2", got)
	}
}
