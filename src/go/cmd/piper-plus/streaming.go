package main

import (
	"context"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/ayutaz/piper-plus/src/go/piperplus"
)

// --streaming (docs/spec/streaming-api-contract.toml, Issue #1089): split
// the input into sentences with the text-splitter rules, synthesize them one
// at a time with Voice.SynthesizeStream, and write each sentence to stdout
// as raw PCM int16 little-endian mono (no WAV header) before the next one is
// synthesized. --output-raw writes the same format but synthesizes each
// input as one utterance.

// checkStreamingFlags rejects --streaming with --output-timing: the stream
// is synthesized sentence by sentence and has no aligned timing for the
// whole input (the C# CLI rejects the same pair).
func checkStreamingFlags(streaming bool, timingOutput string) error {
	if streaming && timingOutput != "" {
		return fmt.Errorf("--streaming cannot be combined with --output-timing: sentence-by-sentence output has no aligned timing; use ordinary WAV output")
	}
	return nil
}

// sentenceStreamer is the part of *piperplus.Voice that --streaming uses.
type sentenceStreamer interface {
	SynthesizeStream(ctx context.Context, text string, sink piperplus.AudioSink, opts ...piperplus.SynthesisOption) error
}

// rawPCMSink writes every chunk to w as raw PCM as soon as it arrives and
// remembers the sample rate for the trailing silence.
type rawPCMSink struct {
	pcm        *piperplus.WriterAudioSink
	sampleRate int
}

func (s *rawPCMSink) WriteAudio(samples []int16, sampleRate int) error {
	s.sampleRate = sampleRate
	return s.pcm.WriteAudio(samples, sampleRate)
}

func (s *rawPCMSink) Close() error { return nil }

// streamText synthesizes text sentence by sentence and writes each sentence
// to w as raw PCM when it is ready. Voice.SynthesizeStream puts
// --sentence-silence between the sentences; streamText adds the same
// silence after the last one, so every sentence ends with it, as every
// utterance does in the non-streaming output and as the C# CLI's
// --streaming writes.
func streamText(ctx context.Context, voice sentenceStreamer, w io.Writer, text string, opts ...piperplus.SynthesisOption) error {
	sink := &rawPCMSink{pcm: piperplus.NewWriterAudioSink(w)}
	if err := voice.SynthesizeStream(ctx, text, sink, opts...); err != nil {
		return err
	}
	if n := int(sentenceSilence * float64(sink.sampleRate)); n > 0 {
		return sink.pcm.WriteAudio(make([]int16, n), sink.sampleRate)
	}
	return nil
}

// streamLine streams one --batch line: a JSON line is a JSONL entry, any
// other line is text.
func streamLine(ctx context.Context, voice *piperplus.Voice, line string) error {
	if strings.HasPrefix(line, "{") {
		input, err := parseJSONLInput(line)
		if err != nil {
			return err
		}
		return streamJSONL(ctx, voice, input)
	}
	return streamText(ctx, voice, os.Stdout, line, buildSynthOpts()...)
}

// streamJSONL streams one JSONL entry. An entry with "text" (and no
// "phoneme_ids") is synthesized sentence by sentence; an entry with
// "phoneme_ids" is one utterance with nothing to split and is written whole,
// as raw PCM followed by --sentence-silence.
func streamJSONL(ctx context.Context, voice *piperplus.Voice, input *jsonlInput) error {
	if len(input.PhonemeIDs) == 0 && input.Text != "" {
		return streamText(ctx, voice, os.Stdout, input.Text, buildSynthOptsFromJSONL(input)...)
	}
	result, err := synthesizeJSONL(ctx, voice, input)
	if err != nil {
		return err
	}
	return writeResult(ctx, result, "", outputDir, "")
}
