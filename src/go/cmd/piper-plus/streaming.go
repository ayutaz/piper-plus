package main

import (
	"context"
	"fmt"
	"io"
	"strings"

	"github.com/ayutaz/piper-plus/src/go/piperplus"
)

// --streaming (docs/spec/streaming-api-contract.toml, Issue #1089): split
// the input into sentences with the text-splitter rules, synthesize them one
// at a time with Voice.SynthesizeStream, and write each sentence to stdout
// as raw PCM int16 little-endian mono (no WAV header) before the next one is
// synthesized. --output-raw writes the same format but synthesizes each
// input as one utterance.

// streamingRejectedFlags are the output flags --streaming cannot honor
// (#1089 rule 5): the stream always goes to stdout as raw PCM, and a
// sentence-by-sentence stream has no aligned timing for the whole input.
var streamingRejectedFlags = []struct{ name, reason string }{
	{"output-file", "the stream is written to stdout as raw PCM"},
	{"output-dir", "the stream is written to stdout as raw PCM"},
	{"output-timing", "sentence-by-sentence output has no aligned timing; use ordinary WAV output"},
}

// checkStreamingFlags rejects --streaming with an output flag the user gave
// (changed reports whether a flag was set on the command line, as cobra's
// Flags().Changed does). A flag left at its default, such as --output-dir
// ".", is not a reason to reject. It runs before any model is loaded.
func checkStreamingFlags(streaming bool, changed func(name string) bool) error {
	if !streaming {
		return nil
	}
	for _, f := range streamingRejectedFlags {
		if changed(f.name) {
			return fmt.Errorf("--streaming cannot be combined with --%s: %s", f.name, f.reason)
		}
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
// --streaming writes. An SSML document is one chunk that already ends with
// the sentence silence, so nothing is added after it.
func streamText(ctx context.Context, voice sentenceStreamer, w io.Writer, text string, opts ...piperplus.SynthesisOption) error {
	sink := &rawPCMSink{pcm: piperplus.NewWriterAudioSink(w)}
	if err := voice.SynthesizeStream(ctx, text, sink, opts...); err != nil {
		return err
	}
	// After SSML the library has already ended the document with the
	// sentence silence (docs/spec/ssml-contract.toml [synthesis], #1080).
	if n := int(textTrailingSilence(text) * float64(sink.sampleRate)); n > 0 {
		return sink.pcm.WriteAudio(make([]int16, n), sink.sampleRate)
	}
	return nil
}

// jsonlStreamer is the part of *piperplus.Voice that --streaming uses for
// --batch lines and JSONL entries.
type jsonlStreamer interface {
	sentenceStreamer
	SynthesizeFromIDs(ctx context.Context, req *piperplus.SynthesisRequest) (*piperplus.SynthesisResult, error)
	// jsonlRequester supplies the config.json "inference" scales a
	// phoneme_ids entry falls back to (#1071) and checks its language_id,
	// as buildJSONLRequest does without --streaming.
	jsonlRequester
}

// streamLine streams one --batch line to w: a JSON line is a JSONL entry,
// any other line is text.
func streamLine(ctx context.Context, voice jsonlStreamer, w io.Writer, line string) error {
	if strings.HasPrefix(line, "{") {
		input, err := parseJSONLInput(line)
		if err != nil {
			return err
		}
		return streamJSONL(ctx, voice, w, input)
	}
	return streamText(ctx, voice, w, line, buildSynthOpts()...)
}

// streamJSONL streams one JSONL entry to w. An entry with "text" (and no
// "phoneme_ids") is synthesized sentence by sentence; an entry with
// "phoneme_ids" is one utterance with nothing to split and is written whole,
// as raw PCM followed by --sentence-silence. An entry with neither is an
// error, as without --streaming.
func streamJSONL(ctx context.Context, voice jsonlStreamer, w io.Writer, input *jsonlInput) error {
	if len(input.PhonemeIDs) == 0 {
		if input.Text == "" {
			return fmt.Errorf("JSONL entry must contain \"phoneme_ids\" or \"text\"")
		}
		return streamText(ctx, voice, w, input.Text, buildSynthOptsFromJSONL(input)...)
	}
	req, err := buildJSONLRequest(voice, input)
	if err != nil {
		return err
	}
	result, err := voice.SynthesizeFromIDs(ctx, req)
	if err != nil {
		return err
	}
	_, err = io.Copy(w, withSentenceSilence(result, sentenceSilence).RawPCMReader())
	return err
}
