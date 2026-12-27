package piperplus

import (
	"context"
	"fmt"
	"io"
	"math"

	"github.com/ayutaz/piper-plus/src/go/phonemize"
	"github.com/ayutaz/piper-plus/src/go/piperplus/internal/parallelism"
	"github.com/ayutaz/piper-plus/src/go/piperplus/ssml"
)

// AudioSink receives audio chunks during streaming synthesis.
type AudioSink interface {
	// WriteAudio receives a chunk of PCM int16 audio samples.
	WriteAudio(samples []int16, sampleRate int) error
	// Close signals no more audio will be written.
	Close() error
}

// WriterAudioSink wraps an io.Writer to implement AudioSink.
// Writes raw PCM int16 little-endian bytes.
type WriterAudioSink struct {
	w io.Writer
}

// NewWriterAudioSink creates a WriterAudioSink that writes raw PCM int16
// little-endian bytes to w.
func NewWriterAudioSink(w io.Writer) *WriterAudioSink {
	return &WriterAudioSink{w: w}
}

// WriteAudio writes PCM int16 samples as little-endian bytes to the underlying
// writer.
func (s *WriterAudioSink) WriteAudio(samples []int16, sampleRate int) error {
	buf := pcmToBytes(samples)
	_, err := s.w.Write(buf)
	return err
}

// Close is a no-op for WriterAudioSink.
func (s *WriterAudioSink) Close() error {
	return nil
}

// streamSentenceSynthesize runs one sentence's inference for
// SynthesizeStream. It is a variable so tests can count the inference calls
// without an ONNX session (Issue #1089); production code never reassigns it.
var streamSentenceSynthesize = (*Voice).synthesizeRequest

// SynthesizeStream synthesizes text one sentence at a time and hands each
// sentence's audio to sink.WriteAudio before the next sentence is
// synthesized (docs/spec/streaming-api-contract.toml): the text is split with
// SplitSentences, there is one inference and one WriteAudio per sentence, and
// the whole text is never synthesized as one utterance. sink.Close is called
// once, on every return path, after the last WriteAudio.
//
// Every chunk but the last ends with SentenceSilence seconds of silence
// (default 0.2), so the stream is s1, silence, s2, ..., sN. With
// SentenceSilence 0 the sentences touch, and the end of each sentence is
// crossfaded into the start of the next (CrossfadeChunks' overlap rules) to
// avoid a click: the last min(DefaultOverlapSamples, len/4) samples of a
// sentence are held back and written, blended, at the head of the next
// chunk. Nothing else is held back, so the first chunk is written after the
// first inference.
//
// Strategy C of docs/spec/short-text-contract.toml (300 ms of silence before
// and after the audio of a short plain-text input) is decided once, on the
// whole text after control characters are removed (and after the custom
// dictionary, as Synthesize does), and applied to every sentence chunk, as
// the canonical Python PiperVoice.synthesize_stream_raw does (Issue #1421).
// A short sentence inside a longer input gets no padding, so a chunk does
// not depend on where its sentence sits in the input. Strategy A / B read
// each sentence's own phoneme IDs and stay per sentence.
//
// SSML input (<speak>…) is one chunk: the audio of Synthesize for the whole
// text, made by the same SSML path (synthesizeSSMLText), as in the other
// runtimes ([buffering] ssml_emit_unit). An SSML input over the size limit is
// an error before any inference, as in Synthesize.
//
// The scales are checked with [SynthesisOptions.Validate] first; an
// out-of-range value returns an error starting with "piper-plus: scales: ".
//
// Phase 1 of issue #383: G2P for every sentence is run in parallel up front
// (via parallelism.Map), then ORT inference is invoked sequentially in input
// order. The ORT session itself is not cloned per-sentence, so concurrent
// engine.Synthesize() calls would oversubscribe intra-op threads — keeping
// inference serial is intentional.
func (v *Voice) SynthesizeStream(
	ctx context.Context,
	text string,
	sink AudioSink,
	opts ...SynthesisOption,
) error {
	if v.phonemizer == nil {
		return fmt.Errorf("piperplus: phonemizer not configured; use SynthesizeFromIDs for direct phoneme input")
	}

	// Before SSML detection and sentence splitting
	// (docs/spec/input-sanitize-contract.toml).
	text = phonemize.StripControlChars(text)

	// Resolve options once, as Synthesize does: explicit options >
	// config.json "inference" > fallback (#1071), so streaming behaves
	// identically to synthesizing each sentence independently. Out-of-range
	// scales are rejected before any G2P, inference or WriteAudio, and before
	// the SSML path below; the sink is still closed, as on the other error
	// paths.
	so := ResolveSynthesisOptions(v.config, opts...)
	if err := so.Validate(); err != nil {
		_ = sink.Close()
		return err
	}
	// The model's audio output and the embedding width are checked before
	// any G2P or inference, so these errors are returned as they are
	// ("piper-plus: output: ..." / "piper-plus: speaker_embedding:
	// wrong-dim"), not wrapped per sentence.
	if err := v.checkModelInput(so.SpeakerEmbedding); err != nil {
		_ = sink.Close()
		return err
	}

	if ssml.IsSSML(text) {
		// One chunk: the audio of Synthesize's SSML path (the same
		// function, with its input size limit), not split into sentences.
		result, err := v.synthesizeSSMLText(ctx, text, so, streamSentenceSynthesize)
		if err != nil {
			_ = sink.Close()
			return fmt.Errorf("piperplus: streaming SSML synthesis failed: %w", err)
		}
		if err := sink.WriteAudio(result.Audio, result.SampleRate); err != nil {
			_ = sink.Close()
			return fmt.Errorf("piperplus: sink write failed: %w", err)
		}
		return sink.Close()
	}

	sentences := SplitSentences(text)
	if len(sentences) == 0 {
		return sink.Close()
	}

	// Ensure sink is always closed, even on error paths.
	var synthErr error
	defer func() {
		closeErr := sink.Close()
		if synthErr == nil {
			synthErr = closeErr
		}
	}()

	sentenceSilence := so.SentenceSilence

	// Strategy C: one decision for the whole input, applied to every chunk.
	// The per-sentence flag prepareSynthesisRequest returns is not used.
	needsBreakPad := v.needsShortTextBreakPad(text)

	// Phase 1: phonemize all sentences in parallel.
	workers := parallelism.Resolve(len(sentences))
	preps, prepErr := parallelism.Map(ctx, sentences, workers,
		func(sentence string) (*SynthesisRequest, error) {
			req, _, err := v.prepareSynthesisRequest(sentence, so)
			return req, err
		})
	if prepErr != nil {
		synthErr = fmt.Errorf("piperplus: streaming phonemization failed: %w", prepErr)
		return synthErr
	}

	// heldTail is the end of the previous sentence, kept back to be
	// crossfaded into this one (only when sentenceSilence is 0).
	var heldTail []float32

	for i, req := range preps {
		if err := ctx.Err(); err != nil {
			synthErr = err
			return synthErr
		}

		result, err := streamSentenceSynthesize(v, ctx, req)
		if err != nil {
			synthErr = fmt.Errorf("piperplus: streaming synthesis failed on sentence %d: %w", i, err)
			return synthErr
		}
		applyShortTextPadding(result, needsBreakPad)

		last := i == len(preps)-1
		sentence := int16ToFloat32(result.Audio)
		chunk := joinHeldTail(heldTail, sentence)
		heldTail = nil

		var silenceSamples int
		if !last && sentenceSilence > 0 && result.SampleRate > 0 {
			silenceSamples = int(sentenceSilence * float64(result.SampleRate))
		}
		if !last && silenceSamples == 0 {
			// The next sentence follows directly: hold this one's tail back
			// for the crossfade. len(sentence)/4 keeps the overlap within
			// the CrossfadeChunks cap for this sentence.
			hold := DefaultOverlapSamples
			if q := len(sentence) / 4; q < hold {
				hold = q
			}
			if hold >= MinCrossfadeSamples && hold <= len(chunk) {
				heldTail = append([]float32(nil), chunk[len(chunk)-hold:]...)
				chunk = chunk[:len(chunk)-hold]
			}
		}

		samples := float32ToInt16(chunk)
		if silenceSamples > 0 {
			samples = append(samples, make([]int16, silenceSamples)...)
		}
		if err := sink.WriteAudio(samples, result.SampleRate); err != nil {
			synthErr = fmt.Errorf("piperplus: sink write failed: %w", err)
			return synthErr
		}
	}

	return synthErr
}

// needsShortTextBreakPad is the Strategy C decision for one whole input
// (control characters already removed): the custom dictionary is applied
// first, as prepareSynthesisRequest does for Synthesize, so a one-sentence
// stream and Synthesize decide alike.
func (v *Voice) needsShortTextBreakPad(text string) bool {
	if v.textDict != nil {
		text = v.textDict.ApplyToText(text)
	}
	_, pad := wrapShortTextWithBreaks(text)
	return pad
}

// joinHeldTail returns tail followed by next, with the end of tail
// crossfaded into the start of next as CrossfadeChunks does: the overlap is
// min(len(tail), len(next)/4) and is skipped (plain concatenation) below
// MinCrossfadeSamples.
func joinHeldTail(tail, next []float32) []float32 {
	if len(tail) == 0 {
		return next
	}
	overlap := len(tail)
	if q := len(next) / 4; q < overlap {
		overlap = q
	}
	if overlap < MinCrossfadeSamples {
		out := make([]float32, 0, len(tail)+len(next))
		out = append(out, tail...)
		return append(out, next...)
	}
	head := len(tail) - overlap
	out := make([]float32, len(tail)+len(next)-overlap)
	copy(out, tail[:head])
	for i := 0; i < overlap; i++ {
		t := float32(i) / float32(overlap)
		out[head+i] = tail[head+i]*(1-t) + next[i]*t
	}
	copy(out[head+overlap:], next[overlap:])
	return out
}

// int16ToFloat32 converts PCM int16 samples to float32.
func int16ToFloat32(s []int16) []float32 {
	out := make([]float32, len(s))
	for i, v := range s {
		out[i] = float32(v)
	}
	return out
}

// float32ToInt16 converts float32 samples back to PCM int16, clamping values
// that exceed the int16 range.
func float32ToInt16(s []float32) []int16 {
	out := make([]int16, len(s))
	for i, v := range s {
		switch {
		case v > math.MaxInt16:
			out[i] = math.MaxInt16
		case v < math.MinInt16:
			out[i] = math.MinInt16
		default:
			out[i] = int16(v)
		}
	}
	return out
}

// crossfade blends the end of prev with the start of next over overlapSamples
// using a linear crossfade. The returned slice has length
// len(prev) + len(next) - overlapSamples.
func crossfade(prev, next []int16, overlapSamples int) []int16 {
	if overlapSamples <= 0 || overlapSamples > len(prev) || overlapSamples > len(next) {
		// No valid overlap; concatenate directly.
		out := make([]int16, len(prev)+len(next))
		copy(out, prev)
		copy(out[len(prev):], next)
		return out
	}

	outLen := len(prev) + len(next) - overlapSamples
	out := make([]int16, outLen)

	// Copy the non-overlapping head of prev.
	copy(out, prev[:len(prev)-overlapSamples])

	// Blend the overlapping region.
	offset := len(prev) - overlapSamples
	for i := 0; i < overlapSamples; i++ {
		ratio := float64(i) / float64(overlapSamples)
		p := float64(prev[len(prev)-overlapSamples+i]) * (1 - ratio)
		n := float64(next[i]) * ratio
		// Clamp to [MinInt16, MaxInt16] to prevent integer overflow.
		sum := p + n
		if sum > math.MaxInt16 {
			sum = math.MaxInt16
		} else if sum < math.MinInt16 {
			sum = math.MinInt16
		}
		out[offset+i] = int16(sum)
	}

	// Copy the non-overlapping tail of next.
	copy(out[offset+overlapSamples:], next[overlapSamples:])

	return out
}

// DefaultOverlapSamples is the default number of samples used for crossfade
// between audio chunks (10 ms at 22050 Hz).
const DefaultOverlapSamples = 220

// MinCrossfadeSamples is the minimum overlap required to apply crossfade.
// Below this threshold (~2 ms at 22050 Hz) crossfade is skipped and chunks
// are simply concatenated.
const MinCrossfadeSamples = 44

// CrossfadeChunks blends the end of prev with the start of next using a
// linear crossfade over overlapSamples. The algorithm matches the C++
// crossfadeAudioChunks() in piper.cpp:
//
//  1. actualOverlap = min(overlapSamples, len(prev)/4, len(next)/4)
//  2. If actualOverlap < 44 (< ~2 ms): skip crossfade, concatenate.
//  3. Fade-out prev tail by (1 - t), fade-in next head by t, blend.
//  4. Return prev[:end-overlap] ++ blended ++ next[overlap:].
//
// The returned slice has length len(prev) + len(next) - actualOverlap when
// crossfade is applied, or len(prev) + len(next) when skipped.
func CrossfadeChunks(prev, next []float32, overlapSamples int) []float32 {
	if len(prev) == 0 || len(next) == 0 || overlapSamples <= 0 {
		out := make([]float32, len(prev)+len(next))
		copy(out, prev)
		copy(out[len(prev):], next)
		return out
	}

	// Cap overlap to at most 1/4 of each chunk.
	actualOverlap := overlapSamples
	if q := len(prev) / 4; q < actualOverlap {
		actualOverlap = q
	}
	if q := len(next) / 4; q < actualOverlap {
		actualOverlap = q
	}

	// If the overlap is too small to be audible, just concatenate.
	if actualOverlap < MinCrossfadeSamples {
		out := make([]float32, len(prev)+len(next))
		copy(out, prev)
		copy(out[len(prev):], next)
		return out
	}

	outLen := len(prev) + len(next) - actualOverlap
	out := make([]float32, outLen)

	// Non-overlapping head of prev.
	headEnd := len(prev) - actualOverlap
	copy(out, prev[:headEnd])

	// Blended region.
	for i := 0; i < actualOverlap; i++ {
		t := float32(i) / float32(actualOverlap)
		fadeOut := prev[headEnd+i] * (1 - t)
		fadeIn := next[i] * t
		out[headEnd+i] = fadeOut + fadeIn
	}

	// Non-overlapping tail of next.
	copy(out[headEnd+actualOverlap:], next[actualOverlap:])

	return out
}

// Ensure WriterAudioSink satisfies AudioSink at compile time.
var _ AudioSink = (*WriterAudioSink)(nil)
