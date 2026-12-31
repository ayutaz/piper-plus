package piperplus

import (
	"bytes"
	"encoding/binary"
	"io"
	"math"
	"time"
)

// SynthesisResult holds the output of a TTS synthesis operation.
type SynthesisResult struct {
	Audio      []int16       // PCM samples (mono, 16-bit)
	SampleRate int           // e.g., 22050
	Duration   time.Duration // audio duration
	InferTime  time.Duration // wall-clock inference time
	Durations  []float32     // per-phoneme durations in frames (nil if not available)
	// PhonemeIDs is the ID sequence actually fed to the model (after Strategy A
	// padding). It has the SAME length and order as Durations, so timing code
	// can resolve phoneme names index-for-index (issue #656). Re-running
	// phonemization on the input text is not equivalent: padding inserts pad
	// tokens at the front, which shifts every later index.
	//
	// Durations and PhonemeIDs are those of the one inference of the
	// result; a plain-text result of several sentences (Voice.Synthesize)
	// has no single duration tensor and leaves both nil. Sentences places
	// each sentence's alignment in Audio.
	PhonemeIDs []int64
	// FrontTrimSamples is the number of samples the post-trim of the one
	// inference of the result cut from the START of the model's audio: the
	// Strategy A durations-based trim's cut of BOS and the front padding
	// when it applied, else 0 (the EOS-region trim and the back cut only
	// shorten the tail). The walk over Durations starts at the model's
	// first sample, so the timing of the inference is shifted by
	// -FrontTrimSamples to point into Audio
	// (docs/spec/phoneme-timing-contract.toml [calculation.post_trim_offset],
	// Issue #1447). Like Durations, it is the one inference's: 0 for a
	// result of several sentences (see Sentences).
	FrontTrimSamples int
	// Sentences lists, for plain text through Voice.Synthesize, one span
	// per sentence in order: where the sentence's speech sits in Audio and
	// the durations and phoneme IDs of its inference. Nil for a result of a
	// single inference outside that path (SynthesizeFromIDs) and for SSML;
	// SentenceSpans gives one span for those.
	Sentences []SentenceSpan
}

// SentenceSpan is one sentence's inference inside a result that joins
// several (docs/spec/phoneme-timing-contract.toml [concatenation]).
type SentenceSpan struct {
	// Offset is the index in Audio of the sentence's first speech sample:
	// the audio and silence of the sentences before it, plus Strategy C's
	// leading silence when the input is short. It is the offset the
	// sentence's phoneme timing is shifted by.
	Offset int
	// Length is the number of the sentence's speech samples (the model
	// audio after its trims, without Strategy C or sentence silence).
	Length int
	// Durations and PhonemeIDs are the sentence's inference's, as
	// SynthesisResult.Durations / PhonemeIDs are for one inference (nil
	// Durations when the model has none or phoneme silence split it).
	Durations  []float32
	PhonemeIDs []int64
	// FrontTrimSamples is SynthesisResult.FrontTrimSamples of the
	// sentence's inference: the samples its post-trim cut from the start of
	// the model's audio, before Offset.
	FrontTrimSamples int
}

// SentenceSpans returns r.Sentences, or, for a result without them (one
// inference: SynthesizeFromIDs, a single utterance), one span at 0 over the
// whole Audio with r.Durations and r.PhonemeIDs.
func (r *SynthesisResult) SentenceSpans() []SentenceSpan {
	if len(r.Sentences) > 0 {
		return r.Sentences
	}
	return []SentenceSpan{{
		Offset:           0,
		Length:           len(r.Audio),
		Durations:        r.Durations,
		PhonemeIDs:       r.PhonemeIDs,
		FrontTrimSamples: r.FrontTrimSamples,
	}}
}

// TimingOffset is the shift, in samples into SynthesisResult.Audio, of the
// sentence's phoneme timing walked from 0 over Durations: Offset minus
// FrontTrimSamples, since the walk starts at the model's first sample and
// the post-trim cut FrontTrimSamples of them before the sentence's audio
// (docs/spec/phoneme-timing-contract.toml [calculation.post_trim_offset],
// Issue #1447). Divide by the sample rate for seconds. It can be negative
// for the first sentence of an output; the walk's first entries (BOS and
// the front padding, which DropSpecialIDEntries removes) then lie before 0.
func (s SentenceSpan) TimingOffset() int {
	return s.Offset - s.FrontTrimSamples
}

// WriteTo writes the synthesis result as a WAV file to w.
// It implements [io.WriterTo].
func (r *SynthesisResult) WriteTo(w io.Writer) (int64, error) {
	var buf bytes.Buffer

	if err := writeWAVHeader(&buf, r.SampleRate, len(r.Audio)); err != nil {
		return 0, err
	}

	pcm := pcmToBytes(r.Audio)
	buf.Write(pcm)

	n, err := w.Write(buf.Bytes())
	if err == nil && n < buf.Len() {
		return int64(n), io.ErrShortWrite
	}
	return int64(n), err
}

// WriteWAV writes the synthesis result as a WAV file to w.
// It is a convenience wrapper around [SynthesisResult.WriteTo].
func (r *SynthesisResult) WriteWAV(w io.Writer) error {
	_, err := r.WriteTo(w)
	return err
}

// RawPCMReader returns an [io.Reader] over the raw PCM bytes (little-endian
// int16) without a WAV header.
func (r *SynthesisResult) RawPCMReader() io.Reader {
	return bytes.NewReader(pcmToBytes(r.Audio))
}

// RTF returns the Real-Time Factor (InferTime / Duration).
// A value less than 1.0 means faster than real-time.
// Returns 0 if Duration is zero.
func (r *SynthesisResult) RTF() float64 {
	if r.Duration == 0 {
		return 0
	}
	return float64(r.InferTime) / float64(r.Duration)
}

// AudioFloat32 converts the int16 PCM samples back to float32 values in the
// range [-1.0, 1.0].
func (r *SynthesisResult) AudioFloat32() []float32 {
	out := make([]float32, len(r.Audio))
	for i, s := range r.Audio {
		out[i] = float32(s) / math.MaxInt16
	}
	return out
}

// peakNormalize converts float32 model output to int16 PCM the way the
// training-side src/python/piper_train/vits/utils.py:audio_float_to_int16
// does, bit for bit (#1084): peak = max|x| in float32, scale =
// float32(32767 / max(0.01, peak)), y = float32(x * scale), clip to
// [-32767, 32767] and truncate toward zero. Every step stays in float32; the
// float64 arithmetic used before truncated some samples one lower.
// Checked against tests/fixtures/int16_conversion/cases.json
// (docs/spec/audio-parity-contract.toml [int16_conversion]).
// NaN/Inf samples are left out of the peak; NaN becomes 0.
func peakNormalize(audioFloat []float32) []int16 {
	var peak float32
	for _, s := range audioFloat {
		if math.IsNaN(float64(s)) || math.IsInf(float64(s), 0) {
			continue
		}
		if a := float32(math.Abs(float64(s))); a > peak {
			peak = a
		}
	}

	// Python compares the float32 peak with the float64 0.01, then rounds the
	// quotient to float32 (3276700 for a peak below 0.01).
	scale := float32(float64(math.MaxInt16) / math.Max(0.01, float64(peak)))

	out := make([]int16, len(audioFloat))
	for i, s := range audioFloat {
		// The explicit conversion rounds the product to float32 and keeps
		// the compiler from fusing it into a wider operation.
		v := float32(s * scale)
		switch {
		case math.IsNaN(float64(v)):
			out[i] = 0
		case v > math.MaxInt16:
			out[i] = math.MaxInt16
		case v < -math.MaxInt16:
			out[i] = -math.MaxInt16
		default:
			out[i] = int16(v) // truncates toward zero
		}
	}
	return out
}

// writeWAVHeader writes a 44-byte RIFF WAV header for PCM 16-bit mono audio.
func writeWAVHeader(w io.Writer, sampleRate, numSamples int) error {
	const (
		channels       = 1
		bytesPerSample = 2 // 16-bit
	)
	dataSize := uint32(numSamples * bytesPerSample)
	fileSize := uint32(36 + numSamples*bytesPerSample) // 36 = header size (44) minus RIFF chunk prefix (8)
	// byteRate = sampleRate * channels * bytesPerSample
	byteRate := uint32(sampleRate * channels * bytesPerSample)

	// RIFF chunk descriptor.
	if _, err := w.Write([]byte("RIFF")); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, fileSize); err != nil {
		return err
	}
	if _, err := w.Write([]byte("WAVE")); err != nil {
		return err
	}

	// fmt sub-chunk.
	if _, err := w.Write([]byte("fmt ")); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, uint32(16)); err != nil { // chunk size
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, uint16(1)); err != nil { // PCM format
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, uint16(channels)); err != nil { // mono
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, uint32(sampleRate)); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, byteRate); err != nil { // sampleRate * channels * bytesPerSample
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, uint16(channels*bytesPerSample)); err != nil { // block align = channels * bytesPerSample
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, uint16(bytesPerSample*8)); err != nil { // bits per sample = bytesPerSample * 8
		return err
	}

	// data sub-chunk.
	if _, err := w.Write([]byte("data")); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, dataSize); err != nil {
		return err
	}

	return nil
}

// pcmToBytes converts a slice of int16 PCM samples to a little-endian byte
// slice.
func pcmToBytes(samples []int16) []byte {
	buf := make([]byte, len(samples)*2)
	for i, s := range samples {
		binary.LittleEndian.PutUint16(buf[i*2:], uint16(s))
	}
	return buf
}
