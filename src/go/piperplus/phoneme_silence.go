package piperplus

import (
	"context"
	"fmt"
	"math"
	"sort"
	"time"
)

// ApplyPhonemeSilence inserts silence samples after specified phonemes.
//
// For each phoneme in phonemeIDs, the function uses idToPhoneme to look up the
// phoneme string. If that string appears in silenceMap, the corresponding
// number of seconds of silence (zero-valued float32 samples) is appended after
// that phoneme's audio segment.
//
// The audio is segmented using durations (per-phoneme frame counts from the
// ONNX model) and hopSize (STFT hop length in samples). Each phoneme occupies
// int(durations[i]) * hopSize samples in audio.
//
// Parameters:
//   - audio: float32 PCM samples from ONNX inference (before peak normalization).
//   - durations: per-phoneme duration in frames (from model output).
//   - phonemeIDs: the phoneme ID sequence used for inference.
//   - silenceMap: phoneme string -> seconds of silence to insert after it.
//   - sampleRate: audio sample rate (e.g., 22050).
//   - hopSize: STFT hop length in samples (e.g., 256).
//   - idToPhoneme: mapping from phoneme ID to phoneme string.
//
// Returns a new audio slice with silence inserted. If silenceMap is nil/empty,
// durations is nil, or lengths do not match, the original audio is returned
// unchanged.
func ApplyPhonemeSilence(
	audio []float32,
	durations []float32,
	phonemeIDs []int64,
	silenceMap map[string]float64,
	sampleRate int,
	hopSize int,
	idToPhoneme map[int64]string,
) []float32 {
	// Fast path: nothing to do.
	if len(silenceMap) == 0 || len(durations) == 0 || len(phonemeIDs) == 0 {
		return audio
	}
	if len(durations) != len(phonemeIDs) {
		return audio
	}
	if sampleRate <= 0 || hopSize <= 0 {
		return audio
	}

	// Calculate total extra silence samples needed so we can pre-allocate.
	totalExtra := 0
	for i, pid := range phonemeIDs {
		phoneme, ok := idToPhoneme[pid]
		if !ok {
			continue
		}
		seconds, ok := silenceMap[phoneme]
		if !ok || seconds <= 0 {
			continue
		}
		_ = durations[i] // bounds check
		silenceSamples := int(seconds * float64(sampleRate))
		if silenceSamples > 0 {
			totalExtra += silenceSamples
		}
	}

	if totalExtra == 0 {
		return audio
	}

	// Build new audio with silence inserted.
	result := make([]float32, 0, len(audio)+totalExtra)
	audioPos := 0

	for i, pid := range phonemeIDs {
		// Number of audio samples this phoneme occupies.
		frameDur := int(durations[i])
		if frameDur < 0 {
			frameDur = 0
		}
		segmentSamples := frameDur * hopSize

		// Copy this phoneme's audio segment.
		end := audioPos + segmentSamples
		if end > len(audio) {
			end = len(audio)
		}
		if audioPos < len(audio) {
			result = append(result, audio[audioPos:end]...)
		}
		audioPos = end

		// Insert silence after this phoneme if configured.
		phoneme, ok := idToPhoneme[pid]
		if !ok {
			continue
		}
		seconds, ok := silenceMap[phoneme]
		if !ok || seconds <= 0 {
			continue
		}
		silenceSamples := int(seconds * float64(sampleRate))
		if silenceSamples > 0 {
			result = append(result, make([]float32, silenceSamples)...)
		}
	}

	// Append any remaining audio beyond the last phoneme's segment.
	if audioPos < len(audio) {
		result = append(result, audio[audioPos:]...)
	}

	return result
}

// BuildIDToPhonemeMap inverts a PhonemeIDMap (phoneme_string -> []int64) to
// produce a map from each phoneme ID back to its phoneme string. When multiple
// IDs map to the same phoneme, all are included. This is used by
// ApplyPhonemeSilence to resolve phoneme IDs back to strings.
func BuildIDToPhonemeMap(phonemeIDMap map[string][]int64) map[int64]string {
	m := make(map[int64]string, len(phonemeIDMap)*2)
	for phoneme, ids := range phonemeIDMap {
		for _, id := range ids {
			m[id] = phoneme
		}
	}
	return m
}

// effectivePhonemeSilence picks the silence map for one request: a non-nil
// per-request map wins (an empty one disables silence), otherwise the
// load-time default from [WithPhonemeSilenceLoad] applies.
func effectivePhonemeSilence(perRequest, loadDefault map[string]float64) map[string]float64 {
	if perRequest != nil {
		return perRequest
	}
	return loadDefault
}

// synthesizePhonemeSilence splits req.PhonemeIDs (and the aligned prosody)
// after every occurrence of a phoneme in silence, synthesizes each phrase
// separately and joins them with silence[phoneme] seconds of zero samples.
// It mirrors the Rust runtime (piper-core/src/segments.rs) and the phrase
// rule of docs/spec/phoneme-timing-contract.toml [concatenation.silence].
//
// A silence key that aliases (the config's phoneme_id_aliases) lists is a
// *PhonemeSilenceAliasError before any inference
// (docs/spec/phoneme-alias-contract.toml [phoneme_silence]).
//
// Splitting works with models without a duration output. The joined audio
// has no single model duration tensor, so Durations and PhonemeIDs are left
// nil rather than fabricated (timing output is unavailable for it).
func synthesizePhonemeSilence(
	ctx context.Context,
	req *SynthesisRequest,
	silence map[string]float64,
	idMap map[string][]int64,
	aliases map[string]string,
	sampleRate int,
	synthesize func(context.Context, *SynthesisRequest) (*SynthesisResult, error),
) (*SynthesisResult, error) {
	// Validate also checks one prosody row per phoneme ID.
	if err := req.Validate(); err != nil {
		return nil, err
	}
	if len(silence) == 0 {
		return synthesize(ctx, req)
	}
	if err := checkPhonemeSilenceAliases(silence, aliases); err != nil {
		return nil, err
	}

	type boundary struct {
		end     int
		seconds float64
	}
	var boundaries []boundary
	for token, seconds := range silence {
		if math.IsNaN(seconds) || math.IsInf(seconds, 0) || seconds < 0 {
			return nil, fmt.Errorf("piperplus: phoneme silence for %q must be finite and non-negative, got %v", token, seconds)
		}
		ids := idMap[token]
		if len(ids) == 0 {
			return nil, fmt.Errorf("piperplus: phoneme silence: unknown phoneme %q (not in phoneme_id_map)", token)
		}
		if seconds == 0 {
			continue
		}
		for end := len(ids); end <= len(req.PhonemeIDs); end++ {
			if int64sEqual(req.PhonemeIDs[end-len(ids):end], ids) {
				boundaries = append(boundaries, boundary{end, seconds})
			}
		}
	}
	if len(boundaries) == 0 {
		return synthesize(ctx, req)
	}
	// One boundary per position; the longest silence wins a tie.
	sort.Slice(boundaries, func(i, j int) bool {
		if boundaries[i].end != boundaries[j].end {
			return boundaries[i].end < boundaries[j].end
		}
		return boundaries[i].seconds > boundaries[j].seconds
	})
	deduped := boundaries[:1]
	for _, b := range boundaries[1:] {
		if b.end != deduped[len(deduped)-1].end {
			deduped = append(deduped, b)
		}
	}
	if deduped[len(deduped)-1].end != len(req.PhonemeIDs) {
		deduped = append(deduped, boundary{len(req.PhonemeIDs), 0})
	}

	bos, eos := specialID(idMap, "^", 1), specialID(idMap, "$", 2)
	out := &SynthesisResult{SampleRate: sampleRate}
	start := 0
	for _, b := range deduped {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		phrase := *req
		phrase.PhonemeSilence = nil
		phrase.PhonemeIDs = append([]int64(nil), req.PhonemeIDs[start:b.end]...)
		if req.ProsodyFeatures != nil {
			phrase.ProsodyFeatures = append([][3]int64(nil), req.ProsodyFeatures[start:b.end]...)
		}
		if phrase.PhonemeIDs[0] != bos {
			phrase.PhonemeIDs = append([]int64{bos}, phrase.PhonemeIDs...)
			if phrase.ProsodyFeatures != nil {
				phrase.ProsodyFeatures = append([][3]int64{{}}, phrase.ProsodyFeatures...)
			}
		}
		if phrase.PhonemeIDs[len(phrase.PhonemeIDs)-1] != eos {
			phrase.PhonemeIDs = append(phrase.PhonemeIDs, eos)
			if phrase.ProsodyFeatures != nil {
				phrase.ProsodyFeatures = append(phrase.ProsodyFeatures, [3]int64{})
			}
		}
		start = b.end
		// A trailing EOS alone is a boundary marker, not an utterance.
		if !hasSpokenID(phrase.PhonemeIDs, bos, eos) {
			continue
		}
		part, err := synthesize(ctx, &phrase)
		if err != nil {
			return nil, err
		}
		if part.SampleRate != sampleRate {
			return nil, fmt.Errorf("piperplus: phoneme silence phrase sample rate %d differs from %d", part.SampleRate, sampleRate)
		}
		out.Audio = append(out.Audio, part.Audio...)
		out.Audio = append(out.Audio, make([]int16, int(math.Round(b.seconds*float64(sampleRate))))...)
		out.InferTime += part.InferTime
	}
	if sampleRate > 0 {
		out.Duration = time.Duration(int64(len(out.Audio)) * int64(time.Second) / int64(sampleRate))
	}
	return out, nil
}

func int64sEqual(a, b []int64) bool {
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

func specialID(idMap map[string][]int64, token string, fallback int64) int64 {
	if ids := idMap[token]; len(ids) == 1 {
		return ids[0]
	}
	return fallback
}

func hasSpokenID(ids []int64, bos, eos int64) bool {
	for _, id := range ids {
		if id != bos && id != eos {
			return true
		}
	}
	return false
}
