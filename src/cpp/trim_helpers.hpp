// Strategy A padding + Issue #499 post-trim helpers, shared by src/cpp/piper.cpp and
// src/cpp/tests/test_short_text_mitigation.cpp.
//
// These lived as `static` functions inside piper.cpp, which made them
// unreachable from any test. The test file therefore carried hand-written
// copies, and the absolute-sample-count assertions it already had -- 16 cases
// across TrimPaddingByDurationsTest / TrimEosRegionTest / TrimSilence*Test --
// were exercising those copies, not the production code. Measured consequence:
// five trim-boundary mutations in piper.cpp (front erase off by one, back erase
// off by one, the float variant, an INVERTED erase order, and an extra sample
// off the EOS tail) all passed every suite in the repository. The erase-order
// one is a failure mode that only exists because the trim became two erases,
// so the change that introduced it shipped with no detector.
//
// Extracting them here makes those existing assertions test the real thing. It
// also gives trimSilenceInt16 / trimSilenceFloat their first coverage: every
// in-tree fixture declares a `durations` output, so the `haveDurations == false`
// fallback they implement was unreachable through any model-driven test
// (verified with an stderr probe: zero hits across ten suites). Since #1084,
// tests/test_rms_trim_entry.cpp reaches it by clearing
// `session.hasDurationOutput`, and test_short_text_contract.cpp trims the
// shared tests/fixtures/short_text/rms_trim_cases.json with both variants.
//
// Header-only and inline so piper.cpp keeps a single definition and the test
// needs no extra translation unit. spdlog is used for one debug line per
// function, so consumers must link it.

#ifndef PIPER_PLUS_TRIM_HELPERS_HPP
#define PIPER_PLUS_TRIM_HELPERS_HPP

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

// PhonemeId only; this header is deliberately free of onnxruntime so the test
// that includes it stays model-free.
#include "phoneme_ids.hpp"
// The float32 -> int16 rule (header-only, no onnxruntime either).
#include "audio_int16.hpp"

namespace piper {

// Short-text mitigation thresholds (Strategy A/B). Kept next to the helpers
// that consume them so the two cannot drift.
//
// MIN_PHONEME_IDS was 40 but tsukuyomi 6lang testing showed padding that
// aggressive degrades quality; 15 keeps Strategy A active for genuinely tiny
// inputs only, and MIN_BODY_FOR_STRATEGY_A = 3 skips it when the body is
// shorter than that (issue #356).
constexpr int MIN_PHONEME_IDS = 15;
constexpr int MIN_BODY_FOR_STRATEGY_A = 3;
// Pause token inserted by Strategy A ([padding].pause_token_id).
constexpr PhonemeId SHORT_TEXT_PAD_ID = 0;
constexpr float TRIM_THRESHOLD_RMS = 0.01f;
// TRIM_MIN_SAMPLES is a sample count at the contract's reference rate.
constexpr int TRIM_SAMPLE_RATE = 22050;
constexpr int TRIM_MIN_SAMPLES = TRIM_SAMPLE_RATE / 10;  // 0.1 s = 2205
constexpr int TRIM_WINDOW_SIZE = 256;
// Strategy B floors ([scales]): the multipliers applied to noise_scale and
// noise_w never drop below these. These were literals at both call sites in
// piper.cpp, out of reach of test_short_text_contract.cpp (issue #1073).
constexpr float NOISE_SCALE_MIN_RATIO = 0.5f;
constexpr float NOISE_W_MIN_RATIO = 0.4f;
// Issue #499: the EOS region carries decoder leakage that sounds like the final
// syllable was repeated, so none of it is kept.
constexpr int TRIM_EOS_MAX_FRAMES = 0;

// ---------------------------------------------------------------------------

// Strategy B (docs/spec/short-text-contract.toml [scales]). For an input of
// originalLen phoneme IDs (before padding) shorter than MIN_PHONEME_IDS:
//   ratio = clamp(originalLen / MIN_PHONEME_IDS, 0, 1)
//   noiseScale *= max(NOISE_SCALE_MIN_RATIO, ratio)
//   noiseW     *= max(NOISE_W_MIN_RATIO, ratio)
// length_scale is not adjusted. Returns the ratio when the scales were
// adjusted, and a negative value when the input is long enough to keep them.
inline float applyShortTextScales(int originalLen, float& noiseScale, float& noiseW) {
    if (originalLen >= MIN_PHONEME_IDS) {
        return -1.0f;
    }
    const float ratio = std::clamp(
        static_cast<float>(originalLen) / static_cast<float>(MIN_PHONEME_IDS), 0.0f, 1.0f);
    noiseScale *= std::max(NOISE_SCALE_MIN_RATIO, ratio);
    noiseW *= std::max(NOISE_W_MIN_RATIO, ratio);
    return ratio;
}

// Pad short phoneme ID sequences with silence tokens (pause ID = 0) after BOS
// and before EOS to reach MIN_PHONEME_IDS length. Returns true if padding was
// applied. Strategy A is also skipped when the body (= phoneme IDs minus
// BOS/EOS) is shorter than MIN_BODY_FOR_STRATEGY_A — see issue #356.
//
// When padding is applied, *frontPadOut and *backPadOut (when non-null)
// receive the number of pad tokens inserted after BOS and before EOS
// respectively, so the durations-based trim can locate them precisely.
static bool padPhonemeIds(std::vector<PhonemeId>& phonemeIds, PhonemeId padId = SHORT_TEXT_PAD_ID,
                          int* frontPadOut = nullptr, int* backPadOut = nullptr) {
    if (frontPadOut) *frontPadOut = 0;
    if (backPadOut) *backPadOut = 0;
    const auto len = static_cast<int>(phonemeIds.size());
    const int bodyLen = len - 2;  // exclude BOS / EOS
    if (bodyLen < MIN_BODY_FOR_STRATEGY_A) {
        return false;
    }
    if (len >= MIN_PHONEME_IDS) {
        return false;
    }

    const int needed = MIN_PHONEME_IDS - len;
    const int front = needed / 2;
    const int back = needed - front;

    // phonemeIds layout: [BOS, ...body..., EOS]
    // We need at least 2 elements (BOS + EOS) to split safely.
    if (phonemeIds.size() < 2) {
        // Degenerate case: just pad at the end
        phonemeIds.insert(phonemeIds.end(), static_cast<size_t>(needed), padId);
        if (frontPadOut) *frontPadOut = front;
        if (backPadOut) *backPadOut = back;
        return true;
    }

    // Split: bos = first element, body = middle, eos = last element
    PhonemeId bos = phonemeIds.front();
    PhonemeId eos = phonemeIds.back();
    std::vector<PhonemeId> body(phonemeIds.begin() + 1, phonemeIds.end() - 1);

    // Reconstruct: BOS + front_pad + body + back_pad + EOS
    phonemeIds.clear();
    phonemeIds.reserve(static_cast<size_t>(MIN_PHONEME_IDS));
    phonemeIds.push_back(bos);
    phonemeIds.insert(phonemeIds.end(), static_cast<size_t>(front), padId);
    phonemeIds.insert(phonemeIds.end(), body.begin(), body.end());
    phonemeIds.insert(phonemeIds.end(), static_cast<size_t>(back), padId);
    phonemeIds.push_back(eos);

    spdlog::debug("Short-text padding: {} -> {} phoneme IDs ({} pad tokens added)", len,
                  phonemeIds.size(), needed);
    if (frontPadOut) *frontPadOut = front;
    if (backPadOut) *backPadOut = back;
    return true;
}

// Keep a flat [a1, a2, a3] prosody buffer aligned with the ids padPhonemeIds
// just padded: zero rows go after the BOS row (frontPad) and before the EOS row
// (backPad), as in docs/spec/short-text-contract.toml `prosody_fill = 0` and
// the Python / Rust / Go runtimes. Without this the buffer stays at the
// unpadded length and buildInputTensors replaces it with zeros, so every
// padded utterance lost its prosody (Issue #1086).
//
// `originalIds` is the id count before padding. A buffer of any other length
// is left untouched (buildInputTensors zero-fills a mismatch, as before).
static inline void padProsodyFlat(std::vector<int64_t>& prosodyFlat, std::size_t originalIds,
                                  int frontPad, int backPad) {
    if (frontPad <= 0 && backPad <= 0) return;
    if (prosodyFlat.size() != originalIds * 3) return;
    const auto front = static_cast<std::size_t>(std::max(frontPad, 0)) * 3;
    const auto back = static_cast<std::size_t>(std::max(backPad, 0)) * 3;
    if (originalIds < 2) {
        // padPhonemeIds' degenerate branch appends every pad at the end.
        prosodyFlat.insert(prosodyFlat.end(), front + back, 0);
        return;
    }
    // Back first so the front insert does not move the EOS position.
    prosodyFlat.insert(prosodyFlat.end() - 3, back, 0);
    prosodyFlat.insert(prosodyFlat.begin() + 3, front, 0);
}

// Strategy A precise post-trim using the model's duration output.
// Mirrors the Python reference (src/python_run/piper_plus/voice.py
// _trim_padding_by_durations) so all runtimes produce byte-equal output for
// the same inputs (issue #356, cross-runtime contract).
//
// Layout: [BOS, pad×frontPad, ...body..., pad×backPad, EOS]
//
// Trimming policy:
//   - BOS + front padding: stripped completely
//   - Back padding: stripped completely
//   - EOS: keep only `eosMaxFrames` frames (default TRIM_EOS_MAX_FRAMES = 0)
//
// All frame→sample conversions use static_cast<int>(...) on a float product
// (truncation toward zero), matching int() in the Python implementation.
//
// Falls through unchanged when arguments are inconsistent.
// `baseOffset` is the size the caller's buffer had before this inference
// appended to it. Everything below [0, baseOffset) belongs to previously
// emitted units and MUST NOT be touched: synthesize() appends, so
// audioBuffer.begin() is the start of the whole utterance, not of this unit
// (issue #655). Trimming from index 0 deleted the head of the utterance
// whenever a later phrase was padded -- and since `frontSum` always includes
// durations[0] (BOS), that happened for every padded phrase, even at
// frontPad == 0.
//
// Returns the number of samples cut from the START of the unit (BOS + front
// padding), 0 when nothing was cut. The phoneme timing of the unit is walked
// over the model's audio, so it has to move back by this much to point into
// the audio the caller receives (docs/spec/phoneme-timing-contract.toml
// [calculation.post_trim_offset], issue #1447).
inline std::size_t trimPaddingByDurations(std::vector<int16_t>& audioBuffer,
                                          const std::vector<float>& durations, int frontPad,
                                          int backPad, int hopSize,
                                          int eosMaxFrames = TRIM_EOS_MAX_FRAMES,
                                          std::size_t baseOffset = 0) {
    if (frontPad <= 0 && backPad <= 0) return 0;
    if (durations.empty() || hopSize <= 0) return 0;
    const int expectedLen = 1 + frontPad + backPad + 1;  // BOS + pads + EOS
    if (static_cast<int>(durations.size()) < expectedLen) return 0;

    // Front: BOS + front padding samples (truncated).
    float frontSum = 0.0f;
    for (int i = 0; i < 1 + frontPad; i++) {
        frontSum += durations[i];
    }
    const int frontSamples = static_cast<int>(frontSum * static_cast<float>(hopSize));

    // Back: back padding samples + EOS excess (over eosMaxFrames).
    float backPadSum = 0.0f;
    if (backPad > 0) {
        // durations[-(1+backPad) : -1] in Python = [size-1-backPad, size-1)
        const int start = static_cast<int>(durations.size()) - 1 - backPad;
        for (int i = start; i < static_cast<int>(durations.size()) - 1; i++) {
            backPadSum += durations[i];
        }
    }
    const int backPadSamples = static_cast<int>(backPadSum * static_cast<float>(hopSize));
    const float eosFrames = durations.back();
    float eosExcess = eosFrames - static_cast<float>(eosMaxFrames);
    if (eosExcess < 0.0f) eosExcess = 0.0f;
    const int backSamples =
        backPadSamples + static_cast<int>(eosExcess * static_cast<float>(hopSize));

    // Operate on [baseOffset, size) only. `erase` keeps the caller's prefix in
    // place instead of rebuilding the buffer from an absolute slice.
    const std::size_t bufferSize = audioBuffer.size();
    if (baseOffset > bufferSize) return 0;
    const int unitSamples = static_cast<int>(bufferSize - baseOffset);
    int start = frontSamples < 0 ? 0 : frontSamples;
    int end = unitSamples - backSamples;
    if (end < start) end = start;
    if (start >= unitSamples || end <= 0 || start >= end) return 0;

    if (end < unitSamples) {
        audioBuffer.erase(audioBuffer.begin() + baseOffset + end, audioBuffer.end());
    }
    if (start > 0) {
        audioBuffer.erase(audioBuffer.begin() + baseOffset,
                          audioBuffer.begin() + baseOffset + start);
    }
    return static_cast<std::size_t>(start);
}

// Float32 variant of trimPaddingByDurations. Identical sample-count logic
// and return value; only the buffer element type differs.
inline std::size_t trimPaddingByDurationsFloat(std::vector<float>& audioBuffer,
                                               const std::vector<float>& durations, int frontPad,
                                               int backPad, int hopSize,
                                               int eosMaxFrames = TRIM_EOS_MAX_FRAMES,
                                               std::size_t baseOffset = 0) {
    if (frontPad <= 0 && backPad <= 0) return 0;
    if (durations.empty() || hopSize <= 0) return 0;
    const int expectedLen = 1 + frontPad + backPad + 1;
    if (static_cast<int>(durations.size()) < expectedLen) return 0;

    float frontSum = 0.0f;
    for (int i = 0; i < 1 + frontPad; i++) {
        frontSum += durations[i];
    }
    const int frontSamples = static_cast<int>(frontSum * static_cast<float>(hopSize));

    float backPadSum = 0.0f;
    if (backPad > 0) {
        const int start = static_cast<int>(durations.size()) - 1 - backPad;
        for (int i = start; i < static_cast<int>(durations.size()) - 1; i++) {
            backPadSum += durations[i];
        }
    }
    const int backPadSamples = static_cast<int>(backPadSum * static_cast<float>(hopSize));
    const float eosFrames = durations.back();
    float eosExcess = eosFrames - static_cast<float>(eosMaxFrames);
    if (eosExcess < 0.0f) eosExcess = 0.0f;
    const int backSamples =
        backPadSamples + static_cast<int>(eosExcess * static_cast<float>(hopSize));

    // Operate on [baseOffset, size) only. `erase` keeps the caller's prefix in
    // place instead of rebuilding the buffer from an absolute slice.
    const std::size_t bufferSize = audioBuffer.size();
    if (baseOffset > bufferSize) return 0;
    const int unitSamples = static_cast<int>(bufferSize - baseOffset);
    int start = frontSamples < 0 ? 0 : frontSamples;
    int end = unitSamples - backSamples;
    if (end < start) end = start;
    if (start >= unitSamples || end <= 0 || start >= end) return 0;

    if (end < unitSamples) {
        audioBuffer.erase(audioBuffer.begin() + baseOffset + end, audioBuffer.end());
    }
    if (start > 0) {
        audioBuffer.erase(audioBuffer.begin() + baseOffset,
                          audioBuffer.begin() + baseOffset + start);
    }
    return static_cast<std::size_t>(start);
}

// Tier 1 workaround for Issue #499: trim the EOS region from the tail for
// every inference path (long-text included).
//
// VITS's infer() expands attention with ceil(w) but exposes the raw float w
// as the durations output. The EOS frame(s) generated under ceil carry
// decoder leakage that sounds like the final syllable was repeated —
// clearly audible on fine-tuned models such as piper-plus-tsukuyomi-chan.
// trimPaddingByDurations already drops the EOS region only when Strategy A
// short-text padding was applied; this helper applies the same drop to
// every other inference path so long-text outputs do not retain the
// audible doubled tail.
//
// Mirrors src/python_run/piper_plus/voice.py _trim_eos_region so every runtime
// produces byte-equal output for the same (audio, durations.back(),
// hopSize, eosMaxFrames) tuple. The sample-count conversion uses
// static_cast<int>(...) truncation to match Python's int(...) semantics.
//
// Falls through unchanged when arguments are inconsistent.
inline void trimEosRegion(std::vector<int16_t> &audioBuffer,
                          const std::vector<float> &durations,
                          int hopSize,
                          int eosMaxFrames = TRIM_EOS_MAX_FRAMES,
                          std::size_t baseOffset = 0) {
  if (hopSize <= 0 || durations.empty()) return;
  const float eosFrames = durations.back();
  const int eosCeil = static_cast<int>(std::ceil(eosFrames));
  const int eosExcess = std::max(0, eosCeil - eosMaxFrames);
  if (eosExcess <= 0) return;
  const int trimSamples = eosExcess * hopSize;
  // Unreachable from a sane model (it needs durations.back() > 8.4M frames at
  // hop 256) but guarded explicitly: on overflow `trimSamples` goes negative
  // and `bufferSize - static_cast<std::size_t>(trimSamples)` wraps into a
  // gigabyte-scale resize. The pre-existing code had the same exposure via
  // `resize(totalSamples - trimSamples)`; the guard is free, so it is added
  // while this function is being touched rather than left as a latent trap.
  if (trimSamples < 0) return;
  const std::size_t bufferSize = audioBuffer.size();
  if (baseOffset > bufferSize) return;
  // Measure against THIS call's samples. `resize` only removes from the tail,
  // so the caller's prefix was never rewritten -- but the guard used the whole
  // buffer's length, so a trim larger than the unit would have eaten into the
  // preceding unit instead of being skipped (issue #655).
  const int unitSamples = static_cast<int>(bufferSize - baseOffset);
  if (trimSamples >= unitSamples) return;
  audioBuffer.resize(bufferSize - static_cast<std::size_t>(trimSamples));
}

// Float32 variant of trimEosRegion. Identical sample-count logic; only the
// buffer element type differs.
inline void trimEosRegionFloat(std::vector<float> &audioBuffer,
                               const std::vector<float> &durations,
                               int hopSize,
                               int eosMaxFrames = TRIM_EOS_MAX_FRAMES,
                               std::size_t baseOffset = 0) {
  if (hopSize <= 0 || durations.empty()) return;
  const float eosFrames = durations.back();
  const int eosCeil = static_cast<int>(std::ceil(eosFrames));
  const int eosExcess = std::max(0, eosCeil - eosMaxFrames);
  if (eosExcess <= 0) return;
  const int trimSamples = eosExcess * hopSize;
  // Unreachable from a sane model (it needs durations.back() > 8.4M frames at
  // hop 256) but guarded explicitly: on overflow `trimSamples` goes negative
  // and `bufferSize - static_cast<std::size_t>(trimSamples)` wraps into a
  // gigabyte-scale resize. The pre-existing code had the same exposure via
  // `resize(totalSamples - trimSamples)`; the guard is free, so it is added
  // while this function is being touched rather than left as a latent trap.
  if (trimSamples < 0) return;
  const std::size_t bufferSize = audioBuffer.size();
  if (baseOffset > bufferSize) return;
  // Measure against THIS call's samples. `resize` only removes from the tail,
  // so the caller's prefix was never rewritten -- but the guard used the whole
  // buffer's length, so a trim larger than the unit would have eaten into the
  // preceding unit instead of being skipped (issue #655).
  const int unitSamples = static_cast<int>(bufferSize - baseOffset);
  if (trimSamples >= unitSamples) return;
  audioBuffer.resize(bufferSize - static_cast<std::size_t>(trimSamples));
}

// RMS silence trim: the Strategy A fallback for models without a `durations`
// output. Canonical: _trim_silence of src/python_run/piper_plus/voice.py,
// specified in docs/spec/short-text-contract.toml [trim] (rms_window) and
// pinned by tests/fixtures/short_text/rms_trim_cases.json (issue #1084).
//
//   * The decision is made on the peak-normalised int16 audio, sample s read
//     as s / 32768.0 (contract int16_divisor).
//   * Windows are the n / TRIM_WINDOW_SIZE non-overlapping blocks starting at
//     0. The remainder is never measured: a C++-only "partial window" check
//     used to count it, so sound that existed only in the last < 256 samples
//     kept them here while every other runtime dropped them.
//   * A window is sound when its RMS is strictly above TRIM_THRESHOLD_RMS.
//
// `sampleAt(i)` returns the int16 value of unit sample i. Returns the
// [start, end) range of the unit to keep, relative to the unit.
template <typename SampleAt>
inline std::pair<int, int> rmsTrimRange(int totalSamples, SampleAt sampleAt) {
    if (totalSamples <= TRIM_MIN_SAMPLES) {
        return {0, totalSamples};
    }

    const int nWindows = totalSamples / TRIM_WINDOW_SIZE;
    int firstAbove = -1;
    int lastAbove = -1;
    for (int w = 0; w < nWindows; w++) {
        double sumSq = 0.0;
        const int offset = w * TRIM_WINDOW_SIZE;
        for (int s = 0; s < TRIM_WINDOW_SIZE; s++) {
            const double sample = static_cast<double>(sampleAt(offset + s)) / 32768.0;
            sumSq += sample * sample;
        }
        const double rms = std::sqrt(sumSq / static_cast<double>(TRIM_WINDOW_SIZE));
        if (rms > static_cast<double>(TRIM_THRESHOLD_RMS)) {
            if (firstAbove < 0) {
                firstAbove = w;
            }
            lastAbove = w;
        }
    }

    if (firstAbove < 0) {
        // All silence -- keep the first TRIM_MIN_SAMPLES.
        return {0, TRIM_MIN_SAMPLES};
    }

    int startSample = firstAbove * TRIM_WINDOW_SIZE;
    int endSample = std::min((lastAbove + 1) * TRIM_WINDOW_SIZE, totalSamples);

    // Ensure minimum length
    if (endSample - startSample < TRIM_MIN_SAMPLES) {
        const int center = (startSample + endSample) / 2;
        startSample = std::max(0, center - TRIM_MIN_SAMPLES / 2);
        endSample = std::min(totalSamples, startSample + TRIM_MIN_SAMPLES);
        startSample = std::max(0, endSample - TRIM_MIN_SAMPLES);
    }
    return {startSample, endSample};
}

// Keep [range.first, range.second) of the unit [baseOffset, size).
template <typename T>
inline void applyRmsTrimRange(std::vector<T>& audioBuffer, std::size_t base, int totalSamples,
                              std::pair<int, int> range, const char* label) {
    const int startSample = range.first;
    const int endSample = range.second;
    if (startSample > 0 || endSample < totalSamples) {
        spdlog::debug("Trimming silence{}: [{}, {}) from {} samples", label, startSample, endSample,
                      totalSamples);
        // Tail first, then head: erasing the head first would shift the tail
        // offsets by startSample.
        if (endSample < totalSamples) {
            audioBuffer.erase(audioBuffer.begin() + base + endSample, audioBuffer.end());
        }
        if (startSample > 0) {
            audioBuffer.erase(audioBuffer.begin() + base, audioBuffer.begin() + base + startSample);
        }
    }
}

// Trim leading/trailing silence from int16 audio using windowed RMS
// (rmsTrimRange). Preserves at least TRIM_MIN_SAMPLES samples.
inline void trimSilenceInt16(std::vector<int16_t>& audioBuffer, std::size_t baseOffset = 0) {
    // Scoped to [baseOffset, size): synthesize() appends, so scanning from index
    // 0 would measure RMS over -- and slice away -- audio belonging to units the
    // caller already received (issue #655). This is the fallback path for models
    // without a durations output; the durations-based trim above has the same
    // constraint.
    const std::size_t bufferSize = audioBuffer.size();
    if (baseOffset > bufferSize) {
        return;
    }
    const std::size_t base = baseOffset;
    const auto totalSamples = static_cast<int>(bufferSize - base);
    const auto range = rmsTrimRange(totalSamples, [&](int i) { return audioBuffer[base + i]; });
    applyRmsTrimRange(audioBuffer, base, totalSamples, range, "");
}

// Trim leading/trailing silence from float32 audio using windowed RMS, deciding
// on `unitInt16`: the int16 audio synthesize() writes for the same model
// output (appendAudioFloatAsInt16 of the whole output), one sample per float
// of the unit [baseOffset, size). The float and int16 paths therefore keep the
// same range. A unitInt16 of another length leaves the buffer untouched.
// Preserves at least TRIM_MIN_SAMPLES samples.
inline void trimSilenceFloat(std::vector<float>& audioBuffer, const std::vector<int16_t>& unitInt16,
                             std::size_t baseOffset) {
    // Scoped to [baseOffset, size): see trimSilenceInt16 (issue #655).
    const std::size_t bufferSize = audioBuffer.size();
    if (baseOffset > bufferSize || unitInt16.size() != bufferSize - baseOffset) {
        return;
    }
    const auto totalSamples = static_cast<int>(unitInt16.size());
    const auto range = rmsTrimRange(totalSamples, [&](int i) { return unitInt16[i]; });
    applyRmsTrimRange(audioBuffer, baseOffset, totalSamples, range, " (float)");
}

// The same trim for float32 audio already normalised to [-1, 1] when the model
// output is not at hand. Such audio has peak 1, so the decision reads each
// sample as audioSampleToInt16(x, kMaxWavValue) (audio_int16.hpp). It can
// differ from the int16 of the model output by one step; synthesizeFloat()
// uses the overload above, which does not.
inline void trimSilenceFloat(std::vector<float>& audioBuffer, std::size_t baseOffset = 0) {
    const std::size_t bufferSize = audioBuffer.size();
    if (baseOffset > bufferSize) {
        return;
    }
    std::vector<int16_t> unitInt16;
    unitInt16.reserve(bufferSize - baseOffset);
    for (std::size_t i = baseOffset; i < bufferSize; i++) {
        unitInt16.push_back(audioSampleToInt16(audioBuffer[i], kMaxWavValue));
    }
    trimSilenceFloat(audioBuffer, unitInt16, baseOffset);
}

// ---------------------------------------------------------------------------
// Post-processing of one inference (issue #1084)
// ---------------------------------------------------------------------------
//
// Canonical: _synthesize_ids_core / _apply_post_trim of
// src/python_run/piper_plus/voice.py, pinned by
// tests/fixtures/short_text/post_trim_cases.json. The whole model output is
// normalised first (peak from all of it), and the post trim cuts the result:
//   * padded input: the durations-based trim, or the RMS trim when the model
//     has no durations output;
//   * unpadded input with durations: the EOS-region trim (issue #499);
//   * otherwise nothing is cut.
// Nothing is re-normalised after the cut, so a peak in the cut part still sets
// the level of the kept part. `durations` is nullptr when the model has no
// durations output.

// Appends the int16 audio of one inference to `audioBuffer` and post-trims it.
// What synthesize() in piper.cpp calls.
//
// Returns `front_trim_samples` of docs/spec/phoneme-timing-contract.toml
// [calculation.post_trim_offset] (issue #1447): what the durations-based trim
// cut from the START of this unit's audio, else 0. The EOS-region trim only
// shortens the tail. The RMS trim runs only when the model has no durations
// output, i.e. when there is no timing to shift, and counts as 0 here, as in
// the contract. synthesize() hands the value to the timing walk.
inline std::size_t appendUnitAsInt16(const float* audio, std::size_t count,
                                     const std::vector<float>* durations, bool wasPadded,
                                     int frontPad, int backPad, int hopSize,
                                     std::vector<int16_t>& audioBuffer) {
    const std::size_t base = audioBuffer.size();
    appendAudioFloatAsInt16(audio, count, audioBuffer);
    if (wasPadded) {
        if (durations != nullptr) {
            return trimPaddingByDurations(audioBuffer, *durations, frontPad, backPad, hopSize,
                                          TRIM_EOS_MAX_FRAMES, base);
        }
        trimSilenceInt16(audioBuffer, base);
    } else if (durations != nullptr) {
        trimEosRegion(audioBuffer, *durations, hopSize, TRIM_EOS_MAX_FRAMES, base);
    }
    return 0;
}

// Appends the normalised float32 audio of one inference to `audioBuffer` and
// post-trims it at the same samples as appendUnitAsInt16. What
// synthesizeFloat() in piper.cpp calls; the floats reach the C API caller
// unchanged. Returns the front cut, as appendUnitAsInt16 does.
inline std::size_t appendUnitAsNormalisedFloat(const float* audio, std::size_t count,
                                               const std::vector<float>* durations, bool wasPadded,
                                               int frontPad, int backPad, int hopSize,
                                               std::vector<float>& audioBuffer) {
    const std::size_t base = audioBuffer.size();
    appendAudioFloatNormalised(audio, count, audioBuffer);
    if (wasPadded) {
        if (durations != nullptr) {
            return trimPaddingByDurationsFloat(audioBuffer, *durations, frontPad, backPad, hopSize,
                                               TRIM_EOS_MAX_FRAMES, base);
        }
        // Decide on the int16 synthesize() would write for this output.
        std::vector<int16_t> unitInt16;
        appendAudioFloatAsInt16(audio, count, unitInt16);
        trimSilenceFloat(audioBuffer, unitInt16, base);
    } else if (durations != nullptr) {
        trimEosRegionFloat(audioBuffer, *durations, hopSize, TRIM_EOS_MAX_FRAMES, base);
    }
    return 0;
}

} // namespace piper

#endif // PIPER_PLUS_TRIM_HELPERS_HPP
