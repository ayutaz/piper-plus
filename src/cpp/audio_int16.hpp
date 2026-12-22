#ifndef PIPER_AUDIO_INT16_HPP
#define PIPER_AUDIO_INT16_HPP

// Model output (float32) -> int16 PCM, the rule every runtime shares
// (docs/spec/audio-parity-contract.toml [int16_conversion], Issue #1084).
// The canonical code is the training-side
// src/python/piper_train/vits/utils.py:audio_float_to_int16:
//
//   peak  = max |x|                              (float32)
//   scale = float32(32767 / max(0.01, peak))     (float32 division)
//   y     = float32(x * scale)                   (float32 product)
//   int16 = truncate_toward_zero(clamp(y, -32767, 32767))
//
// Every step stays in float: computing it in double changes the truncated
// result for some samples (tests/fixtures/int16_conversion/cases.json has
// such cases; src/cpp/tests/test_int16_conversion_contract.cpp checks them).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef USE_ARM64_NEON
#include "audio_neon.hpp"
#endif

namespace piper {

constexpr float kMaxWavValue = 32767.0f;
constexpr float kMinPeak = 0.01f;

// max |audio[i]| over the whole model output (0 for count == 0).
//
// USE_ARM64_NEON is currently not defined by any CMake configuration
// (cmake/CompilerSettings.cmake keeps add_compile_definitions(USE_ARM64_NEON)
// commented out), so the scalar loops in this file are what ships. The NEON
// helpers in audio_neon.cpp compute the same float32 steps (FCVTZS truncates
// toward zero).
inline float audioPeak(const float* audio, std::size_t count) {
    if (count == 0) {
        return 0.0f;
    }
#ifdef USE_ARM64_NEON
    return findMaxAudioValueNEON(audio, count);
#else
    float peak = 0.0f;
    for (std::size_t i = 0; i < count; i++) {
        const float a = std::abs(audio[i]);
        if (a > peak) {
            peak = a;
        }
    }
    return peak;
#endif
}

// The float32 factor that maps a model output with this peak to int16.
//
// float32(32767) / float32(0.01) rounds to the same float32 (3276700) as the
// canonical 32767 / 0.01 in double, and no float32 lies strictly between
// float32(0.01) and 0.01, so comparing in float matches the canonical code.
inline float audioInt16Scale(float peak) { return kMaxWavValue / std::max(kMinPeak, peak); }

// One sample: float32(x * scale), clipped to [-32767, 32767], truncated toward
// zero. The only place in the C++ tree that writes this formula.
inline int16_t audioSampleToInt16(float x, float scale) {
    return static_cast<int16_t>(std::clamp(x * scale, -kMaxWavValue, kMaxWavValue));
}

// Appends the int16 form of `audio[0..count)` to `out`, keeping what `out`
// already holds (synthesize() is an appending API: callers accumulate several
// units into one buffer). count == 0 appends nothing. The peak is taken from
// all `count` samples: callers pass the whole model output and trim the int16
// result afterwards (src/python_run/piper_plus/voice.py _synthesize_ids_core).
inline void appendAudioFloatAsInt16(const float* audio, std::size_t count,
                                    std::vector<int16_t>& out) {
    if (count == 0) {
        return;
    }

    const float scale = audioInt16Scale(audioPeak(audio, count));

    const std::size_t base = out.size();
#ifdef USE_ARM64_NEON
    out.resize(base + count);
    scaleAndConvertAudioNEON(audio, out.data() + base, count, scale);
#else
    out.reserve(base + count);
    for (std::size_t i = 0; i < count; i++) {
        out.push_back(audioSampleToInt16(audio[i], scale));
    }
#endif
}

// Appends `audio[0..count)` normalised to [-1, 1] by the peak of all `count`
// samples: x * (1 / max(0.01, peak)), clipped to [-1, 1]. This is the float32
// output of synthesizeFloat(), which the C API returns to its caller as is;
// it is not converted to int16 anywhere in the library.
inline void appendAudioFloatNormalised(const float* audio, std::size_t count,
                                       std::vector<float>& out) {
    if (count == 0) {
        return;
    }
    const float invMax = 1.0f / std::max(kMinPeak, audioPeak(audio, count));
    out.reserve(out.size() + count);
    for (std::size_t i = 0; i < count; i++) {
        out.push_back(std::clamp(audio[i] * invMax, -1.0f, 1.0f));
    }
}

}  // namespace piper

#endif  // PIPER_AUDIO_INT16_HPP
