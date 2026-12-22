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

// Appends the int16 form of `audio[0..count)` to `out`, keeping what `out`
// already holds (synthesize() is an appending API: callers accumulate several
// units into one buffer). count == 0 appends nothing.
inline void appendAudioFloatAsInt16(const float* audio, std::size_t count,
                                    std::vector<int16_t>& out) {
    if (count == 0) {
        return;
    }

    // USE_ARM64_NEON is currently not defined by any CMake configuration
    // (cmake/CompilerSettings.cmake keeps add_compile_definitions(USE_ARM64_NEON)
    // commented out), so the scalar loops below are what ships. The NEON
    // helpers in audio_neon.cpp compute the same float32 steps (FCVTZS
    // truncates toward zero).
#ifdef USE_ARM64_NEON
    const float peak = findMaxAudioValueNEON(audio, count);
#else
    float peak = 0.0f;
    for (std::size_t i = 0; i < count; i++) {
        const float a = std::abs(audio[i]);
        if (a > peak) {
            peak = a;
        }
    }
#endif

    // float32(32767) / float32(0.01) rounds to the same float32 (3276700) as the
    // canonical 32767 / 0.01 in double, and no float32 lies strictly between
    // float32(0.01) and 0.01, so comparing in float matches the canonical code.
    const float scale = kMaxWavValue / std::max(kMinPeak, peak);

    const std::size_t base = out.size();
#ifdef USE_ARM64_NEON
    out.resize(base + count);
    scaleAndConvertAudioNEON(audio, out.data() + base, count, scale);
#else
    out.reserve(base + count);
    for (std::size_t i = 0; i < count; i++) {
        const float y = audio[i] * scale;
        out.push_back(static_cast<int16_t>(std::clamp(y, -kMaxWavValue, kMaxWavValue)));
    }
#endif
}

}  // namespace piper

#endif  // PIPER_AUDIO_INT16_HPP
