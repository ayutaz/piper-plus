#ifndef PIPER_PLUS_SCALE_RANGE_HPP
#define PIPER_PLUS_SCALE_RANGE_HPP

// Acceptance range of the three synthesis scales
// (docs/spec/inference-input-contract.toml [scales], Issue #1084).
//
//   noise_scale  [0, 5]  (0 is deterministic inference)
//   length_scale (0, 5]  (0 would give silent audio)
//   noise_w      [0, 5]  (0 is deterministic inference)
//
// NaN and +/-Inf are always rejected. The bounds and whether the lower bound
// is included live only in the constants below, so a change to the contract is
// a one-line edit here.

#include <cmath>
#include <optional>
#include <sstream>
#include <string>

namespace piper {

struct ScaleRange {
    const char* name;       // spec name, e.g. "length_scale"
    const char* errorCode;  // e.g. "length-scale-out-of-range"
    float min;
    bool minInclusive;
    float max;  // always inclusive
};

inline constexpr ScaleRange NOISE_SCALE_RANGE{"noise_scale", "noise-scale-out-of-range", 0.0f, true,
                                              5.0f};
inline constexpr ScaleRange LENGTH_SCALE_RANGE{"length_scale", "length-scale-out-of-range", 0.0f,
                                               false, 5.0f};
inline constexpr ScaleRange NOISE_W_RANGE{"noise_w", "noise-w-out-of-range", 0.0f, true, 5.0f};

inline constexpr const char* SCALES_ERROR_PREFIX = "piper-plus: scales: ";

inline bool scaleInRange(const ScaleRange& range, float value) {
    if (!std::isfinite(value)) return false;
    if (range.minInclusive ? value < range.min : value <= range.min) return false;
    return value <= range.max;
}

// nullopt when `value` is accepted, otherwise the error message, e.g.
// "piper-plus: scales: length-scale-out-of-range (length_scale=5.01, expected (0, 5])".
inline std::optional<std::string> checkScale(const ScaleRange& range, float value) {
    if (scaleInRange(range, value)) return std::nullopt;
    std::ostringstream msg;
    msg << SCALES_ERROR_PREFIX << range.errorCode << " (" << range.name << "=" << value
        << ", expected " << (range.minInclusive ? "[" : "(") << range.min << ", " << range.max
        << "])";
    return msg.str();
}

// Checks the three scales in the ONNX packing order and returns the first
// error, or nullopt when all three are accepted.
inline std::optional<std::string> checkScales(float noiseScale, float lengthScale, float noiseW) {
    if (auto err = checkScale(NOISE_SCALE_RANGE, noiseScale)) return err;
    if (auto err = checkScale(LENGTH_SCALE_RANGE, lengthScale)) return err;
    return checkScale(NOISE_W_RANGE, noiseW);
}

}  // namespace piper

#endif  // PIPER_PLUS_SCALE_RANGE_HPP
