// How the C++ runtime reads config.json (Issues #1071 / #1082).
//
// One resolver per rule, used by every entry point -- loadVoice()
// (piper.cpp), the CLI (main.cpp) and the C API (piper_plus_c_api.cpp) -- so
// they cannot drift apart:
//
//   * resolveInferenceScales(): the [noise_scale, length_scale, noise_w]
//     passed to the model = the caller's explicit value > the config's
//     `inference` section > DEFAULT_*. `noise_w` falls back to the legacy key
//     `noise_scale_w`.
//   * parsePhonemeType(): `phoneme_type` must be exactly "openjtalk",
//     "bilingual" or "multilingual" (absent = multilingual; bilingual is
//     phonemized as multilingual); anything else fails the load.
//   * resolveSpeakerEmbeddingDim(): the width of the speaker_embedding input,
//     from the model graph and the config's optional `speaker_embedding_dim`.
//
// Contract: docs/spec/inference-input-contract.toml. Cases:
// tests/fixtures/config/config_interpretation_cases.json (canonical reader:
// src/python_run/piper_plus/config.py). Tests:
// src/cpp/tests/test_config_interpretation.cpp.
//
// The embedding width also feeds the graph-declared inputs (#1471): contract
// docs/spec/onnx-io-signature.toml [runtime_feed], cases
// tests/fixtures/onnx_io_kinds/cases.json (symbolic-embedding-width,
// symbolic-embedding-width-no-config-dim), tests
// src/cpp/tests/test_onnx_io_kinds.cpp and test_onnx_io_kinds_cli.cpp.
//
// Depends only on json.hpp and phoneme_parser.hpp (the PhonemeType enum).

#ifndef PIPER_PLUS_CONFIG_INTERPRETATION_HPP
#define PIPER_PLUS_CONFIG_INTERPRETATION_HPP

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

#include "json.hpp"
#include "phoneme_parser.hpp"

namespace piper {

// ---------------------------------------------------------------------------
// scales (#1071)
// ---------------------------------------------------------------------------

// Used when neither the caller nor the config's `inference` section gives one.
constexpr float DEFAULT_NOISE_SCALE = 0.4f;
constexpr float DEFAULT_LENGTH_SCALE = 1.0f;
constexpr float DEFAULT_NOISE_W = 0.5f;

struct InferenceScales {
    float noiseScale = DEFAULT_NOISE_SCALE;
    float lengthScale = DEFAULT_LENGTH_SCALE;
    float noiseW = DEFAULT_NOISE_W;
};

// The values the caller gave (CLI flag, C API option). An empty optional is
// "not given"; a value equal to the fallback still counts as given.
struct ScaleOverrides {
    std::optional<float> noiseScale;
    std::optional<float> lengthScale;
    std::optional<float> noiseW;
};

namespace config_detail {

// Reads `section[key]` into `out` when it is a number. A null value counts as
// absent; any other type is a broken config.
inline bool readScale(const nlohmann::json& section, const char* key, float& out) {
    const auto it = section.find(key);
    if (it == section.end() || it->is_null()) return false;
    if (!it->is_number()) {
        throw std::runtime_error(std::string("piper-plus: config: inference.") + key +
                                 " must be a number, got " + it->dump());
    }
    out = it->get<float>();
    return true;
}

}  // namespace config_detail

inline InferenceScales resolveInferenceScales(const nlohmann::json& configRoot,
                                              const ScaleOverrides& explicitScales = {}) {
    InferenceScales scales;
    if (configRoot.is_object()) {
        const auto it = configRoot.find("inference");
        if (it != configRoot.end() && it->is_object()) {
            config_detail::readScale(*it, "noise_scale", scales.noiseScale);
            config_detail::readScale(*it, "length_scale", scales.lengthScale);
            if (!config_detail::readScale(*it, "noise_w", scales.noiseW)) {
                config_detail::readScale(*it, "noise_scale_w", scales.noiseW);
            }
        }
    }
    if (explicitScales.noiseScale) scales.noiseScale = *explicitScales.noiseScale;
    if (explicitScales.lengthScale) scales.lengthScale = *explicitScales.lengthScale;
    if (explicitScales.noiseW) scales.noiseW = *explicitScales.noiseW;
    return scales;
}

// ---------------------------------------------------------------------------
// phoneme_type (#1082)
// ---------------------------------------------------------------------------

inline PhonemeType parsePhonemeType(const nlohmann::json& configRoot) {
    const auto it = configRoot.find("phoneme_type");
    if (it == configRoot.end()) return MultilingualPhonemes;
    if (it->is_string()) {
        const auto& value = it->get_ref<const std::string&>();
        if (value == "openjtalk") return OpenJTalkPhonemes;
        if (value == "multilingual" || value == "bilingual") return MultilingualPhonemes;
    }
    throw std::runtime_error("piper-plus: config: unsupported-phoneme-type (phoneme_type " +
                             it->dump() + "; accepted: openjtalk, bilingual, multilingual)");
}

// ---------------------------------------------------------------------------
// speaker_embedding width (#1082)
// ---------------------------------------------------------------------------

constexpr const char* SPEAKER_EMBEDDING_DIM_KEY = "speaker_embedding_dim";

// `graphDim`: the second axis of the model's speaker_embedding input --
// std::nullopt when the model has no such input, a value <= 0 when the axis is
// dynamic (ORT reports a symbolic axis as -1). Returns the width every
// embedding fed to the model must have, or std::nullopt when none is needed.
// Throws "piper-plus: speaker_embedding: <code> (...)" for invalid-config-dim,
// config-dim-mismatch and dim-unknown. Never guesses 192 or 256.
inline std::optional<int64_t> resolveSpeakerEmbeddingDim(std::optional<int64_t> graphDim,
                                                         const nlohmann::json& configRoot) {
    if (!graphDim) return std::nullopt;

    std::optional<int64_t> configDim;
    if (configRoot.is_object()) {
        const auto it = configRoot.find(SPEAKER_EMBEDDING_DIM_KEY);
        if (it != configRoot.end() && !it->is_null()) {
            if (!it->is_number_integer() || it->get<int64_t>() <= 0) {
                throw std::runtime_error(
                    "piper-plus: speaker_embedding: invalid-config-dim (config.json "
                    "speaker_embedding_dim must be a positive integer, got " +
                    it->dump() + ")");
            }
            configDim = it->get<int64_t>();
        }
    }

    if (*graphDim > 0) {
        if (configDim && *configDim != *graphDim) {
            throw std::runtime_error(
                "piper-plus: speaker_embedding: config-dim-mismatch (the speaker_embedding "
                "input is " +
                std::to_string(*graphDim) + " wide but config.json speaker_embedding_dim is " +
                std::to_string(*configDim) + ")");
        }
        return *graphDim;
    }
    if (configDim) return *configDim;
    throw std::runtime_error(
        "piper-plus: speaker_embedding: dim-unknown (the speaker_embedding input has no "
        "fixed width and config.json has no speaker_embedding_dim)");
}

}  // namespace piper

#endif  // PIPER_PLUS_CONFIG_INTERPRETATION_HPP
