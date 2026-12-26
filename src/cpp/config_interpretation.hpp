// How the C++ runtime reads config.json.
//
// One resolver per rule, used by every entry point -- loadVoice()
// (piper.cpp), the CLI (main.cpp) and the C API (piper_plus_c_api.cpp) -- so
// they cannot drift apart:
//
//   * resolveSpeakerEmbeddingDim(): the width of the speaker_embedding input,
//     from the model graph and the config's optional `speaker_embedding_dim`.
//
// The same resolver, name and messages as the other runtimes (#1082): Python
// piper_train/ort_utils.py resolve_speaker_embedding_dim, Rust config.rs,
// Go engine.go, C# SpeakerEmbeddingWidth.cs, WASM config-contract.js.
// Contract: docs/spec/onnx-io-signature.toml [runtime_feed],
// docs/spec/inference-input-contract.toml [speaker_embedding.*]. Cases:
// tests/fixtures/onnx_io_kinds/cases.json (symbolic-embedding-width,
// symbolic-embedding-width-no-config-dim). Tests:
// src/cpp/tests/test_onnx_io_kinds.cpp, test_onnx_io_kinds_cli.cpp.
//
// Depends only on json.hpp.

#ifndef PIPER_PLUS_CONFIG_INTERPRETATION_HPP
#define PIPER_PLUS_CONFIG_INTERPRETATION_HPP

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

#include "json.hpp"

namespace piper {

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
