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
//   * checkConfigDtypes(): the JSON type and range of every config.json value
//     the runtime synthesizes with, right after the parse (B-7,
//     [config_file.wrong_dtype]).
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

#include <cstddef>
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

// The JSON type of a parsed value as the wrong-dtype line names it: null /
// boolean / integer (a number written without a fraction or an exponent,
// nlohmann's number_integer and number_unsigned) / number (number_float) /
// string / array / object.
inline const char* jsonTypeName(const nlohmann::json& value) {
    switch (value.type()) {
        case nlohmann::json::value_t::null:
            return "null";
        case nlohmann::json::value_t::boolean:
            return "boolean";
        case nlohmann::json::value_t::number_integer:
        case nlohmann::json::value_t::number_unsigned:
            return "integer";
        case nlohmann::json::value_t::number_float:
            return "number";
        case nlohmann::json::value_t::string:
            return "string";
        case nlohmann::json::value_t::array:
            return "array";
        default:
            return "object";
    }
}

// "piper-plus: config: wrong-dtype (<keypath> is <type>, expected <type>)".
inline std::runtime_error wrongDtype(const std::string& keypath, const nlohmann::json& value,
                                     const char* expected) {
    return std::runtime_error("piper-plus: config: wrong-dtype (" + keypath + " is " +
                              jsonTypeName(value) + ", expected " + expected + ")");
}

// Reads `section[key]` into `out` when it is a number. A null value counts as
// absent; any other type is a broken config (a bool is not a number).
inline bool readScale(const nlohmann::json& section, const char* key, float& out) {
    const auto it = section.find(key);
    if (it == section.end() || it->is_null()) return false;
    if (!it->is_number()) {
        throw wrongDtype(std::string("inference.") + key, *it, "number");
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
// value types (B-7)
// ---------------------------------------------------------------------------

// Every integer of a checked key is at most 2^31 - 1 (C# reads Int32).
constexpr int64_t CONFIG_INT_MAX = 2147483647;

namespace config_detail {

// `parent["key"]`: the map key as a JSON string, with only '"', '\' and
// U+0000..U+001F escaped (\" \\ \b \f \n \r \t, else \u00xx in
// lower-case hex); every other byte as is.
inline std::string mapKeyPath(const std::string& parent, const std::string& key) {
    static const char* const kHex = "0123456789abcdef";
    std::string out = parent + "[\"";
    for (const char ch : key) {
        const auto byte = static_cast<unsigned char>(ch);
        switch (ch) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\b':
                out += "\\b";
                break;
            case '\f':
                out += "\\f";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                if (byte < 0x20) {
                    out += "\\u00";
                    out += kHex[byte >> 4];
                    out += kHex[byte & 0x0f];
                } else {
                    out += ch;
                }
        }
    }
    return out + "\"]";
}

// An integer in [minimum, CONFIG_INT_MAX] (no lower bound without
// `minimum`); a bool or a number with a fraction / exponent is wrong-dtype.
inline void checkConfigInt(const std::string& keypath, const nlohmann::json& value,
                           std::optional<int64_t> minimum) {
    if (!value.is_number_integer()) throw wrongDtype(keypath, value, "integer");
    // nlohmann parses a literal without a sign as number_unsigned (up to
    // 2^64 - 1), one with a minus as number_integer.
    const bool inRange =
        value.is_number_unsigned()
            ? value.get<uint64_t>() <= static_cast<uint64_t>(CONFIG_INT_MAX) &&
                  (!minimum || static_cast<int64_t>(value.get<uint64_t>()) >= *minimum)
            : value.get<int64_t>() <= CONFIG_INT_MAX &&
                  (!minimum || value.get<int64_t>() >= *minimum);
    if (inRange) return;
    const std::string expected =
        minimum ? std::to_string(*minimum) + " to " + std::to_string(CONFIG_INT_MAX)
                : "at most " + std::to_string(CONFIG_INT_MAX);
    throw std::runtime_error("piper-plus: config: out-of-range (" + keypath + " is " +
                             value.dump() + ", expected " + expected + ")");
}

// The member `key` of `object`, or nullptr when it is absent or null (a
// checked key whose value is null is the absent key).
inline const nlohmann::json* presentMember(const nlohmann::json& object, const char* key) {
    const auto it = object.find(key);
    if (it == object.end() || it->is_null()) return nullptr;
    return &*it;
}

// The object at `keypath`, or nullptr when it is absent or null; any other
// type is wrong-dtype.
inline const nlohmann::json* checkedObject(const nlohmann::json& object, const char* key,
                                           const std::string& keypath) {
    const nlohmann::json* value = presentMember(object, key);
    if (value && !value->is_object()) throw wrongDtype(keypath, *value, "object");
    return value;
}

}  // namespace config_detail

// ---------------------------------------------------------------------------
// phoneme_id_aliases (docs/spec/phoneme-alias-contract.toml [config])
// ---------------------------------------------------------------------------

constexpr const char* PHONEME_ID_ALIASES_KEY = "phoneme_id_aliases";

// {alias key: canonical key}: both keys of phoneme_id_map as written there,
// with identical id lists, and no canonical key is itself an alias key (no
// chain, no alias pointing at itself). Absent (or null, the absent key as for the other
// checked keys) is no aliases, which every published model has. Anything
// else throws "piper-plus: config: phoneme_id_aliases: <what is wrong>".
// Run after phoneme_id_map is checked (checkConfigDtypes).
inline void checkPhonemeIdAliases(const nlohmann::json& configRoot) {
    const nlohmann::json* aliases =
        config_detail::presentMember(configRoot, PHONEME_ID_ALIASES_KEY);
    if (!aliases) return;
    const std::string prefix = std::string("piper-plus: config: ") + PHONEME_ID_ALIASES_KEY + ": ";
    if (!aliases->is_object()) {
        throw std::runtime_error(prefix + "is " + config_detail::jsonTypeName(*aliases) +
                                 ", expected an object of string -> string");
    }
    const nlohmann::json* idMap = config_detail::presentMember(configRoot, "phoneme_id_map");
    const auto idsOf = [&](const std::string& key) -> const nlohmann::json* {
        if (!idMap || !idMap->is_object()) return nullptr;
        const auto it = idMap->find(key);
        return it == idMap->end() ? nullptr : &*it;
    };
    for (const auto& item : aliases->items()) {
        const std::string& alias = item.key();
        if (!item.value().is_string()) {
            throw std::runtime_error(prefix + "'" + alias + "' maps to " +
                                     config_detail::jsonTypeName(item.value()) +
                                     ", expected a string");
        }
        const std::string canonical = item.value().get<std::string>();
        const nlohmann::json* aliasIds = idsOf(alias);
        if (!aliasIds) {
            throw std::runtime_error(prefix + "alias '" + alias + "' is not a phoneme_id_map key");
        }
        const nlohmann::json* canonicalIds = idsOf(canonical);
        if (!canonicalIds) {
            throw std::runtime_error(prefix + "canonical key '" + canonical + "' of '" + alias +
                                     "' is not a phoneme_id_map key");
        }
        if (*aliasIds != *canonicalIds) {
            throw std::runtime_error(prefix + "'" + alias + "' has ids " + aliasIds->dump() +
                                     ", its canonical key '" + canonical + "' has " +
                                     canonicalIds->dump());
        }
        // The reverse map leaves alias keys out, so a canonical key that is
        // itself an alias (a chain, or an alias pointing at itself) would
        // leave its id without a name.
        if (aliases->contains(canonical)) {
            throw std::runtime_error(prefix + "canonical key '" + canonical + "' of '" + alias +
                                     "' is itself an alias");
        }
    }
}

// Refuses a config.json value of the wrong JSON type or range
// (docs/spec/inference-input-contract.toml [config_file.wrong_dtype]; the
// canonical is src/python/piper_train/ort_utils.py check_config_dtypes).
// The keys are checked in the contract's order and the first wrong one
// throws "piper-plus: config: wrong-dtype (<keypath> is <type>, expected
// <type>)" or "piper-plus: config: out-of-range (<keypath> is <value>,
// expected <range>)"; loadVoice() adds " [<config path>]". Keys not listed
// (dataset, espeak, language, piper_version, prosody_*, audio.quality,
// unknown keys) are not looked at; phoneme_type and speaker_embedding_dim keep
// their own codes. C++ alone also checks inference.phoneme_silence (an object
// of numbers), the one key it alone synthesizes with (known difference
// cpp-phoneme-silence). `configRoot` is an object (invalid-json otherwise).
inline void checkConfigDtypes(const nlohmann::json& configRoot) {
    using namespace config_detail;
    if (const auto* audio = checkedObject(configRoot, "audio", "audio")) {
        if (const auto* rate = presentMember(*audio, "sample_rate")) {
            checkConfigInt("audio.sample_rate", *rate, 1);
        }
        if (const auto* hop = presentMember(*audio, "hop_size")) {
            // 0 and below fall back to 256 (configHopSize).
            checkConfigInt("audio.hop_size", *hop, std::nullopt);
        }
    }
    if (const auto* inference = checkedObject(configRoot, "inference", "inference")) {
        for (const char* key : {"noise_scale", "length_scale", "noise_w", "noise_scale_w"}) {
            const auto* value = presentMember(*inference, key);
            if (value && (!value->is_number())) {
                throw wrongDtype(std::string("inference.") + key, *value, "number");
            }
        }
        if (const auto* silence =
                checkedObject(*inference, "phoneme_silence", "inference.phoneme_silence")) {
            for (const auto& item : silence->items()) {
                if (!item.value().is_number()) {
                    throw wrongDtype(mapKeyPath("inference.phoneme_silence", item.key()),
                                     item.value(), "number");
                }
            }
        }
    }
    for (const char* key : {"num_speakers", "num_languages", "num_symbols"}) {
        if (const auto* value = presentMember(configRoot, key)) checkConfigInt(key, *value, 0);
    }
    for (const char* key : {"speaker_id_map", "language_id_map"}) {
        if (const auto* idMap = checkedObject(configRoot, key, key)) {
            for (const auto& item : idMap->items()) {
                checkConfigInt(mapKeyPath(key, item.key()), item.value(), 0);
            }
        }
    }
    for (const char* key : {"phoneme_id_map", "phoneme_map"}) {
        const auto* table = checkedObject(configRoot, key, key);
        if (!table) continue;
        const bool ids = std::string(key) == "phoneme_id_map";
        for (const auto& item : table->items()) {
            const std::string path = mapKeyPath(key, item.key());
            if (!item.value().is_array()) throw wrongDtype(path, item.value(), "array");
            std::size_t i = 0;
            for (const auto& element : item.value()) {
                const std::string at = path + "[" + std::to_string(i++) + "]";
                if (ids) {
                    checkConfigInt(at, element, 0);
                } else if (!element.is_string()) {
                    throw wrongDtype(at, element, "string");
                }
            }
        }
    }
    checkPhonemeIdAliases(configRoot);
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
