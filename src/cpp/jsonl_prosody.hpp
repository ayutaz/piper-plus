// JSONL `prosody_features` reader for the CLI's --json-input (Issue #1086).
//
// Contract: docs/spec/inference-input-contract.toml [prosody_features.jsonl]
// and [prosody_features.error_codes]. Each element of the field may be
//
//   object  {"a1": .., "a2": .., "a3": ..}   unknown keys are ignored
//   array   [a1, a2, a3]                       exactly 3 integers
//   null                                       the same as [0, 0, 0]
//
// and the forms may be mixed within one line. A missing field or
// `"prosody_features": null` means "no prosody" (std::nullopt). The element
// count must equal len(phoneme_ids); it is checked here, at parse time, so the
// check happens before short-text padding and whether or not the model has the
// prosody_features input.
//
// Header-only (json.hpp only, no onnxruntime) so the contract test can load
// tests/fixtures/phoneme_input/jsonl_prosody_cases.json without a model.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "json.hpp"

namespace piper {

// Rejected `prosody_features`. what() is
// "piper-plus: prosody_features: <code> (<details>)"; code() is one of
// not-a-list / wrong-shape-time-dim / wrong-shape-feature-dim / invalid-element /
// out-of-range.
class JsonlProsodyError : public std::runtime_error {
   public:
    JsonlProsodyError(std::string code, const std::string& details)
        : std::runtime_error("piper-plus: prosody_features: " + code + " (" + details + ")"),
          code_(std::move(code)) {}
    const std::string& code() const noexcept { return code_; }

   private:
    std::string code_;
};

// One [a1, a2, a3] row per phoneme id.
using JsonlProsodyRow = std::array<int, 3>;

namespace jsonl_prosody_detail {

// An integer JSON number that fits in int. Booleans and floats are not
// integers here (nlohmann reports `true` as boolean, `3.5` as float).
inline int intValue(const nlohmann::json& value, std::size_t index, const char* what) {
    bool ok = false;
    std::int64_t v = 0;
    if (value.is_number_unsigned()) {
        const auto u = value.get<std::uint64_t>();
        // An integer above int64 is out-of-range (B-2, case prosody-2p63 of
        // tests/fixtures/onnx_io_kinds/invalid_input_cases.json), not a
        // non-integer.
        if (u > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            throw JsonlProsodyError("out-of-range", "element " + std::to_string(index) + ": " +
                                                        what +
                                                        " is outside int64: " + value.dump());
        }
        ok = u <= static_cast<std::uint64_t>(std::numeric_limits<int>::max());
        v = static_cast<std::int64_t>(u);
    } else if (value.is_number_integer()) {
        v = value.get<std::int64_t>();
        ok = v >= std::numeric_limits<int>::min() && v <= std::numeric_limits<int>::max();
    }
    if (!ok) {
        throw JsonlProsodyError("invalid-element", "element " + std::to_string(index) + ": " +
                                                       what +
                                                       " is not an integer: " + value.dump());
    }
    return static_cast<int>(v);
}

}  // namespace jsonl_prosody_detail

// Decode `lineRoot["prosody_features"]` for a line with `phonemeIdCount` ids.
// Returns std::nullopt when the field is absent or null. Throws
// JsonlProsodyError when the field breaks the contract.
inline std::optional<std::vector<JsonlProsodyRow>> parseJsonlProsody(const nlohmann::json& lineRoot,
                                                                     std::size_t phonemeIdCount) {
    using jsonl_prosody_detail::intValue;

    const auto field = lineRoot.find("prosody_features");
    if (field == lineRoot.end() || field->is_null()) {
        return std::nullopt;
    }
    if (!field->is_array()) {
        throw JsonlProsodyError(
            "not-a-list", std::string("expected an array or null, got ") + field->type_name());
    }
    if (field->size() != phonemeIdCount) {
        throw JsonlProsodyError("wrong-shape-time-dim",
                                std::to_string(field->size()) + " elements for " +
                                    std::to_string(phonemeIdCount) + " phoneme_ids");
    }

    static const char* const kKeys[3] = {"a1", "a2", "a3"};
    std::vector<JsonlProsodyRow> rows;
    rows.reserve(field->size());
    for (std::size_t i = 0; i < field->size(); ++i) {
        const auto& element = (*field)[i];
        JsonlProsodyRow row{0, 0, 0};
        if (element.is_null()) {
            // [0, 0, 0]
        } else if (element.is_object()) {
            for (std::size_t k = 0; k < 3; ++k) {
                const auto it = element.find(kKeys[k]);
                if (it == element.end()) {
                    throw JsonlProsodyError(
                        "invalid-element",
                        "element " + std::to_string(i) + ": object lacks \"" + kKeys[k] + "\"");
                }
                row[k] = intValue(*it, i, kKeys[k]);
            }
        } else if (element.is_array()) {
            if (element.size() != 3) {
                throw JsonlProsodyError("wrong-shape-feature-dim",
                                        "element " + std::to_string(i) + " has " +
                                            std::to_string(element.size()) + " values, expected 3");
            }
            for (std::size_t k = 0; k < 3; ++k) {
                row[k] = intValue(element[k], i, kKeys[k]);
            }
        } else {
            throw JsonlProsodyError(
                "invalid-element",
                "element " + std::to_string(i) +
                    " is not an object, a 3-item array or null: " + element.dump());
        }
        rows.push_back(row);
    }
    return rows;
}

}  // namespace piper
