#ifndef PIPER_LANGUAGE_CODE_HPP
#define PIPER_LANGUAGE_CODE_HPP

// Language code -> language id / phonemizer selection, shared by the CLI
// (--language, the --json-input `language` / `language_id` fields) and the
// C API (piper_plus_set_language, piper_plus_language_id,
// piper_plus_phonemize, piper_plus_g2p_phonemize). The callers treat an
// empty code as no language before resolving one.
//
// Rules (Issue #1399 / #1019):
//   - pt / pt-BR / pt-br read Brazilian Portuguese, pt-PT / pt-pt European
//     Portuguese (docs/spec/pt-dialect-contract.toml [language_codes]). All
//     five use the language_id_map entry of "pt"; the dialect only picks the
//     phonemizer. No other spelling (e.g. "PT-pt") is accepted.
//   - The languages of a model (docs/spec/cli-flag-contract.toml
//     [language_resolution] language_set): with a language_id_map, the map's
//     values (num_languages is not read; a map may skip ids); without one,
//     [0, numLanguages) when numLanguages >= 2; otherwise none. An empty
//     language_id_map ({}) is no map (parseModelConfig leaves it unset).
//   - A model with a language_id_map: a code that is not in the map, or a
//     numeric id that is not one of its values, is an error.
//   - A model without a language_id_map: a code passes no language id and
//     the caller warns once. A numeric id does the same when num_languages is
//     absent or 1; with num_languages >= 2 it is fed when inside
//     [0, numLanguages) and an error outside it
//     (tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json). For text
//     input, a code that no phonemizer of this runtime reads ("xx") is an
//     error too (no_map_unknown_text_code); a JSONL phoneme_ids line's code
//     needs no phonemizer and only warns.

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

#include "piper.hpp"

namespace piper {

// A language code split into the language_id_map key and the dialect.
struct NormalizedLanguageCode {
    std::string key;                  // "pt" for all five Portuguese codes
    bool europeanPortuguese = false;  // pt-PT / pt-pt
};

NormalizedLanguageCode normalizeLanguageCode(const std::string& code);

// An unknown language code or an out-of-range language id. what() is the
// contract line (docs/spec/inference-input-contract.toml
// [language_id.error_codes]): "piper-plus: language_id: unknown-language-code
// (...)" / "piper-plus: language_id: out-of-range (...)", printed as is by the
// CLI and returned as is by piper_plus_get_last_error().
class LanguageCodeError : public std::runtime_error {
   public:
    using std::runtime_error::runtime_error;
};

// What a --language value (or a JSON line's language) selects.
struct LanguageSelection {
    // Empty when the model has no language_id_map (the id is left alone).
    std::optional<LanguageId> languageId;
    bool europeanPortuguese = false;
    // The code's language_id_map key ("pt" for the five Portuguese codes), ""
    // for a numeric id. A multilingual model without a language_id_map reads
    // Latin-script text with its rules, and "sv" adds Swedish
    // (piper::multilingualLanguages).
    std::string languageCode;
    // Non-empty when the caller should warn (the model has no language_id_map).
    std::string warning;
};

// The sorted language_id_map keys joined by ", " ("" without a map).
std::string availableLanguageCodes(const ModelConfig& modelConfig);

// A language code ("ja", "pt-PT"). Throws LanguageCodeError when the model
// has a language_id_map that lacks the code.
LanguageSelection resolveLanguageCode(const std::string& code, const ModelConfig& modelConfig);

// Whether the model has a language set: a language_id_map, or numLanguages
// >= 2 without one.
bool hasLanguageSet(const ModelConfig& modelConfig);

// A numeric language id. Throws LanguageCodeError when it is not one of the
// language_id_map's values, or, without a map, outside [0, numLanguages) of a
// model with numLanguages >= 2.
LanguageSelection resolveLanguageId(int64_t id, const ModelConfig& modelConfig);

// Whether a phonemizer of the C++ runtime reads the code: ja, en, zh, ko, es,
// fr, sv and the five Portuguese codes.
bool g2pReadsLanguageCode(const std::string& code);

// A language code for text input: resolveLanguageCode, and without a
// language_id_map a code no phonemizer reads (g2pReadsLanguageCode) throws
// "piper-plus: language_id: unknown-language-code (...)" instead of warning.
LanguageSelection resolveTextLanguageCode(const std::string& code, const ModelConfig& modelConfig);

// The CLI --language value: a decimal id ("5") or a language code
// (resolveTextLanguageCode when textInput, else resolveLanguageCode).
LanguageSelection resolveLanguageOption(const std::string& value, const ModelConfig& modelConfig,
                                        bool textInput = false);

// Puts the selection into the synthesis config (the id only when there is
// one; the dialect and the language code always).
void applyLanguageSelection(SynthesisConfig& synthesisConfig, const LanguageSelection& selection);

// The language of one C API synthesis call, from the language set on the
// engine (piper_plus_set_language; empty when none is set) and the call's
// PiperPlusSynthOptions.language_id:
//   - optionsLanguageId < 0 (the default -1): the engine's id and dialect.
//   - optionsLanguageId >= 0: that id, and the engine's dialect (and language
//     code) only when the engine's language has that same id.
// The result carries no warning.
LanguageSelection synthesisLanguage(const LanguageSelection& engineLanguage,
                                    int64_t optionsLanguageId);

}  // namespace piper

#endif  // PIPER_LANGUAGE_CODE_HPP
