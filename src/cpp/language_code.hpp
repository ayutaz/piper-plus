#ifndef PIPER_LANGUAGE_CODE_HPP
#define PIPER_LANGUAGE_CODE_HPP

// Language code -> language id / phonemizer selection, shared by the CLI
// (--language, the --json-input `language` / `language_id` fields) and the
// C API (piper_plus_language_id, piper_plus_phonemize,
// piper_plus_g2p_phonemize).
//
// Rules (Issue #1399 / #1019):
//   - pt / pt-BR / pt-br read Brazilian Portuguese, pt-PT / pt-pt European
//     Portuguese (docs/spec/pt-dialect-contract.toml [language_codes]). All
//     five use the language_id_map entry of "pt"; the dialect only picks the
//     phonemizer. No other spelling (e.g. "PT-pt") is accepted.
//   - A model with a language_id_map: a code that is not in the map, or a
//     numeric id outside [0, numLanguages), is an error.
//   - A model without a language_id_map: the code passes no language id and
//     the caller warns once.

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

NormalizedLanguageCode normalizeLanguageCode(const std::string &code);

// An unknown language code or an out-of-range language id.
class LanguageCodeError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// What a --language value (or a JSON line's language) selects.
struct LanguageSelection {
  // Empty when the model has no language_id_map (the id is left alone).
  std::optional<LanguageId> languageId;
  bool europeanPortuguese = false;
  // Non-empty when the caller should warn (the model has no language_id_map).
  std::string warning;
};

// The sorted language_id_map keys joined by ", " ("" without a map).
std::string availableLanguageCodes(const ModelConfig &modelConfig);

// A language code ("ja", "pt-PT"). Throws LanguageCodeError when the model
// has a language_id_map that lacks the code.
LanguageSelection resolveLanguageCode(const std::string &code,
                                      const ModelConfig &modelConfig);

// A numeric language id. Throws LanguageCodeError when it is outside
// [0, numLanguages) of a multilingual model (one with a language_id_map or
// numLanguages > 1).
LanguageSelection resolveLanguageId(int64_t id, const ModelConfig &modelConfig);

// The CLI --language value: a decimal id ("5") or a language code.
LanguageSelection resolveLanguageOption(const std::string &value,
                                        const ModelConfig &modelConfig);

// Puts the selection into the synthesis config (the id only when there is
// one; the dialect always).
void applyLanguageSelection(SynthesisConfig &synthesisConfig,
                            const LanguageSelection &selection);

} // namespace piper

#endif // PIPER_LANGUAGE_CODE_HPP
