#include "language_code.hpp"

#include <algorithm>
#include <cctype>
#include <limits>
#include <set>
#include <vector>

namespace piper {

NormalizedLanguageCode normalizeLanguageCode(const std::string& code) {
    // docs/spec/pt-dialect-contract.toml [language_codes]: exactly these five.
    if (code == "pt" || code == "pt-BR" || code == "pt-br") {
        return {"pt", false};
    }
    if (code == "pt-PT" || code == "pt-pt") {
        return {"pt", true};
    }
    return {code, false};
}

std::string availableLanguageCodes(const ModelConfig& modelConfig) {
    if (!modelConfig.languageIdMap) {
        return "";
    }
    std::vector<std::string> codes;
    codes.reserve(modelConfig.languageIdMap->size());
    for (const auto& [code, id] : *modelConfig.languageIdMap) {
        codes.push_back(code);
    }
    std::sort(codes.begin(), codes.end());
    std::string joined;
    for (const auto& code : codes) {
        if (!joined.empty()) joined += ", ";
        joined += code;
    }
    return joined;
}

LanguageSelection resolveLanguageCode(const std::string& code, const ModelConfig& modelConfig) {
    const auto normalized = normalizeLanguageCode(code);
    LanguageSelection selection;
    selection.europeanPortuguese = normalized.europeanPortuguese;
    selection.languageCode = normalized.key;

    if (!modelConfig.languageIdMap) {
        selection.warning = "Model config has no language_id_map; language '" + code +
                            "' is not passed to the model as a language id";
        return selection;
    }

    auto it = modelConfig.languageIdMap->find(normalized.key);
    if (it == modelConfig.languageIdMap->end()) {
        throw LanguageCodeError("piper-plus: language_id: unknown-language-code ('" + code +
                                "'; available: " + availableLanguageCodes(modelConfig) + ")");
    }
    selection.languageId = it->second;
    return selection;
}

bool hasLanguageSet(const ModelConfig& modelConfig) {
    return modelConfig.languageIdMap || modelConfig.numLanguages > 1;
}

namespace {

// The ids of the language_id_map, sorted and without repeats.
std::vector<LanguageId> mapLanguageIds(const ModelConfig& modelConfig) {
    std::vector<LanguageId> ids;
    for (const auto& [code, id] : *modelConfig.languageIdMap) {
        ids.push_back(id);
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return ids;
}

}  // namespace

LanguageSelection resolveLanguageId(int64_t id, const ModelConfig& modelConfig) {
    LanguageSelection selection;
    if (modelConfig.languageIdMap) {
        // The map's values, whatever num_languages says: the producer writes
        // num_languages = max(id) + 1, so a map may skip ids, and a config may
        // carry a stale count (cli-flag-contract.toml [language_resolution]
        // language_set).
        const auto ids = mapLanguageIds(modelConfig);
        if (std::binary_search(ids.begin(), ids.end(), id)) {
            selection.languageId = static_cast<LanguageId>(id);
            return selection;
        }
        const bool contiguous = !ids.empty() && ids.front() == 0 &&
                                ids.back() == static_cast<LanguageId>(ids.size() - 1);
        std::string detail = "language id " + std::to_string(id) + " is out of range ";
        if (contiguous) {
            detail += "[0, " + std::to_string(ids.size()) + ")";
        } else {
            detail += "(the language_id_map has ids";
            for (size_t i = 0; i < ids.size(); ++i) {
                detail += (i == 0 ? " " : ", ") + std::to_string(ids[i]);
            }
            detail += ")";
        }
        throw LanguageCodeError("piper-plus: language_id: out-of-range (" + detail + ")");
    }
    if (modelConfig.numLanguages <= 1) {
        selection.warning = "Model config has no language_id_map; language id " +
                            std::to_string(id) + " is not passed to the model";
        return selection;
    }
    if (id < 0 || id >= modelConfig.numLanguages) {
        throw LanguageCodeError("piper-plus: language_id: out-of-range (language id " +
                                std::to_string(id) + " is out of range [0, " +
                                std::to_string(modelConfig.numLanguages) + "))");
    }
    selection.languageId = static_cast<LanguageId>(id);
    return selection;
}

namespace {

// A decimal integer with an optional leading '-' and nothing else.
std::optional<int64_t> parseDecimal(const std::string& value) {
    size_t start = (!value.empty() && value[0] == '-') ? 1 : 0;
    if (start == value.size()) return std::nullopt;
    for (size_t i = start; i < value.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(value[i]))) return std::nullopt;
    }
    try {
        return static_cast<int64_t>(std::stoll(value));
    } catch (const std::out_of_range&) {
        // Too large for int64: still out of range for any model.
        return start ? std::numeric_limits<int64_t>::min() : std::numeric_limits<int64_t>::max();
    }
}

}  // namespace

bool g2pReadsLanguageCode(const std::string& code) {
    // The languages phonemizeText dispatches to (piper.cpp) and the five
    // Portuguese codes of docs/spec/pt-dialect-contract.toml [language_codes].
    static const std::set<std::string> codes = {
        "ja", "en", "zh", "ko", "es", "fr", "sv", "pt", "pt-BR", "pt-br", "pt-PT", "pt-pt",
    };
    return codes.count(code) > 0;
}

LanguageSelection resolveTextLanguageCode(const std::string& code, const ModelConfig& modelConfig) {
    if (!modelConfig.languageIdMap && !g2pReadsLanguageCode(code)) {
        throw LanguageCodeError(
            "piper-plus: language_id: unknown-language-code ('" + code +
            "'; the model has no language_id_map and no phonemizer reads the code; "
            "phonemizers: en, es, fr, ja, ko, pt, pt-BR, pt-PT, sv, zh)");
    }
    return resolveLanguageCode(code, modelConfig);
}

LanguageSelection resolveLanguageOption(const std::string& value, const ModelConfig& modelConfig,
                                        bool textInput) {
    if (auto id = parseDecimal(value)) {
        return resolveLanguageId(*id, modelConfig);
    }
    return textInput ? resolveTextLanguageCode(value, modelConfig)
                     : resolveLanguageCode(value, modelConfig);
}

void applyLanguageSelection(SynthesisConfig& synthesisConfig, const LanguageSelection& selection) {
    if (selection.languageId) {
        synthesisConfig.languageId = selection.languageId;
    }
    synthesisConfig.europeanPortuguese = selection.europeanPortuguese;
    synthesisConfig.languageCode = selection.languageCode;
}

LanguageSelection synthesisLanguage(const LanguageSelection& engineLanguage,
                                    int64_t optionsLanguageId) {
    LanguageSelection selection;
    if (optionsLanguageId < 0) {
        selection.languageId = engineLanguage.languageId;
        selection.europeanPortuguese = engineLanguage.europeanPortuguese;
        selection.languageCode = engineLanguage.languageCode;
        return selection;
    }
    selection.languageId = static_cast<LanguageId>(optionsLanguageId);
    const bool sameLanguage =
        engineLanguage.languageId && *engineLanguage.languageId == optionsLanguageId;
    selection.europeanPortuguese = engineLanguage.europeanPortuguese && sameLanguage;
    selection.languageCode = sameLanguage ? engineLanguage.languageCode : std::string();
    return selection;
}

}  // namespace piper
