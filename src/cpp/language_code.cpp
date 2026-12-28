#include "language_code.hpp"

#include <algorithm>
#include <cctype>
#include <limits>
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

LanguageSelection resolveLanguageId(int64_t id, const ModelConfig& modelConfig) {
    LanguageSelection selection;
    if (!modelConfig.languageIdMap && modelConfig.numLanguages <= 1) {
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

LanguageSelection resolveLanguageOption(const std::string& value, const ModelConfig& modelConfig) {
    if (auto id = parseDecimal(value)) {
        return resolveLanguageId(*id, modelConfig);
    }
    return resolveLanguageCode(value, modelConfig);
}

void applyLanguageSelection(SynthesisConfig& synthesisConfig, const LanguageSelection& selection) {
    if (selection.languageId) {
        synthesisConfig.languageId = selection.languageId;
    }
    synthesisConfig.europeanPortuguese = selection.europeanPortuguese;
}

LanguageSelection synthesisLanguage(const LanguageSelection& engineLanguage,
                                    int64_t optionsLanguageId) {
    LanguageSelection selection;
    if (optionsLanguageId < 0) {
        selection.languageId = engineLanguage.languageId;
        selection.europeanPortuguese = engineLanguage.europeanPortuguese;
        return selection;
    }
    selection.languageId = static_cast<LanguageId>(optionsLanguageId);
    selection.europeanPortuguese = engineLanguage.europeanPortuguese && engineLanguage.languageId &&
                                   *engineLanguage.languageId == optionsLanguageId;
    return selection;
}

}  // namespace piper
