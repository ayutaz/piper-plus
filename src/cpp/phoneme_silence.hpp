#ifndef PIPER_PLUS_PHONEME_SILENCE_HPP
#define PIPER_PLUS_PHONEME_SILENCE_HPP

#include <cctype>
#include <map>
#include <stdexcept>
#include <string>

namespace piper {

// The canonical form is one argument, PHONEME:SECONDS.  A legacy
// PHONEME SECONDS pair is kept separate so a colon in a legacy phoneme is not
// reinterpreted as the separator.
struct PhonemeSilenceValue {
    std::string phoneme;
    float seconds;
};

inline bool phonemeSilenceLooksLikeFlag(const std::string& arg) {
    if (arg.size() < 2 || arg[0] != '-') {
        return false;
    }

    // A negative duration remains a valid legacy second argument.  Other
    // dash-prefixed values are options and must not be consumed by a canonical
    // value.
    if (arg.size() > 1 && (std::isdigit(static_cast<unsigned char>(arg[1])) || arg[1] == '.')) {
        return false;
    }
    return true;
}

inline bool phonemeSilenceUsesCanonicalValue(const std::string& first, const std::string* next) {
    const auto separator = first.find(':');
    return separator != std::string::npos &&
           (next == nullptr || phonemeSilenceLooksLikeFlag(*next));
}

inline PhonemeSilenceValue parsePhonemeSilenceValue(const std::string& first,
                                                    const std::string* legacySeconds) {
    if (legacySeconds != nullptr) {
        return {first, std::stof(*legacySeconds)};
    }

    const auto separator = first.find(':');
    if (separator == std::string::npos) {
        throw std::invalid_argument("phoneme silence requires PHONEME:SECONDS");
    }

    return {first.substr(0, separator), std::stof(first.substr(separator + 1))};
}

namespace phoneme_silence_detail {

inline std::string utf8Of(char32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
    return out;
}

}  // namespace phoneme_silence_detail

// Refuses a --phoneme-silence key that the model's config lists in
// phoneme_id_aliases (docs/spec/phoneme-alias-contract.toml
// [phoneme_silence]): the alias shares its canonical key's ids (`,` is the
// PAD id), so a silence after it is not what the model was trained to read.
// `aliases` is PhonemizeConfig::phonemeIdAliases (alias codepoint ->
// canonical key). Throws std::invalid_argument with
// "piper-plus: phoneme-silence: '<key>' is an alias of '<canonical>' in this
// model" for the first such key (in codepoint order).
inline void checkPhonemeSilenceAliases(const std::map<char32_t, float>& silences,
                                       const std::map<char32_t, std::string>& aliases) {
    for (const auto& entry : silences) {
        const auto alias = aliases.find(entry.first);
        if (alias == aliases.end()) continue;
        throw std::invalid_argument("piper-plus: phoneme-silence: '" +
                                    phoneme_silence_detail::utf8Of(entry.first) +
                                    "' is an alias of '" + alias->second + "' in this model");
    }
}

}  // namespace piper

#endif  // PIPER_PLUS_PHONEME_SILENCE_HPP
