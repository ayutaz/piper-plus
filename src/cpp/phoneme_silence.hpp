#ifndef PIPER_PLUS_PHONEME_SILENCE_HPP
#define PIPER_PLUS_PHONEME_SILENCE_HPP

#include <cctype>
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

}  // namespace piper

#endif  // PIPER_PLUS_PHONEME_SILENCE_HPP
