#pragma once

// Phase 1 of issue #383: parallel-G2P helpers shared between
// piper_plus_c_api.cpp and the unit tests in tests/test_g2p_parallelism.cpp.
//
// Mirrors src/python_run/piper_plus/voice.py::_resolve_g2p_parallelism.

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <thread>

namespace piper_plus {

// Auto cap is 4 because the ORT session itself uses ~4 intra-op threads;
// going wider tends to oversubscribe physical cores. PIPER_PLUS_G2P_PARALLELISM
// is the public knob — set "1" to force the strictly-serial pre-issue-383
// path if a third-party G2P backend turns out not to be thread-safe.
constexpr int kG2pAutoParallelismCap = 4;

// Parse an environment value as an integer the way every runtime does
// (issue #1081, [env_vars.parsing] of docs/spec/ort-session-contract.toml):
// surrounding ASCII whitespace is trimmed, then the whole remainder must be a
// base-10 integer with an optional leading '+' or '-' that fits in a signed
// 64-bit integer. "2.5", "3abc", "0x5", "1 2" and "" are not integers and
// return std::nullopt.
inline std::optional<long long> parseEnvInteger(const char* value) {
    if (value == nullptr) {
        return std::nullopt;
    }
    const auto isSpace = [](char c) {
        return c != '\0' && std::strchr(" \t\n\v\f\r", c) != nullptr;
    };
    const auto isDigit = [](char c) { return c >= '0' && c <= '9'; };

    std::string s(value);
    std::size_t begin = 0;
    std::size_t end = s.size();
    while (begin < end && isSpace(s[begin])) ++begin;
    while (end > begin && isSpace(s[end - 1])) --end;
    s = s.substr(begin, end - begin);

    std::size_t i = (!s.empty() && (s[0] == '+' || s[0] == '-')) ? 1 : 0;
    if (i >= s.size()) {
        return std::nullopt;
    }
    for (std::size_t j = i; j < s.size(); ++j) {
        if (!isDigit(s[j])) {
            return std::nullopt;
        }
    }

    errno = 0;
    char* parsedEnd = nullptr;
    const long long n = std::strtoll(s.c_str(), &parsedEnd, 10);
    if (errno == ERANGE || parsedEnd != s.c_str() + s.size()) {
        return std::nullopt;
    }
    return n;
}

// Resolve effective G2P parallelism for nSentences phonemizations.
//
// * 0 / 1 sentences  → returns 1 (skip thread pool entirely).
// * PIPER_PLUS_G2P_PARALLELISM=N<=1 → returns 1 (legacy serial path).
// * PIPER_PLUS_G2P_PARALLELISM=N>=2 → returns min(N, nSentences).
// * unset / not an integer (parseEnvInteger) → auto =
//       min(nSentences, max(2, hwc/2), kG2pAutoParallelismCap).
//
// envOverride is provided for testing; pass nullptr for production.
inline int resolveG2pParallelism(std::size_t nSentences,
                                 const char *envOverride = nullptr) {
    if (nSentences <= 1) {
        return 1;
    }

    const char *env = envOverride ? envOverride : std::getenv("PIPER_PLUS_G2P_PARALLELISM");
    if (const std::optional<long long> n = parseEnvInteger(env)) {
        if (*n <= 1) {
            return 1;
        }
        const unsigned long long capped =
            std::min<unsigned long long>(static_cast<unsigned long long>(*n), nSentences);
        return static_cast<int>(
            std::min<unsigned long long>(capped, static_cast<unsigned long long>(INT_MAX)));
    }

    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 2;
    int half = static_cast<int>(hw / 2);
    int autoN = std::min<int>(static_cast<int>(nSentences),
                              std::max(2, half));
    autoN = std::min(autoN, kG2pAutoParallelismCap);
    return std::max(1, autoN);
}

}  // namespace piper_plus
