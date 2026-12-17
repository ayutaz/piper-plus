// ORT session and warmup values used by src/cpp/piper.cpp, shared with
// src/cpp/tests/test_ort_session_contract.cpp.
//
// The contract test used to re-declare every one of these numbers in its own
// namespace and compare the copy against tests/fixtures/ort_session/
// contract.json. That checked the test against the fixture, never the runtime
// against the fixture: changing a value in piper.cpp left the suite green, and
// so did deleting the only call to warmupModel() (issue #1073). Keeping the
// values here and including this header from both sides makes the contract
// test read what the runtime uses.
//
// Header-only and free of onnxruntime, so the contract test stays model-free
// and links nothing but gtest.
//
// Canonical source: docs/spec/ort-session-contract.toml ([session], [warmup],
// [env_vars]).

#ifndef PIPER_PLUS_ORT_SESSION_CONSTANTS_HPP
#define PIPER_PLUS_ORT_SESSION_CONSTANTS_HPP

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace piper {

// ---- [session] ----
// Upper bound for intra-op threads. Beyond 4 threads VITS sees diminishing
// returns and more contention. The auto-detected value is
// min(logical_cores / 2, MAX_INTRA_THREADS).
constexpr int MAX_INTRA_THREADS = 4;
// VITS is one graph with no parallel subgraphs, so inter-op stays at 1.
constexpr int INTER_OP_THREADS = 1;
// "session.dynamic_block_base": finer intra-op work split, lower latency
// variance.
constexpr int DYNAMIC_BLOCK_BASE = 4;

// ---- [warmup] ----
constexpr int DEFAULT_WARMUP_RUNS = 2;
constexpr int WARMUP_PHONEME_LENGTH = 100;
constexpr std::int64_t WARMUP_BOS_TOKEN = 1;
constexpr std::int64_t WARMUP_EOS_TOKEN = 2;
constexpr std::int64_t WARMUP_DUMMY_PHONEME = 8;
constexpr float WARMUP_NOISE_SCALE = 0.4f;
constexpr float WARMUP_LENGTH_SCALE = 1.0f;
constexpr float WARMUP_NOISE_W = 0.5f;
// [warmup.optional_inputs]
constexpr std::int64_t WARMUP_SID_VALUE = 0;
constexpr std::int64_t WARMUP_LID_VALUE = 0;
constexpr std::int64_t WARMUP_PROSODY_FILL = 0;

// ---- [env_vars] ----
constexpr const char* DISABLE_WARMUP_ENV = "PIPER_PLUS_DISABLE_WARMUP";

// The dummy input warmupModel() feeds: BOS, WARMUP_PHONEME_LENGTH - 2 dummy
// phonemes, EOS.
inline std::vector<std::int64_t> makeWarmupPhonemeIds() {
    std::vector<std::int64_t> ids(static_cast<std::size_t>(WARMUP_PHONEME_LENGTH),
                                  WARMUP_DUMMY_PHONEME);
    ids.front() = WARMUP_BOS_TOKEN;
    ids.back() = WARMUP_EOS_TOKEN;
    return ids;
}

// "1", "true" or "yes", case-insensitive, as Python (ort_utils.py /
// voice.py) and C# (SessionFactory.IsTruthyEnv) read the same variables.
// nullptr (unset) and anything else are false.
inline bool isTruthyEnvValue(const char* value) {
    if (value == nullptr) {
        return false;
    }
    std::string lowered(value);
    for (auto& c : lowered) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return lowered == "1" || lowered == "true" || lowered == "yes";
}

inline bool isWarmupDisabledByEnv() { return isTruthyEnvValue(std::getenv(DISABLE_WARMUP_ENV)); }

}  // namespace piper

#endif  // PIPER_PLUS_ORT_SESSION_CONSTANTS_HPP
