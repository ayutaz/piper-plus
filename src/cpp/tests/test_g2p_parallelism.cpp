// Tests for issue #383 Phase 1 — parallel G2P resolution helper.
//
// Mirrors src/python_run/tests/test_voice_g2p_parallel.py's
// `_resolve_g2p_parallelism` checks. The helper is purely arithmetic /
// env-driven so it can be exercised without loading a real model.

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>

#include "g2p_parallelism.hpp"
#include "json.hpp"

using piper_plus::resolveG2pParallelism;
using piper_plus::kG2pAutoParallelismCap;

TEST(G2pParallelism, ZeroOrOneSentenceReturnsOne) {
    EXPECT_EQ(1, resolveG2pParallelism(0));
    EXPECT_EQ(1, resolveG2pParallelism(1));

    // Even an explicit override cannot raise parallelism above n_sentences.
    EXPECT_EQ(1, resolveG2pParallelism(0, "8"));
    EXPECT_EQ(1, resolveG2pParallelism(1, "8"));
}

TEST(G2pParallelism, EnvForceSerial) {
    // "1" is the documented opt-out switch — must always return 1.
    EXPECT_EQ(1, resolveG2pParallelism(10, "1"));
    EXPECT_EQ(1, resolveG2pParallelism(50, "1"));

    // Negative / zero values also collapse to serial.
    EXPECT_EQ(1, resolveG2pParallelism(10, "0"));
    EXPECT_EQ(1, resolveG2pParallelism(10, "-3"));
}

TEST(G2pParallelism, EnvExplicitCappedByNSentences) {
    EXPECT_EQ(3, resolveG2pParallelism(3, "8"));
    EXPECT_EQ(8, resolveG2pParallelism(20, "8"));
    EXPECT_EQ(2, resolveG2pParallelism(5, "2"));
}

TEST(G2pParallelism, EnvLeadingWhitespaceTolerated) {
    EXPECT_EQ(4, resolveG2pParallelism(10, "  4"));
    EXPECT_EQ(4, resolveG2pParallelism(10, "\t4"));
}

TEST(G2pParallelism, EnvGarbageFallsBackToAuto) {
    // Garbage strings must fall through to the auto branch.
    int autoVal = resolveG2pParallelism(10);
    EXPECT_EQ(autoVal, resolveG2pParallelism(10, "garbage"));
    EXPECT_EQ(autoVal, resolveG2pParallelism(10, "abc"));
    EXPECT_EQ(autoVal, resolveG2pParallelism(10, ""));
}

TEST(G2pParallelism, AutoCappedByConstantAndNSentences) {
    // Auto branch never returns more than the cap.
    EXPECT_LE(resolveG2pParallelism(100), kG2pAutoParallelismCap);

    // ... and never more than n_sentences.
    EXPECT_LE(resolveG2pParallelism(2), 2);
    EXPECT_LE(resolveG2pParallelism(3), 3);
}

TEST(G2pParallelism, AutoYieldsAtLeastTwoForMultipleSentences) {
    // For 2+ sentences the auto branch must opt into parallelism (>=2)
    // because that is the whole point of the feature.
    EXPECT_GE(resolveG2pParallelism(8), 2);
    EXPECT_GE(resolveG2pParallelism(50), 2);
}

// ---------------------------------------------------------------------------
// Issue #1081: cross-runtime parsing of PIPER_PLUS_G2P_PARALLELISM.
//
// Reads the g2p_parallelism section of tests/fixtures/ort_session/
// env_parse_cases.json (spec: [env_vars.parsing] of
// docs/spec/ort-session-contract.toml). The intra_threads section does not
// apply: the C++ runtime takes the intra-op thread count from the CLI only and
// never reads PIPER_PLUS_INTRA_THREADS.
// ---------------------------------------------------------------------------

namespace {

namespace fs = std::filesystem;
using nlohmann::json;

constexpr const char* kG2pEnvVar = "PIPER_PLUS_G2P_PARALLELISM";

fs::path searchUp(fs::path dir, const fs::path& needle) {
    for (int depth = 0; depth < 10 && !dir.empty(); ++depth) {
        fs::path candidate = dir / needle;
        std::error_code ec;
        if (fs::exists(candidate, ec)) {
            return candidate;
        }
        if (dir == dir.parent_path()) {
            break;
        }
        dir = dir.parent_path();
    }
    return {};
}

fs::path findEnvParseFixture() {
    const fs::path needle = fs::path("tests") / "fixtures" / "ort_session" / "env_parse_cases.json";
    // The source lives in <repo>/src/cpp/tests; ctest runs from the repo root.
    fs::path found = searchUp(fs::path(__FILE__).parent_path(), needle);
    if (found.empty()) {
        found = searchUp(fs::current_path(), needle);
    }
    return found.empty() ? needle : found;
}

// Removes PIPER_PLUS_G2P_PARALLELISM for the lifetime of the guard so the
// "unset" cases and the auto reference do not see a value from the shell.
class ScopedUnsetEnv {
   public:
    explicit ScopedUnsetEnv(const char* name) : name_(name) {
        if (const char* old = std::getenv(name)) {
            old_ = std::string(old);
        }
        set(nullptr);
    }
    ~ScopedUnsetEnv() { set(old_ ? old_->c_str() : nullptr); }
    ScopedUnsetEnv(const ScopedUnsetEnv&) = delete;
    ScopedUnsetEnv& operator=(const ScopedUnsetEnv&) = delete;

   private:
    void set(const char* value) {
#ifdef _WIN32
        _putenv_s(name_, value ? value : "");
#else
        if (value) {
            setenv(name_, value, 1);
        } else {
            unsetenv(name_);
        }
#endif
    }
    const char* name_;
    std::optional<std::string> old_;
};

}  // namespace

TEST(G2pParallelismEnvParseContract, FixtureCases) {
    const fs::path path = findEnvParseFixture();
    std::ifstream in(path, std::ios::binary);
    ASSERT_TRUE(in.is_open()) << "cannot open " << path << " (cwd=" << fs::current_path() << ")";
    const json doc = json::parse(in);
    const json& section = doc.at("g2p_parallelism");
    ASSERT_EQ(kG2pEnvVar, section.at("env_var").get<std::string>());
    const std::size_t sectionSentences = section.at("n_sentences").get<std::size_t>();

    ScopedUnsetEnv unset(kG2pEnvVar);
    const json& cases = section.at("cases");
    ASSERT_FALSE(cases.empty());
    for (const json& c : cases) {
        const std::string name = c.at("name").get<std::string>();
        const std::size_t n =
            c.contains("n_sentences") ? c.at("n_sentences").get<std::size_t>() : sectionSentences;
        std::optional<std::string> value;
        if (!c.at("value").is_null()) {
            value = c.at("value").get<std::string>();
        }
        const int actual = resolveG2pParallelism(n, value ? value->c_str() : nullptr);

        const json& expected = c.at("expected");
        int want = 0;
        if (expected.is_string()) {
            ASSERT_EQ("auto", expected.get<std::string>()) << name;
            want = resolveG2pParallelism(n, nullptr);
        } else {
            want = expected.get<int>();
        }
        EXPECT_EQ(want, actual) << "case " << name << " (value "
                                << (value ? "\"" + *value + "\"" : std::string("unset"))
                                << ", n_sentences " << n << ")";
    }
}
