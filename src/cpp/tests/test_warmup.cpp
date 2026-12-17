// Issue #1073: ORT warmup against the real ModelSession.
//
// warmupModel() existed but nothing called it after #579, so the CLI and the
// C API served every first request cold, and `--no-warmup` /
// PIPER_PLUS_DISABLE_WARMUP had nothing to switch off. These tests count the
// ORT Run() calls warmupModel() completes (piper::warmupRunCount()) instead
// of trusting a log line, and check the env var the way the other runtimes
// read it (docs/spec/ort-session-contract.toml [env_vars]).
//
// The C API side is in test_c_api_integration.cpp (piper_plus_create), and
// the CLI side runs the piper-plus binary from ctest (src/cpp/tests/
// CMakeLists.txt, cli_warmup_*).

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "../ort_session_constants.hpp"
#include "../piper.hpp"

namespace fs = std::filesystem;

namespace {

std::optional<std::string> findModel() {
    const std::vector<std::string> searchPaths = {
        "test/models/multilingual-test-medium.onnx",
        "../test/models/multilingual-test-medium.onnx",
        "../../test/models/multilingual-test-medium.onnx",
        "../../../test/models/multilingual-test-medium.onnx",
    };
    for (const auto& p : searchPaths) {
        if (fs::exists(p) && fs::exists(p + ".json")) {
            return p;
        }
    }
    return std::nullopt;
}

void setEnv(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

void unsetEnv(const char* name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

// Restores PIPER_PLUS_DISABLE_WARMUP so one case cannot leak into the next.
class ScopedWarmupEnv {
   public:
    explicit ScopedWarmupEnv(const char* value) {
        if (const char* old = std::getenv(piper::DISABLE_WARMUP_ENV)) {
            saved_ = old;
        }
        setEnv(piper::DISABLE_WARMUP_ENV, value);
    }
    ~ScopedWarmupEnv() {
        if (saved_) {
            setEnv(piper::DISABLE_WARMUP_ENV, saved_->c_str());
        } else {
            unsetEnv(piper::DISABLE_WARMUP_ENV);
        }
    }
    ScopedWarmupEnv(const ScopedWarmupEnv&) = delete;
    ScopedWarmupEnv& operator=(const ScopedWarmupEnv&) = delete;

   private:
    std::optional<std::string> saved_;
};

}  // namespace

// The in-tree model is committed (test/models), so a missing model is a
// broken checkout, not a reason to skip.
TEST(WarmupGate, InTreeModelIsPresent) {
    ASSERT_TRUE(findModel().has_value())
        << "test/models/multilingual-test-medium.onnx(.json) not found from " << fs::current_path();
}

// loadVoice reads the CMU / pinyin dictionaries next to the model, which
// takes seconds, so the suite loads one voice and every case reuses it.
class WarmupTest : public ::testing::Test {
   protected:
    static piper::PiperConfig config;
    static std::unique_ptr<piper::Voice> loaded;

    static void SetUpTestSuite() {
        const auto model = findModel();
        if (!model) {
            return;
        }
        loaded = std::make_unique<piper::Voice>();
        std::optional<piper::SpeakerId> speakerId;
        piper::loadVoice(config, *model, *model + ".json", *loaded, speakerId, "cpu", 0, 1);
    }
    static void TearDownTestSuite() { loaded.reset(); }

    void SetUp() override {
        if (!loaded) {
            GTEST_SKIP() << "in-tree model not found (see WarmupGate)";
        }
        // Clear any value inherited from the shell running ctest.
        unsetEnv(piper::DISABLE_WARMUP_ENV);
    }
};

piper::PiperConfig WarmupTest::config;
std::unique_ptr<piper::Voice> WarmupTest::loaded;

TEST_F(WarmupTest, DefaultRunsCallOrtRunTheContractNumberOfTimes) {
    const auto before = piper::warmupRunCount();
    const int completed = piper::warmupModel(loaded->session);
    EXPECT_EQ(completed, piper::DEFAULT_WARMUP_RUNS);
    EXPECT_EQ(piper::warmupRunCount() - before,
              static_cast<std::uint64_t>(piper::DEFAULT_WARMUP_RUNS));
}

TEST_F(WarmupTest, ExplicitRunCountIsHonoured) {
    const auto before = piper::warmupRunCount();
    EXPECT_EQ(piper::warmupModel(loaded->session, 3), 3);
    EXPECT_EQ(piper::warmupRunCount() - before, 3u);
}

TEST_F(WarmupTest, NonPositiveRunsDoNothing) {
    const auto before = piper::warmupRunCount();
    EXPECT_EQ(piper::warmupModel(loaded->session, 0), 0);
    EXPECT_EQ(piper::warmupModel(loaded->session, -1), 0);
    EXPECT_EQ(piper::warmupRunCount(), before);
}

TEST_F(WarmupTest, TruthyEnvSkipsWarmup) {
    for (const char* value : {"1", "true", "TRUE", "yes", "Yes"}) {
        ScopedWarmupEnv env(value);
        const auto before = piper::warmupRunCount();
        EXPECT_EQ(piper::warmupModel(loaded->session), 0) << "value=" << value;
        EXPECT_EQ(piper::warmupRunCount(), before) << "value=" << value;
    }
}

TEST_F(WarmupTest, OtherEnvValuesStillWarmUp) {
    for (const char* value : {"0", "false", "no", ""}) {
        ScopedWarmupEnv env(value);
        const auto before = piper::warmupRunCount();
        EXPECT_EQ(piper::warmupModel(loaded->session), piper::DEFAULT_WARMUP_RUNS)
            << "value=" << value;
        EXPECT_EQ(piper::warmupRunCount() - before,
                  static_cast<std::uint64_t>(piper::DEFAULT_WARMUP_RUNS))
            << "value=" << value;
    }
}

// The session stays usable for real synthesis after the dummy runs.
TEST_F(WarmupTest, SynthesisStillWorksAfterWarmup) {
    ASSERT_EQ(piper::warmupModel(loaded->session), piper::DEFAULT_WARMUP_RUNS);
    std::vector<int16_t> audio;
    piper::SynthesisResult result;
    piper::textToAudio(config, *loaded, "Hello world.", audio, result, nullptr);
    EXPECT_FALSE(audio.empty());
}
