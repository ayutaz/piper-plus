/**
 * test_c_api_synth_cancel.cpp — piper_plus_synth_cancel stops the C API
 * iterator part-way (issue #1416, model required).
 *
 * piper_plus_synth_start keeps the engine busy until the last
 * piper_plus_synth_next. A caller that stopped before the last chunk (a
 * cancelled Kotlin Flow, a Swift / Dart / Godot loop that breaks early) left
 * the engine busy for good: every later call returned PIPER_PLUS_ERR_BUSY.
 * piper_plus_synth_cancel drops the rest of the iterator and frees the
 * engine; when no iterator is running it does nothing.
 *
 * The rule is [iterator_cancel] in docs/spec/streaming-api-contract.toml.
 *
 * Uses the in-tree model test/models/multilingual-test-medium.onnx. Skips if
 * the model is missing; the gate in test_c_api_integration.cpp
 * (CApiIntegrationGate) fails in that case.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "piper.hpp"
#include "piper_plus.h"

namespace fs = std::filesystem;

namespace {

// Three sentences, so a stop after the first chunk is part-way.
constexpr const char* kThreeSentences = "Hello world. This is a test. Goodbye.";

PiperPlusEngine* g_cancel_engine = nullptr;
bool g_cancel_model_found = false;

// Drives a fresh iterator to the end and returns the number of chunks, or -1
// if any call failed.
int runToEnd(PiperPlusEngine* engine, const char* text) {
    auto opts = piper_plus_default_options();
    if (piper_plus_synth_start(engine, text, &opts) != PIPER_PLUS_OK) {
        return -1;
    }
    int chunks = 0;
    for (;;) {
        PiperPlusAudioChunk chunk = {};
        const PiperPlusStatus rc = piper_plus_synth_next(engine, &chunk);
        if (rc < 0) {
            return -1;
        }
        ++chunks;
        if (rc == PIPER_PLUS_DONE || chunks > 16) {
            return chunks;
        }
    }
}

}  // namespace

class CApiSynthCancelTest : public ::testing::Test {
   protected:
    static void SetUpTestSuite() {
        for (const auto& path : {"test/models/multilingual-test-medium.onnx",
                                 "../test/models/multilingual-test-medium.onnx",
                                 "../../test/models/multilingual-test-medium.onnx"}) {
            if (!fs::exists(path)) {
                continue;
            }
            static std::string modelPath = path;
            static std::string configPath = modelPath + ".json";
            if (!fs::exists(configPath)) {
                break;
            }
            g_cancel_model_found = true;
            PiperPlusConfig config = {};
            config.model_path = modelPath.c_str();
            config.config_path = configPath.c_str();
            config.provider = "cpu";
            config.num_threads = 0;
            if (piper_plus_create(&config, &g_cancel_engine) != PIPER_PLUS_OK) {
                g_cancel_engine = nullptr;
            }
            break;
        }
    }

    static void TearDownTestSuite() {
        if (g_cancel_engine) {
            piper_plus_free(g_cancel_engine);
            g_cancel_engine = nullptr;
        }
    }

    void SetUp() override {
        if (!g_cancel_model_found) {
            GTEST_SKIP() << "Test model not found; skipping synth_cancel test";
        }
        ASSERT_NE(g_cancel_engine, nullptr) << piper_plus_get_last_error();
    }

    void TearDown() override {
        // Leave the shared engine idle even when an assertion failed mid-way.
        if (g_cancel_engine) {
            piper_plus_synth_cancel(g_cancel_engine);
        }
    }
};

// Stop after the first of three chunks: the engine is free again, the old
// iterator is gone, and the next synthesis runs every sentence of its own text.
TEST_F(CApiSynthCancelTest, CancelMidStreamFreesTheEngine) {
    auto opts = piper_plus_default_options();
    ASSERT_EQ(piper_plus_synth_start(g_cancel_engine, kThreeSentences, &opts), PIPER_PLUS_OK)
        << piper_plus_get_last_error();
    PiperPlusAudioChunk chunk = {};
    ASSERT_EQ(piper_plus_synth_next(g_cancel_engine, &chunk), PIPER_PLUS_OK)
        << piper_plus_get_last_error();
    ASSERT_EQ(chunk.is_last, 0);

    // Without cancel the engine is still busy here.
    float* samples = nullptr;
    int32_t numSamples = 0;
    int32_t sampleRate = 0;
    ASSERT_EQ(
        piper_plus_synthesize(g_cancel_engine, "Busy.", &opts, &samples, &numSamples, &sampleRate),
        PIPER_PLUS_ERR_BUSY);

    EXPECT_EQ(piper_plus_synth_cancel(g_cancel_engine), PIPER_PLUS_OK)
        << piper_plus_get_last_error();

    // The cancelled iterator hands over nothing more.
    PiperPlusAudioChunk after = {};
    EXPECT_EQ(piper_plus_synth_next(g_cancel_engine, &after), PIPER_PLUS_ERR);

    // One-shot synthesis works.
    samples = nullptr;
    numSamples = 0;
    EXPECT_EQ(
        piper_plus_synthesize(g_cancel_engine, "Again.", &opts, &samples, &numSamples, &sampleRate),
        PIPER_PLUS_OK)
        << piper_plus_get_last_error();
    EXPECT_GT(numSamples, 0);
    piper_plus_free_audio(samples);

    // A new iterator starts from its own first sentence and runs all of them:
    // one inference per sentence, none left over from the cancelled text.
    const auto base = piper::synthesisRunCount();
    EXPECT_EQ(runToEnd(g_cancel_engine, kThreeSentences), 3);
    EXPECT_EQ(piper::synthesisRunCount() - base, 3u);
}

// The options synth_start applied are undone by cancel, as by the last
// synth_next. applySynthOptions keeps a language_id of -1 as it is, so a
// language_id that stayed from the cancelled synth_start would change the
// audio of a later call that passes -1.
TEST_F(CApiSynthCancelTest, CancelRestoresTheEngineOptions) {
    const int32_t es = piper_plus_language_id(g_cancel_engine, "es");
    ASSERT_GE(es, 0);
    auto deterministic = piper_plus_default_options();
    deterministic.noise_scale = 0.0f;
    deterministic.noise_w = 0.0f;
    ASSERT_LT(deterministic.language_id, 0);

    auto synthesized = [&](const PiperPlusSynthOptions& o) {
        float* samples = nullptr;
        int32_t numSamples = 0;
        int32_t sampleRate = 0;
        EXPECT_EQ(piper_plus_synthesize(g_cancel_engine, "Hello world.", &o, &samples, &numSamples,
                                        &sampleRate),
                  PIPER_PLUS_OK)
            << piper_plus_get_last_error();
        std::vector<float> out(samples, samples + numSamples);
        piper_plus_free_audio(samples);
        return out;
    };
    const auto before = synthesized(deterministic);
    ASSERT_FALSE(before.empty());
    auto spanish = deterministic;
    spanish.language_id = es;
    ASSERT_NE(synthesized(spanish), before) << "language_id must change the audio";

    ASSERT_EQ(piper_plus_synth_start(g_cancel_engine, kThreeSentences, &spanish), PIPER_PLUS_OK)
        << piper_plus_get_last_error();
    PiperPlusAudioChunk chunk = {};
    ASSERT_EQ(piper_plus_synth_next(g_cancel_engine, &chunk), PIPER_PLUS_OK)
        << piper_plus_get_last_error();
    ASSERT_EQ(piper_plus_synth_cancel(g_cancel_engine), PIPER_PLUS_OK);

    EXPECT_EQ(synthesized(deterministic), before)
        << "language_id of the cancelled synth_start stayed on the engine";
}

// A second cancel finds no iterator and does nothing.
TEST_F(CApiSynthCancelTest, CancelTwiceIsSafe) {
    auto opts = piper_plus_default_options();
    ASSERT_EQ(piper_plus_synth_start(g_cancel_engine, kThreeSentences, &opts), PIPER_PLUS_OK);
    PiperPlusAudioChunk chunk = {};
    ASSERT_EQ(piper_plus_synth_next(g_cancel_engine, &chunk), PIPER_PLUS_OK);

    EXPECT_EQ(piper_plus_synth_cancel(g_cancel_engine), PIPER_PLUS_OK);
    EXPECT_EQ(piper_plus_synth_cancel(g_cancel_engine), PIPER_PLUS_OK);

    EXPECT_EQ(runToEnd(g_cancel_engine, kThreeSentences), 3);
}

// Cancel right after synth_start (no chunk taken yet) also frees the engine.
TEST_F(CApiSynthCancelTest, CancelBeforeTheFirstChunkFreesTheEngine) {
    auto opts = piper_plus_default_options();
    ASSERT_EQ(piper_plus_synth_start(g_cancel_engine, kThreeSentences, &opts), PIPER_PLUS_OK);
    EXPECT_EQ(piper_plus_synth_cancel(g_cancel_engine), PIPER_PLUS_OK);
    EXPECT_EQ(runToEnd(g_cancel_engine, kThreeSentences), 3);
}

// With no iterator (never started), cancel is a no-op that returns OK.
TEST_F(CApiSynthCancelTest, CancelWhenIdleIsANoOp) {
    EXPECT_EQ(piper_plus_synth_cancel(g_cancel_engine), PIPER_PLUS_OK);
    PiperPlusAudioChunk chunk = {};
    EXPECT_EQ(piper_plus_synth_next(g_cancel_engine, &chunk), PIPER_PLUS_ERR)
        << "cancel must not start an iterator";
    EXPECT_EQ(runToEnd(g_cancel_engine, kThreeSentences), 3);
}

// After PIPER_PLUS_DONE the iterator is already finished; cancel does nothing.
TEST_F(CApiSynthCancelTest, CancelAfterDoneIsANoOp) {
    ASSERT_EQ(runToEnd(g_cancel_engine, kThreeSentences), 3);
    EXPECT_EQ(piper_plus_synth_cancel(g_cancel_engine), PIPER_PLUS_OK);
    EXPECT_EQ(runToEnd(g_cancel_engine, kThreeSentences), 3);
}

// NULL is rejected like every other C API call, without crashing.
TEST_F(CApiSynthCancelTest, CancelNullEngineIsSafe) {
    EXPECT_EQ(piper_plus_synth_cancel(nullptr), PIPER_PLUS_ERR);
    EXPECT_NE(std::string(piper_plus_get_last_error()).find("NULL"), std::string::npos);
}
