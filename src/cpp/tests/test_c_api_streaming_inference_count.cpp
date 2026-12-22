/**
 * test_c_api_streaming_inference_count.cpp — the C API streaming entry points
 * infer one sentence at a time (issue #1089, model required).
 *
 * piper_plus_synth_start / piper_plus_synth_next and
 * piper_plus_synthesize_streaming(_ex) are meant to synthesize one sentence
 * per chunk, when that chunk is reached, rather than the whole text up front
 * (the #1017 pattern). Audio alone cannot tell the two apart, so these tests
 * count the synthesis ORT Run() calls through piper::synthesisRunCount().
 *
 * Inputs and expected sentences come from the shared fixture
 * tests/fixtures/text_splitter/contract.json (split_cases). For each case:
 *   - inferences == len(expected) and chunks == len(expected);
 *   - laziness: synth_start runs no inference, and the k-th chunk (or the k-th
 *     callback) has seen exactly k inferences;
 *   - is_last is set on the last chunk only.
 *
 * len(expected) == 0 differs from the other runtimes by API shape, not by
 * count: synth_next still returns one PIPER_PLUS_DONE chunk, empty and
 * is_last = 1 (docs/spec/streaming-api-contract.toml [empty_input]), and the
 * callbacks are not called. Zero inferences either way.
 *
 * Uses the in-tree model test/models/multilingual-test-medium.onnx
 * (6 languages: ja/en/zh/es/fr/pt). Skips if the model is missing; the gate
 * in test_c_api_integration.cpp (CApiIntegrationGate) fails in that case.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "json.hpp"
#include "piper.hpp"
#include "piper_plus.h"

namespace fs = std::filesystem;

namespace {

struct SplitCase {
    std::string input;
    std::vector<std::string> expected;
};

fs::path findFixturePath() {
    const fs::path needle = fs::path("tests") / "fixtures" / "text_splitter" / "contract.json";
#ifdef PIPER_PLUS_SOURCE_DIR
    {
        const fs::path fromSource = fs::path(PIPER_PLUS_SOURCE_DIR) / needle;
        if (fs::exists(fromSource)) {
            return fromSource;
        }
    }
#endif
    fs::path cwd = fs::current_path();
    for (int depth = 0; depth < 8; ++depth) {
        if (fs::exists(cwd / needle)) {
            return cwd / needle;
        }
        if (!cwd.has_parent_path() || cwd == cwd.parent_path()) {
            break;
        }
        cwd = cwd.parent_path();
    }
    return needle;
}

std::vector<SplitCase> loadSplitCases() {
    const fs::path path = findFixturePath();
    std::ifstream stream(path, std::ios::binary);
    EXPECT_TRUE(stream.is_open()) << "cannot open " << path;
    std::stringstream buffer;
    buffer << stream.rdbuf();
    const auto fixture = nlohmann::json::parse(buffer.str());
    std::vector<SplitCase> cases;
    for (const auto &tc : fixture.at("split_cases")) {
        cases.push_back({tc.at("input").get<std::string>(),
                         tc.at("expected").get<std::vector<std::string>>()});
    }
    return cases;
}

std::uint64_t runsSince(std::uint64_t base) { return piper::synthesisRunCount() - base; }

const char *g_model_path = nullptr;
const char *g_config_path = nullptr;
PiperPlusEngine *g_engine = nullptr;

}  // namespace

class CApiStreamingInferenceCountTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        for (const auto &path : {"test/models/multilingual-test-medium.onnx",
                                 "../test/models/multilingual-test-medium.onnx",
                                 "../../test/models/multilingual-test-medium.onnx"}) {
            if (fs::exists(path)) {
                static std::string modelPath = path;
                static std::string configPath = modelPath + ".json";
                if (fs::exists(configPath)) {
                    g_model_path = modelPath.c_str();
                    g_config_path = configPath.c_str();
                }
                break;
            }
        }
        if (!g_model_path) {
            return;
        }
        PiperPlusConfig config = {};
        config.model_path = g_model_path;
        config.config_path = g_config_path;
        config.provider = "cpu";
        config.num_threads = 0;
        if (piper_plus_create(&config, &g_engine) != PIPER_PLUS_OK) {
            g_engine = nullptr;
        }
    }

    static void TearDownTestSuite() {
        if (g_engine) {
            piper_plus_free(g_engine);
            g_engine = nullptr;
        }
    }

    void SetUp() override {
        if (!g_model_path) {
            GTEST_SKIP() << "Test model not found; skipping streaming inference count test";
        }
        ASSERT_NE(g_engine, nullptr) << piper_plus_get_last_error();
        cases_ = loadSplitCases();
        ASSERT_FALSE(cases_.empty());
    }

    std::vector<SplitCase> cases_;
};

// piper_plus_synth_start / piper_plus_synth_next: one Run() per chunk, made
// by the synth_next that returns it, and is_last on the last chunk only.
TEST_F(CApiStreamingInferenceCountTest, IteratorInfersOneSentencePerChunk) {
    auto opts = piper_plus_default_options();
    size_t checked = 0;
    for (const auto &tc : cases_) {
        SCOPED_TRACE("split_cases input: " + tc.input);
        const size_t n = tc.expected.size();
        const auto base = piper::synthesisRunCount();

        ASSERT_EQ(piper_plus_synth_start(g_engine, tc.input.c_str(), &opts), PIPER_PLUS_OK)
            << piper_plus_get_last_error();
        EXPECT_EQ(runsSince(base), 0u) << "synth_start must not run inference";

        if (n == 0) {
            PiperPlusAudioChunk chunk = {};
            EXPECT_EQ(piper_plus_synth_next(g_engine, &chunk), PIPER_PLUS_DONE);
            EXPECT_EQ(chunk.num_samples, 0);
            EXPECT_EQ(chunk.is_last, 1);
            EXPECT_EQ(runsSince(base), 0u);
            ++checked;
            continue;
        }

        size_t chunks = 0;
        for (;;) {
            PiperPlusAudioChunk chunk = {};
            const PiperPlusStatus rc = piper_plus_synth_next(g_engine, &chunk);
            ASSERT_NE(rc, PIPER_PLUS_ERR) << piper_plus_get_last_error();
            ++chunks;
            EXPECT_EQ(runsSince(base), chunks)
                << "chunk " << chunks << " of " << n
                << " must have seen exactly " << chunks << " inference(s)";
            EXPECT_GT(chunk.num_samples, 0) << "chunk " << chunks;
            const bool last = chunks == n;
            EXPECT_EQ(chunk.is_last, last ? 1 : 0) << "chunk " << chunks << " of " << n;
            EXPECT_EQ(rc, last ? PIPER_PLUS_DONE : PIPER_PLUS_OK) << "chunk " << chunks;
            if (rc == PIPER_PLUS_DONE || chunks > n + 1) {
                break;
            }
        }
        EXPECT_EQ(chunks, n);
        EXPECT_EQ(runsSince(base), n);
        ++checked;
    }
    EXPECT_GT(checked, 0u);
}

namespace {

struct CallbackCount {
    std::uint64_t base = 0;
    size_t calls = 0;
    std::vector<std::uint64_t> runsAtCall;  // inferences seen by each call
};

void countingCallback(const float * /*samples*/, int32_t num_samples, int32_t /*rate*/,
                      void *user_data) {
    auto *data = static_cast<CallbackCount *>(user_data);
    ++data->calls;
    data->runsAtCall.push_back(runsSince(data->base));
    EXPECT_GT(num_samples, 0);
}

int countingCallbackEx(const float *samples, int32_t num_samples, int32_t rate,
                       void *user_data) {
    countingCallback(samples, num_samples, rate, user_data);
    return 0;  // continue
}

void expectOneInferencePerCallback(const CallbackCount &data, size_t n) {
    EXPECT_EQ(data.calls, n);
    EXPECT_EQ(runsSince(data.base), n);
    for (size_t k = 0; k < data.runsAtCall.size(); ++k) {
        EXPECT_EQ(data.runsAtCall[k], k + 1)
            << "callback " << (k + 1) << " of " << n << " must have seen exactly " << (k + 1)
            << " inference(s)";
    }
}

}  // namespace

// piper_plus_synthesize_streaming: N callbacks, the k-th after k inferences.
TEST_F(CApiStreamingInferenceCountTest, CallbackInfersOneSentencePerCall) {
    auto opts = piper_plus_default_options();
    size_t checked = 0;
    for (const auto &tc : cases_) {
        SCOPED_TRACE("split_cases input: " + tc.input);
        CallbackCount data;
        data.base = piper::synthesisRunCount();
        ASSERT_EQ(piper_plus_synthesize_streaming(g_engine, tc.input.c_str(), &opts,
                                                  countingCallback, &data),
                  PIPER_PLUS_OK)
            << piper_plus_get_last_error();
        expectOneInferencePerCallback(data, tc.expected.size());
        ++checked;
    }
    EXPECT_GT(checked, 0u);
}

// piper_plus_synthesize_streaming_ex (callback returns 0 = continue): same.
TEST_F(CApiStreamingInferenceCountTest, CallbackExInfersOneSentencePerCall) {
    auto opts = piper_plus_default_options();
    size_t checked = 0;
    for (const auto &tc : cases_) {
        SCOPED_TRACE("split_cases input: " + tc.input);
        CallbackCount data;
        data.base = piper::synthesisRunCount();
        ASSERT_EQ(piper_plus_synthesize_streaming_ex(g_engine, tc.input.c_str(), &opts,
                                                     countingCallbackEx, &data),
                  PIPER_PLUS_OK)
            << piper_plus_get_last_error();
        expectOneInferencePerCallback(data, tc.expected.size());
        ++checked;
    }
    EXPECT_GT(checked, 0u);
}

// Aborting from the first callback stops after one inference: the rest of
// the text is never synthesized.
TEST_F(CApiStreamingInferenceCountTest, CallbackExAbortAfterFirstChunkInfersOnce) {
    auto opts = piper_plus_default_options();
    const auto base = piper::synthesisRunCount();
    size_t calls = 0;
    auto abortCb = [](const float *, int32_t, int32_t, void *ud) -> int {
        ++*static_cast<size_t *>(ud);
        return 1;  // abort
    };
    ASSERT_EQ(piper_plus_synthesize_streaming_ex(g_engine, "Hello. World! Again.", &opts,
                                                 +abortCb, &calls),
              PIPER_PLUS_OK)
        << piper_plus_get_last_error();
    EXPECT_EQ(calls, 1u);
    EXPECT_EQ(runsSince(base), 1u);
}


// A sentence that phonemizes to nothing ("・。" here) is still a sentence of
// the iterator: synth_next returns it as a chunk with 0 samples and
// is_last = 0 (phonemesToAudioFloat returns before the sentence silence),
// then goes on to the next sentence. A caller must therefore end on is_last /
// PIPER_PLUS_DONE, not on an empty chunk: the Android JNI bridge used to
// return null for any empty chunk, which PiperPlus.synthesizeStream read as
// the end, so the rest of the text was never synthesized and the engine was
// left busy (inProgress) for every later call.
TEST_F(CApiStreamingInferenceCountTest, IteratorGoesOnPastAnEmptyMidSentence) {
    const char *input = "Hello. \xE3\x83\xBB\xE3\x80\x82 World.";
    auto opts = piper_plus_default_options();
    ASSERT_EQ(piper_plus_synth_start(g_engine, input, &opts), PIPER_PLUS_OK)
        << piper_plus_get_last_error();

    std::vector<int32_t> samples;
    std::vector<int32_t> lastFlags;
    PiperPlusStatus rc = PIPER_PLUS_OK;
    while (rc == PIPER_PLUS_OK && samples.size() < 10) {
        PiperPlusAudioChunk chunk = {};
        rc = piper_plus_synth_next(g_engine, &chunk);
        ASSERT_GE(rc, 0) << piper_plus_get_last_error();
        samples.push_back(chunk.num_samples);
        lastFlags.push_back(chunk.is_last);
    }

    ASSERT_EQ(samples.size(), 3u) << "three sentences: Hello. / \u30FB\u3002 / World.";
    EXPECT_GT(samples[0], 0);
    // The anchor of this test: if the phonemizer ever reads "・。", pick
    // another sentence that phonemizes to nothing.
    EXPECT_EQ(samples[1], 0) << "the middle sentence was expected to phonemize to nothing";
    EXPECT_EQ(lastFlags[1], 0) << "the empty chunk is not the last one";
    EXPECT_GT(samples[2], 0) << "the sentence after the empty one was not synthesized";
    EXPECT_EQ(lastFlags[2], 1);
    EXPECT_EQ(rc, PIPER_PLUS_DONE);

    // After PIPER_PLUS_DONE the iterator is finished: one more synth_next is
    // an error, so a caller must not ask for a chunk after is_last = 1.
    PiperPlusAudioChunk after = {};
    EXPECT_EQ(piper_plus_synth_next(g_engine, &after), PIPER_PLUS_ERR);

    // The engine is free again: a new stream starts and runs to its end.
    ASSERT_EQ(piper_plus_synth_start(g_engine, "Hello.", &opts), PIPER_PLUS_OK)
        << piper_plus_get_last_error();
    PiperPlusAudioChunk chunk = {};
    EXPECT_EQ(piper_plus_synth_next(g_engine, &chunk), PIPER_PLUS_DONE);
    EXPECT_EQ(chunk.is_last, 1);
    EXPECT_GT(chunk.num_samples, 0);
}

// The callback entry point skips the empty chunk and still reaches the end.
TEST_F(CApiStreamingInferenceCountTest, CallbackSkipsAnEmptyMidSentence) {
    auto opts = piper_plus_default_options();
    std::vector<int32_t> calls;
    auto cb = [](const float *, int32_t num_samples, int32_t, void *ud) {
        static_cast<std::vector<int32_t> *>(ud)->push_back(num_samples);
    };
    ASSERT_EQ(piper_plus_synthesize_streaming(g_engine, "Hello. \xE3\x83\xBB\xE3\x80\x82 World.", &opts,
                                              +cb, &calls),
              PIPER_PLUS_OK)
        << piper_plus_get_last_error();
    ASSERT_EQ(calls.size(), 2u);
    EXPECT_GT(calls[0], 0);
    EXPECT_GT(calls[1], 0);
}

// An empty text: one empty chunk with is_last = 1, and the engine is free
// afterwards (the JNI bridge ends the Kotlin flow on it).
TEST_F(CApiStreamingInferenceCountTest, IteratorEmptyTextEndsAndFreesTheEngine) {
    auto opts = piper_plus_default_options();
    ASSERT_EQ(piper_plus_synth_start(g_engine, "", &opts), PIPER_PLUS_OK);
    PiperPlusAudioChunk chunk = {};
    EXPECT_EQ(piper_plus_synth_next(g_engine, &chunk), PIPER_PLUS_DONE);
    EXPECT_EQ(chunk.num_samples, 0);
    EXPECT_EQ(chunk.is_last, 1);
    ASSERT_EQ(piper_plus_synth_start(g_engine, "Hello.", &opts), PIPER_PLUS_OK)
        << "the engine stayed busy after an empty text: " << piper_plus_get_last_error();
    PiperPlusAudioChunk next = {};
    EXPECT_EQ(piper_plus_synth_next(g_engine, &next), PIPER_PLUS_DONE);
}
