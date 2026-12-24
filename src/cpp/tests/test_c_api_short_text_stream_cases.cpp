/**
 * test_c_api_short_text_stream_cases.cpp — a sentence's audio does not depend
 * on where it sits in the input (issue #1421, model required).
 *
 * Inputs come from the stream_cases of the shared fixture
 * tests/fixtures/short_text/contract.json (scripts/regenerate_short_text_fixture.py).
 * Each case has `text`, `sentences` (Python's split_sentences),
 * `sentence_is_short` and `strategy_c`.
 *
 * Strategy A (padding + post-trim) and Strategy B (dynamic noise scales) are
 * decided per sentence from that sentence's phoneme IDs, so sentence i of a
 * case must come out exactly as long as the same sentence streamed on its own.
 *
 * Strategy C (300 ms of silence around short plain text) is NOT implemented
 * in C++ (docs/spec/short-text-contract.toml: N/A for C++; recorded as a known
 * gap in docs/spec/feature-matrix.toml). So even for cases with
 * strategy_c == true no silence is added here, and the per-sentence lengths
 * must be equal whatever strategy_c says. When C++ gains Strategy C, it must
 * be decided once for the whole input (as Python does) and these tests must
 * then add its padding to every chunk of the strategy_c == true cases.
 *
 * Synthesis is deterministic: noise_scale = 0, noise_w = 0 and no sentence
 * silence. With noise 0, Strategy B (which scales the two noise values) has
 * no audible effect, so these tests pin Strategy A and anything else that
 * would make a sentence's length depend on its position. The language is
 * set explicitly per case (every case is a single language), so the
 * per-text language detection of the streaming path (issue #1422) does not
 * enter these tests.
 *
 * Uses the in-tree model test/models/multilingual-test-medium.onnx. Skips if
 * the model is missing; the gate in test_c_api_integration.cpp
 * (CApiIntegrationGate) fails in that case.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "json.hpp"
#include "piper.hpp"
#include "piper_plus.h"

namespace fs = std::filesystem;

namespace {

// IteratorState::CROSSFADE_SAMPLES in ../piper_plus_c_api.cpp: synth_next
// holds back the last 220 samples of every chunk but the last and blends them
// into the start of the next chunk. A non-final chunk is therefore 220
// samples shorter than the sentence's audio; the last chunk is not.
constexpr int32_t kCrossfadeSamples = 220;

struct StreamCase {
    std::string name;
    std::string text;
    std::vector<std::string> sentences;
    std::vector<bool> sentenceIsShort;
    bool strategyC = false;
};

fs::path findFixturePath() {
    const fs::path needle = fs::path("tests") / "fixtures" / "short_text" / "contract.json";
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

std::vector<StreamCase> loadStreamCases() {
    const fs::path path = findFixturePath();
    std::ifstream stream(path, std::ios::binary);
    EXPECT_TRUE(stream.is_open()) << "cannot open " << path;
    std::stringstream buffer;
    buffer << stream.rdbuf();
    const auto fixture = nlohmann::json::parse(buffer.str());
    std::vector<StreamCase> cases;
    for (const auto& tc : fixture.at("stream_cases")) {
        StreamCase c;
        c.name = tc.at("name").get<std::string>();
        c.text = tc.at("text").get<std::string>();
        c.sentences = tc.at("sentences").get<std::vector<std::string>>();
        c.sentenceIsShort = tc.at("sentence_is_short").get<std::vector<bool>>();
        c.strategyC = tc.at("strategy_c").get<bool>();
        cases.push_back(std::move(c));
    }
    return cases;
}

bool isAscii(const std::string& text) {
    for (unsigned char ch : text) {
        if (ch >= 0x80) {
            return false;
        }
    }
    return true;
}

const char* g_model_path = nullptr;
const char* g_config_path = nullptr;
PiperPlusEngine* g_engine = nullptr;

}  // namespace

class CApiShortTextStreamCasesTest : public ::testing::Test {
   protected:
    static void SetUpTestSuite() {
        for (const auto& path : {"test/models/multilingual-test-medium.onnx",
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
            GTEST_SKIP() << "Test model not found; skipping short-text stream_cases test";
        }
        ASSERT_NE(g_engine, nullptr) << piper_plus_get_last_error();
        cases_ = loadStreamCases();
        ASSERT_FALSE(cases_.empty()) << "contract.json must carry stream_cases";
    }

    // Deterministic options in the language of the case (en or ja: every
    // stream case is a single language).
    PiperPlusSynthOptions optionsFor(const StreamCase& tc) const {
        auto opts = piper_plus_default_options();
        opts.noise_scale = 0.0f;
        opts.noise_w = 0.0f;
        opts.sentence_silence_sec = 0.0f;
        opts.language_id = piper_plus_language_id(g_engine, isAscii(tc.text) ? "en" : "ja");
        EXPECT_GE(opts.language_id, 0) << tc.name;
        return opts;
    }

    // Chunk lengths of piper_plus_synth_start / piper_plus_synth_next.
    static std::vector<int32_t> iteratorChunks(const std::string& text,
                                               const PiperPlusSynthOptions& opts) {
        std::vector<int32_t> lengths;
        EXPECT_EQ(piper_plus_synth_start(g_engine, text.c_str(), &opts), PIPER_PLUS_OK)
            << piper_plus_get_last_error();
        for (int guard = 0; guard < 64; ++guard) {
            PiperPlusAudioChunk chunk = {};
            const PiperPlusStatus rc = piper_plus_synth_next(g_engine, &chunk);
            EXPECT_GE(rc, 0) << piper_plus_get_last_error();
            if (rc < 0) {
                break;
            }
            lengths.push_back(chunk.num_samples);
            if (rc == PIPER_PLUS_DONE) {
                break;
            }
        }
        return lengths;
    }

    // Length of the sentence synthesized on its own (a one-chunk stream, so
    // no crossfade is held back). Cached per (language, sentence): the
    // iterator and callback tests ask for the same sentences, and each
    // synthesis takes a while in a Debug build.
    static int32_t soloLength(const std::string& sentence, const PiperPlusSynthOptions& opts) {
        static std::map<std::pair<int32_t, std::string>, int32_t> cache;
        const auto key = std::make_pair(opts.language_id, sentence);
        if (const auto it = cache.find(key); it != cache.end()) {
            return it->second;
        }
        const auto chunks = iteratorChunks(sentence, opts);
        EXPECT_EQ(chunks.size(), 1u) << "sentence on its own: " << sentence;
        const int32_t solo = chunks.empty() ? -1 : chunks.front();
        if (solo > 0) {
            cache.emplace(key, solo);
        }
        return solo;
    }

    // What sentence i's chunk must be in a stream of n sentences.
    static int32_t expectedChunk(int32_t solo, size_t i, size_t n) {
        return i + 1 < n ? solo - kCrossfadeSamples : solo;
    }

    std::vector<StreamCase> cases_;
};

// The C++ sentence splitter (the one synth_start uses) agrees with Python's
// split_sentences on every stream case.
TEST_F(CApiShortTextStreamCasesTest, SplitterMatchesFixtureSentences) {
    for (const auto& tc : cases_) {
        SCOPED_TRACE("stream_cases: " + tc.name);
        ASSERT_EQ(tc.sentenceIsShort.size(), tc.sentences.size());
        EXPECT_EQ(piper::splitTextToSentences(tc.text, piper::MultilingualPhonemes, 0),
                  tc.sentences);
    }
}

// piper_plus_synth_start / piper_plus_synth_next: one chunk per fixture
// sentence, and sentence i's chunk is as long as the sentence streamed alone,
// whether it comes first or later and whether its neighbours are short or
// long. No Strategy C in C++ (contract N/A), so strategy_c == true changes
// nothing here.
TEST_F(CApiShortTextStreamCasesTest, IteratorChunkLengthDoesNotDependOnPosition_NoStrategyC) {
    for (const auto& tc : cases_) {
        SCOPED_TRACE("stream_cases: " + tc.name +
                     (tc.strategyC ? " (strategy_c: N/A in C++)" : ""));
        const auto opts = optionsFor(tc);
        const size_t n = tc.sentences.size();
        const auto chunks = iteratorChunks(tc.text, opts);
        ASSERT_EQ(chunks.size(), n) << "one chunk per fixture sentence";
        for (size_t i = 0; i < n; ++i) {
            const int32_t solo = soloLength(tc.sentences[i], opts);
            ASSERT_GT(solo, 0) << tc.sentences[i];
            EXPECT_EQ(chunks[i], expectedChunk(solo, i, n))
                << "sentence " << i << " \"" << tc.sentences[i]
                << "\" (short=" << tc.sentenceIsShort[i] << "): chunk " << chunks[i] << " vs alone "
                << solo;
        }
    }
}

// piper_plus_synthesize_streaming (callback): the same chunks.
TEST_F(CApiShortTextStreamCasesTest, CallbackChunkLengthDoesNotDependOnPosition_NoStrategyC) {
    auto collect = [](const float*, int32_t num_samples, int32_t, void* ud) {
        static_cast<std::vector<int32_t>*>(ud)->push_back(num_samples);
    };
    for (const auto& tc : cases_) {
        SCOPED_TRACE("stream_cases: " + tc.name +
                     (tc.strategyC ? " (strategy_c: N/A in C++)" : ""));
        const auto opts = optionsFor(tc);
        const size_t n = tc.sentences.size();
        std::vector<int32_t> chunks;
        ASSERT_EQ(
            piper_plus_synthesize_streaming(g_engine, tc.text.c_str(), &opts, +collect, &chunks),
            PIPER_PLUS_OK)
            << piper_plus_get_last_error();
        ASSERT_EQ(chunks.size(), n) << "one callback per fixture sentence";
        for (size_t i = 0; i < n; ++i) {
            const int32_t solo = soloLength(tc.sentences[i], opts);
            EXPECT_EQ(chunks[i], expectedChunk(solo, i, n))
                << "sentence " << i << " \"" << tc.sentences[i] << "\"";
        }
    }
}

// piper_plus_synthesize (non-streaming): the whole text is as long as its
// sentences synthesized one by one (no crossfade on this path, and no
// sentence silence with sentence_silence_sec = 0).
TEST_F(CApiShortTextStreamCasesTest, OneShotLengthIsSumOfSentences_NoStrategyC) {
    auto synthLength = [](const std::string& text, const PiperPlusSynthOptions& opts) {
        float* samples = nullptr;
        int32_t numSamples = 0;
        int32_t rate = 0;
        EXPECT_EQ(
            piper_plus_synthesize(g_engine, text.c_str(), &opts, &samples, &numSamples, &rate),
            PIPER_PLUS_OK)
            << piper_plus_get_last_error();
        piper_plus_free_audio(samples);
        return numSamples;
    };
    for (const auto& tc : cases_) {
        SCOPED_TRACE("stream_cases: " + tc.name +
                     (tc.strategyC ? " (strategy_c: N/A in C++)" : ""));
        const auto opts = optionsFor(tc);
        int64_t sum = 0;
        for (const auto& sentence : tc.sentences) {
            const int32_t one = synthLength(sentence, opts);
            ASSERT_GT(one, 0) << sentence;
            sum += one;
        }
        EXPECT_EQ(synthLength(tc.text, opts), sum);
    }
}
