/**
 * test_c_api_nonstreaming_sentences.cpp — piper_plus_synthesize synthesizes
 * plain text one sentence at a time (issue #1503, model required).
 *
 * The non-streaming entry point returns the whole text's audio in one buffer,
 * but builds it as the Python runtime's PiperVoice.synthesize does
 * (docs/spec/streaming-api-contract.toml [non_streaming]): the text is split
 * by the text-splitter rules, each sentence is phonemized and inferred on its
 * own, and the output is, for each sentence in order,
 *
 *     [the sentence's audio] + trunc(sentence_silence * sample_rate) zeros
 *
 * the last sentence included. The timings follow
 * docs/spec/phoneme-timing-contract.toml [concatenation].
 *
 * Inputs and expected sentences come from the shared fixture
 * tests/fixtures/text_splitter/contract.json (split_cases). For each case
 * and each phoneme_type (multilingual, openjtalk):
 *   - inferences == len(expected) (piper::synthesisRunCount());
 *   - the samples equal the concatenation of each expected sentence
 *     synthesized alone with sentence_silence 0, each followed by the
 *     sentence silence (noise_scale and noise_w 0 make the audio
 *     deterministic, and the language is fixed so a sentence alone is read
 *     as it is inside the text);
 *   - the timings equal each sentence's own timings shifted by the samples
 *     before it.
 *
 * The openjtalk engine loads the in-tree multilingual model with a copy of
 * its config whose phoneme_type is "openjtalk": the model and its id map are
 * the same, only the phonemizer path changes.
 *
 * Uses test/models/multilingual-test-medium.onnx. Skips if the model is
 * missing; the gate in test_c_api_integration.cpp (CApiIntegrationGate)
 * fails in that case.
 */

#include <gtest/gtest.h>

#include <cmath>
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
    for (const auto& tc : fixture.at("split_cases")) {
        cases.push_back(
            {tc.at("input").get<std::string>(), tc.at("expected").get<std::vector<std::string>>()});
    }
    return cases;
}

std::string findModelPath() {
    for (const auto& path : {"test/models/multilingual-test-medium.onnx",
                             "../test/models/multilingual-test-medium.onnx",
                             "../../test/models/multilingual-test-medium.onnx"}) {
        if (fs::exists(path) && fs::exists(std::string(path) + ".json")) {
            return path;
        }
    }
    return {};
}

// A copy of the model's config with another phoneme_type, in a temp dir.
std::string writeConfigWithPhonemeType(const std::string& configPath,
                                       const std::string& phonemeType) {
    std::ifstream in(configPath, std::ios::binary);
    nlohmann::json config = nlohmann::json::parse(in);
    config["phoneme_type"] = phonemeType;
    const fs::path dir = fs::temp_directory_path() / "piper_plus_test_1503";
    fs::create_directories(dir);
    const fs::path out = dir / ("config-" + phonemeType + ".json");
    std::ofstream os(out, std::ios::binary);
    os << config.dump();
    return out.string();
}

struct Synthesized {
    std::vector<float> samples;
    std::vector<PiperPlusPhonemeInfo> timings;
    std::vector<std::string> timingPhonemes;
    bool hasTimings = false;
    std::uint64_t inferences = 0;
};

Synthesized synthesize(PiperPlusEngine* engine, const std::string& text,
                       const PiperPlusSynthOptions& opts) {
    Synthesized out;
    float* samples = nullptr;
    int32_t numSamples = 0;
    int32_t sampleRate = 0;
    const auto base = piper::synthesisRunCount();
    const PiperPlusStatus rc =
        piper_plus_synthesize(engine, text.c_str(), &opts, &samples, &numSamples, &sampleRate);
    out.inferences = piper::synthesisRunCount() - base;
    EXPECT_EQ(rc, PIPER_PLUS_OK) << piper_plus_get_last_error();
    if (samples) {
        out.samples.assign(samples, samples + numSamples);
        piper_plus_free_audio(samples);
    }
    PiperPlusTimingResult timing = {};
    if (piper_plus_get_phoneme_timing(engine, &timing) == PIPER_PLUS_OK) {
        out.hasTimings = true;
        for (int32_t i = 0; i < timing.count; ++i) {
            out.timingPhonemes.emplace_back(timing.entries[i].phoneme);
            out.timings.push_back(timing.entries[i]);
        }
    }
    return out;
}

}  // namespace

class CApiNonStreamingSentencesTest : public ::testing::TestWithParam<std::string> {
   protected:
    void SetUp() override {
        const std::string modelPath = findModelPath();
        if (modelPath.empty()) {
            GTEST_SKIP() << "Test model not found; skipping non-streaming sentence test";
        }
        const std::string configPath = writeConfigWithPhonemeType(modelPath + ".json", GetParam());
        PiperPlusConfig config = {};
        config.model_path = modelPath.c_str();
        config.config_path = configPath.c_str();
        config.provider = "cpu";
        config.num_threads = 0;
        ASSERT_EQ(piper_plus_create(&config, &engine_), PIPER_PLUS_OK)
            << piper_plus_get_last_error();
        sampleRate_ = piper_plus_sample_rate(engine_);
        cases_ = loadSplitCases();
        ASSERT_FALSE(cases_.empty());
    }

    void TearDown() override {
        if (engine_) {
            piper_plus_free(engine_);
            engine_ = nullptr;
        }
    }

    PiperPlusEngine* engine_ = nullptr;
    int32_t sampleRate_ = 0;
    std::vector<SplitCase> cases_;
};

// With the default options (language auto-detected, sentence_silence 0.2):
// one inference per sentence of the split_cases.
TEST_P(CApiNonStreamingSentencesTest, InfersOncePerSentence) {
    const auto opts = piper_plus_default_options();
    ASSERT_FLOAT_EQ(opts.sentence_silence_sec, 0.2f);  // [non_streaming] default_sentence_silence
    for (const auto& tc : cases_) {
        SCOPED_TRACE("split_cases input: " + tc.input);
        const Synthesized got = synthesize(engine_, tc.input, opts);
        EXPECT_EQ(got.inferences, tc.expected.size());
        if (tc.expected.empty()) {
            EXPECT_TRUE(got.samples.empty());
        }
    }
}

// The samples are [sentence audio] + sentence silence for every sentence,
// the last included, and the timings are each sentence's own, shifted.
TEST_P(CApiNonStreamingSentencesTest, ConcatenatesSentencesWithSilenceAfterEach) {
    auto opts = piper_plus_default_options();
    opts.noise_scale = 0.0f;
    opts.noise_w = 0.0f;
    opts.language_id = 0;  // fixed: a sentence alone is read as inside the text
    opts.sentence_silence_sec = 0.2f;
    auto alone = opts;
    alone.sentence_silence_sec = 0.0f;

    const std::size_t silence =
        static_cast<std::size_t>(opts.sentence_silence_sec * static_cast<float>(sampleRate_));
    ASSERT_EQ(silence, static_cast<std::size_t>(0.2 * sampleRate_));

    std::size_t timingCases = 0;
    for (const auto& tc : cases_) {
        SCOPED_TRACE("split_cases input: " + tc.input);
        const Synthesized whole = synthesize(engine_, tc.input, opts);
        ASSERT_EQ(whole.inferences, tc.expected.size());

        std::vector<float> expected;
        std::vector<PiperPlusPhonemeInfo> expectedTimings;
        std::vector<std::string> expectedPhonemes;
        bool timingsComparable = whole.hasTimings;
        for (const auto& sentence : tc.expected) {
            const Synthesized one = synthesize(engine_, sentence, alone);
            ASSERT_EQ(one.inferences, 1u) << "sentence alone: " << sentence;
            const double offset =
                static_cast<double>(expected.size()) / static_cast<double>(sampleRate_);
            expected.insert(expected.end(), one.samples.begin(), one.samples.end());
            expected.insert(expected.end(), silence, 0.0f);
            timingsComparable = timingsComparable && one.hasTimings;
            for (std::size_t i = 0; i < one.timings.size(); ++i) {
                PiperPlusPhonemeInfo shifted = one.timings[i];
                shifted.start_time = static_cast<float>(shifted.start_time + offset);
                shifted.end_time = static_cast<float>(shifted.end_time + offset);
                expectedTimings.push_back(shifted);
                expectedPhonemes.push_back(one.timingPhonemes[i]);
            }
        }

        ASSERT_EQ(whole.samples.size(), expected.size());
        std::size_t firstDiff = expected.size();
        for (std::size_t i = 0; i < expected.size(); ++i) {
            if (std::fabs(whole.samples[i] - expected[i]) > 1e-6f) {
                firstDiff = i;
                break;
            }
        }
        EXPECT_EQ(firstDiff, expected.size()) << "first differing sample";

        if (timingsComparable) {
            ++timingCases;
            ASSERT_EQ(whole.timings.size(), expectedTimings.size());
            for (std::size_t i = 0; i < expectedTimings.size(); ++i) {
                EXPECT_EQ(whole.timingPhonemes[i], expectedPhonemes[i]) << "timing " << i;
                EXPECT_NEAR(whole.timings[i].start_time, expectedTimings[i].start_time, 1e-4)
                    << "timing " << i;
                EXPECT_NEAR(whole.timings[i].end_time, expectedTimings[i].end_time, 1e-4)
                    << "timing " << i;
            }
        }
    }
    // The model has a `durations` output: the timings must have been compared.
    EXPECT_GT(timingCases, 0u);
}

INSTANTIATE_TEST_SUITE_P(PhonemeTypes, CApiNonStreamingSentencesTest,
                         ::testing::Values("multilingual", "openjtalk"),
                         [](const ::testing::TestParamInfo<std::string>& info) {
                             return info.param;
                         });
