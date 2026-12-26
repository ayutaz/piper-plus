/**
 * test_streaming_sentence_language.cpp — the C++ streaming entry points pick
 * each sentence's language from that sentence alone (issue #1422, model
 * required).
 *
 * textToAudioStreaming (the CLI's --streaming) and the C API iterator
 * (piper_plus_synth_start / piper_plus_synth_next, and
 * piper_plus_synthesize_streaming on top of it) synthesize one sentence per
 * chunk. Which phoneme ids and which language id a sentence is inferred with
 * must not depend on the sentences before it, as in the other runtimes: a
 * language the first sentence was detected as must not carry over to the
 * rest of the input.
 *
 * Each input is made of sentences of tests/fixtures/g2p/text_prosody_cases.json
 * (config multilingual6, the layout of the test model), in an order where the
 * first sentence's language differs from the next ones. For every sentence
 * the ids the model gets are the fixture's phoneme_ids, which the Python, Rust
 * and Go runtimes check against the same file. The ids and the language id of
 * each ORT Run() are read through piper::setSynthesisRunObserver.
 *
 * Language id of a sentence:
 *   - a language the caller gave (--language, the C API language_id >= 0) is
 *     used for every sentence;
 *   - with none, a voice that has no language id set (Voice::synthesisConfig
 *     languageId empty) takes each sentence's own detected language. A voice
 *     loaded by loadVoice / piper_plus_create starts at language id 0, as the
 *     Python runtime's default, so every sentence gets 0.
 *
 * Only the ja / en / zh cases are used: with no language given, Latin-script
 * text is read as English, so the es / fr / pt cases need their language.
 *
 * The fixture's Japanese ids were made with the pyopenjtalk-plus post9
 * dictionary, so the test loads the post9 dictionary the build extracts (as
 * test_text_prosody_parity.cpp does).
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "json.hpp"
#include "piper.hpp"
#include "piper_plus.h"

#ifndef PIPER_PLUS_SOURCE_DIR
#error "PIPER_PLUS_SOURCE_DIR must point at the repository root"
#endif
#ifndef PIPER_PLUS_OPENJTALK_POST9_DIC_DIR
#error "PIPER_PLUS_OPENJTALK_POST9_DIC_DIR must point at the post9 dictionary"
#endif

namespace fs = std::filesystem;

namespace {

using nlohmann::json;

const std::string kRoot = PIPER_PLUS_SOURCE_DIR;
const std::string kModel = kRoot + "/test/models/multilingual-test-medium.onnx";
const std::string kConfig = kModel + ".json";

json loadJson(const std::string& relative) {
    std::ifstream in(kRoot + "/" + relative, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open " + relative);
    }
    std::stringstream buf;
    buf << in.rdbuf();
    return json::parse(buf.str());
}

void usePost9Dictionary() {
    const char* dir = PIPER_PLUS_OPENJTALK_POST9_DIC_DIR;
#ifdef _WIN32
    _putenv_s("OPENJTALK_DICTIONARY_PATH", dir);
#else
    setenv("OPENJTALK_DICTIONARY_PATH", dir, 1);
#endif
}

struct Sentence {
    std::string language;
    std::string text;
    std::vector<int64_t> ids;  // the fixture's phoneme_ids
};

// The multilingual6 case of `language` whose text is `text`.
Sentence fixtureSentence(const json& fixture, const std::string& language,
                         const std::string& text) {
    for (const auto& c : fixture.at("cases")) {
        if (c.at("config") == "multilingual6" && c.at("language") == language &&
            c.at("text") == text) {
            return {language, text, c.at("phoneme_ids").get<std::vector<int64_t>>()};
        }
    }
    throw std::runtime_error("no multilingual6 " + language + " case: " + text);
}

// Inputs whose first sentence is in another language than the next ones.
std::vector<std::vector<Sentence>> mixedInputs() {
    const json fixture = loadJson("tests/fixtures/g2p/text_prosody_cases.json");
    return {
        {fixtureSentence(fixture, "ja", "こんにちは。"),
         fixtureSentence(fixture, "en", "This is a pen."),
         fixtureSentence(fixture, "zh", "你好，今天天气很好。")},
        {fixtureSentence(fixture, "zh", "你好，今天天气很好。"),
         fixtureSentence(fixture, "en", "Hello, how are you doing today."),
         fixtureSentence(fixture, "ja", "本当ですか？")},
        {fixtureSentence(fixture, "en", "This is a pen."),
         fixtureSentence(fixture, "ja", "今日はいい天気ですね、散歩に行きましょう。"),
         fixtureSentence(fixture, "zh", "你好，今天天气很好。")},
    };
}

std::string joinText(const std::vector<Sentence>& sentences) {
    std::string text;
    for (const auto& s : sentences) {
        text += (text.empty() ? "" : " ") + s.text;
    }
    return text;
}

int64_t languageIdOf(const std::string& language) {
    const json config = loadJson("test/models/multilingual-test-medium.onnx.json");
    return config.at("language_id_map").at(language).get<int64_t>();
}

std::string idsToString(const std::vector<int64_t>& ids) {
    std::ostringstream out;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        out << (i ? " " : "") << ids[i];
    }
    return out.str();
}

// Records every synthesis ORT Run() while alive.
class RunRecorder {
   public:
    RunRecorder() {
        piper::setSynthesisRunObserver(
            [this](const piper::SynthesisRunInputs& run) { runs.push_back(run); });
    }
    ~RunRecorder() { piper::setSynthesisRunObserver({}); }
    RunRecorder(const RunRecorder&) = delete;
    RunRecorder& operator=(const RunRecorder&) = delete;

    std::vector<piper::SynthesisRunInputs> runs;
};

// One Run() per sentence, each with the fixture's ids and the expected
// language id (`fixedLanguageId`, or the sentence's own language when empty).
void expectSentenceRuns(const std::vector<piper::SynthesisRunInputs>& runs,
                        const std::vector<Sentence>& sentences,
                        std::optional<int64_t> fixedLanguageId, bool checkIds = true) {
    ASSERT_EQ(runs.size(), sentences.size()) << "one inference per sentence";
    for (std::size_t i = 0; i < sentences.size(); ++i) {
        SCOPED_TRACE("sentence " + std::to_string(i + 1) + " (" + sentences[i].language +
                     "): " + sentences[i].text);
        const int64_t expectedLid =
            fixedLanguageId ? *fixedLanguageId : languageIdOf(sentences[i].language);
        EXPECT_EQ(runs[i].languageId, expectedLid);
        if (checkIds) {
            EXPECT_EQ(idsToString(runs[i].phonemeIds), idsToString(sentences[i].ids));
        }
    }
}

bool haveModel() { return fs::exists(kModel) && fs::exists(kConfig); }

}  // namespace

// ---------------------------------------------------------------------------
// textToAudioStreaming (the CLI's --streaming)
// ---------------------------------------------------------------------------

class StreamingSentenceLanguageTest : public ::testing::Test {
   protected:
    static void SetUpTestSuite() {
        usePost9Dictionary();
        if (!haveModel()) {
            return;
        }
        voice_ = new piper::Voice();
        std::optional<piper::SpeakerId> speakerId;
        piper::loadVoice(config_, kModel, kConfig, *voice_, speakerId);
        // Deterministic inference; the test reads the inputs, not the audio.
        voice_->synthesisConfig.noiseScale = 0.0f;
        voice_->synthesisConfig.noiseW = 0.0f;
    }

    static void TearDownTestSuite() {
        delete voice_;
        voice_ = nullptr;
    }

    void SetUp() override {
        std::ifstream sysDic(std::string(PIPER_PLUS_OPENJTALK_POST9_DIC_DIR) + "/sys.dic");
        ASSERT_TRUE(sysDic.good())
            << "post9 dictionary not built at " << PIPER_PLUS_OPENJTALK_POST9_DIC_DIR;
        if (!haveModel()) {
            GTEST_SKIP() << "test model not found: " << kModel;
        }
        ASSERT_NE(voice_, nullptr);
        savedLanguageId_ = voice_->synthesisConfig.languageId;
    }

    void TearDown() override {
        if (voice_) {
            voice_->synthesisConfig.languageId = savedLanguageId_;
        }
    }

    std::vector<piper::SynthesisRunInputs> stream(const std::string& text) {
        RunRecorder recorder;
        std::vector<int16_t> audio;
        piper::SynthesisResult result;
        std::size_t chunks = 0;
        piper::textToAudioStreaming(config_, *voice_, text, audio, result,
                                    [&chunks](const std::vector<int16_t>&) { ++chunks; });
        EXPECT_EQ(chunks, recorder.runs.size()) << "one chunk per inference";
        return recorder.runs;
    }

    static piper::PiperConfig config_;
    static piper::Voice* voice_;
    std::optional<piper::LanguageId> savedLanguageId_;
};

piper::PiperConfig StreamingSentenceLanguageTest::config_;
piper::Voice* StreamingSentenceLanguageTest::voice_ = nullptr;

// No language set on the voice: each sentence is inferred with its own
// language, not the first sentence's, and the voice is left as it was.
TEST_F(StreamingSentenceLanguageTest, UnsetLanguageIsDetectedPerSentence) {
    for (const auto& sentences : mixedInputs()) {
        SCOPED_TRACE(joinText(sentences));
        voice_->synthesisConfig.languageId.reset();
        const auto runs = stream(joinText(sentences));
        expectSentenceRuns(runs, sentences, std::nullopt);
        EXPECT_FALSE(voice_->synthesisConfig.languageId.has_value())
            << "the detected language must not stay on the voice";
    }
}

// loadVoice's default (language id 0, the Python runtime's default): every
// sentence gets 0 and is read as the fixture reads it.
TEST_F(StreamingSentenceLanguageTest, LoadedDefaultLanguageIsKeptForEverySentence) {
    ASSERT_EQ(savedLanguageId_, std::optional<piper::LanguageId>(0));
    for (const auto& sentences : mixedInputs()) {
        SCOPED_TRACE(joinText(sentences));
        const auto runs = stream(joinText(sentences));
        expectSentenceRuns(runs, sentences, 0);
    }
}

// A language the caller gave (--language) is used for every sentence. The
// ids are not compared: Latin-script text is then read with that language.
TEST_F(StreamingSentenceLanguageTest, GivenLanguageIsUsedForEverySentence) {
    const int64_t es = languageIdOf("es");
    for (const auto& sentences : mixedInputs()) {
        SCOPED_TRACE(joinText(sentences));
        voice_->synthesisConfig.languageId = es;
        const auto runs = stream(joinText(sentences));
        expectSentenceRuns(runs, sentences, es, /*checkIds=*/false);
        EXPECT_EQ(voice_->synthesisConfig.languageId, std::optional<piper::LanguageId>(es));
    }
}

// ---------------------------------------------------------------------------
// C API iterator and piper_plus_synthesize_streaming
// ---------------------------------------------------------------------------

namespace {
void countChunk(const float*, int32_t, int32_t, void* userData) {
    ++*static_cast<std::size_t*>(userData);
}
}  // namespace

class CApiStreamingSentenceLanguageTest : public ::testing::Test {
   protected:
    static void SetUpTestSuite() {
        usePost9Dictionary();
        if (!haveModel()) {
            return;
        }
        PiperPlusConfig config = {};
        config.model_path = kModel.c_str();
        config.config_path = kConfig.c_str();
        config.provider = "cpu";
        if (piper_plus_create(&config, &engine_) != PIPER_PLUS_OK) {
            engine_ = nullptr;
        }
    }

    static void TearDownTestSuite() {
        if (engine_) {
            piper_plus_free(engine_);
            engine_ = nullptr;
        }
    }

    void SetUp() override {
        if (!haveModel()) {
            GTEST_SKIP() << "test model not found: " << kModel;
        }
        ASSERT_NE(engine_, nullptr) << piper_plus_get_last_error();
        opts_ = piper_plus_default_options();
        opts_.noise_scale = 0.0f;
        opts_.noise_w = 0.0f;
    }

    std::vector<piper::SynthesisRunInputs> iterate(const std::string& text) {
        RunRecorder recorder;
        EXPECT_EQ(piper_plus_synth_start(engine_, text.c_str(), &opts_), PIPER_PLUS_OK)
            << piper_plus_get_last_error();
        for (int guard = 0; guard < 16; ++guard) {
            PiperPlusAudioChunk chunk = {};
            const PiperPlusStatus rc = piper_plus_synth_next(engine_, &chunk);
            EXPECT_NE(rc, PIPER_PLUS_ERR) << piper_plus_get_last_error();
            if (rc != PIPER_PLUS_OK) {
                break;
            }
        }
        return recorder.runs;
    }

    std::vector<piper::SynthesisRunInputs> streamWithCallback(const std::string& text) {
        RunRecorder recorder;
        std::size_t chunks = 0;
        EXPECT_EQ(
            piper_plus_synthesize_streaming(engine_, text.c_str(), &opts_, countChunk, &chunks),
            PIPER_PLUS_OK)
            << piper_plus_get_last_error();
        EXPECT_EQ(chunks, recorder.runs.size()) << "one chunk per inference";
        return recorder.runs;
    }

    static PiperPlusEngine* engine_;
    PiperPlusSynthOptions opts_{};
};

PiperPlusEngine* CApiStreamingSentenceLanguageTest::engine_ = nullptr;

// language_id = -1 (the default): every sentence gets the engine's language
// id 0, whatever language the first sentence is in.
TEST_F(CApiStreamingSentenceLanguageTest, DefaultLanguageIsTheSameForEverySentence) {
    ASSERT_EQ(opts_.language_id, -1);
    for (const auto& sentences : mixedInputs()) {
        SCOPED_TRACE(joinText(sentences));
        expectSentenceRuns(iterate(joinText(sentences)), sentences, 0);
        expectSentenceRuns(streamWithCallback(joinText(sentences)), sentences, 0);
    }
}

// language_id >= 0: used for every sentence.
TEST_F(CApiStreamingSentenceLanguageTest, GivenLanguageIsUsedForEverySentence) {
    const int64_t es = languageIdOf("es");
    opts_.language_id = static_cast<int32_t>(es);
    for (const auto& sentences : mixedInputs()) {
        SCOPED_TRACE(joinText(sentences));
        expectSentenceRuns(iterate(joinText(sentences)), sentences, es, /*checkIds=*/false);
        expectSentenceRuns(streamWithCallback(joinText(sentences)), sentences, es,
                           /*checkIds=*/false);
    }
}
