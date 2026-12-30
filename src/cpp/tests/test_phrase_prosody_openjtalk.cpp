/**
 * test_phrase_prosody_openjtalk.cpp — with phoneme silence (--phoneme-silence,
 * or the config's inference.phoneme_silence for the C API) an openjtalk
 * sentence is synthesized one phrase at a time, and every phrase hands the
 * model the prosody (A1/A2/A3) of its own phonemes (model required).
 *
 * The openjtalk phonemizer writes one prosody row per phoneme of the sentence,
 * BOS, EOS and the marks included (zeros for them), and the training side
 * (piper_train.preprocess, openjtalk) pairs the IDs and the rows by position.
 * A phrase is a run of the sentence's phonemes, so the rows of its IDs are the
 * rows of those phonemes: the second phrase must not get the rows of the
 * sentence's first phonemes.
 *
 * The voice is the test model with an openjtalk config (phoneme_type
 * "openjtalk", so no BOS / EOS / PAD is added to the IDs; the model's
 * phoneme_id_map has the openjtalk symbols). The expected IDs and rows are
 * made from phonemizeText's sentences laid out as the training side does,
 * cut after each `_` (the pause the silence is set on). The IDs and rows of
 * each ORT Run() are read through piper::setSynthesisRunObserver, through the
 * production entry points: textToAudio (the CLI), textToAudioStreaming (the
 * CLI's --streaming), piper_plus_synthesize (textToAudioFloat) and the C API
 * iterator piper_plus_synth_start / piper_plus_synth_next
 * (phonemesToAudioFloat).
 *
 * The test loads the post9 dictionary the build extracts (as
 * test_streaming_sentence_language.cpp does).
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
const std::string kModelConfig = kModel + ".json";

// One sentence each, with pauses (、) that split it into phrases, and a
// question (its EOS is a question marker).
const std::vector<std::string> kTexts = {
    "今日はいい天気ですね、散歩に行きましょう。",
    "こんにちは、お元気ですか、明日は、雨が降りますか？",
};

void usePost9Dictionary() {
    const char* dir = PIPER_PLUS_OPENJTALK_POST9_DIC_DIR;
#ifdef _WIN32
    _putenv_s("OPENJTALK_DICTIONARY_PATH", dir);
#else
    setenv("OPENJTALK_DICTIONARY_PATH", dir, 1);
#endif
}

bool haveModel() { return fs::exists(kModel) && fs::exists(kModelConfig); }

// The test model's config as an openjtalk config, with silence after `_`
// when `split`. Written to the temp directory; returns its path.
std::string writeOpenJTalkConfig(bool split) {
    std::ifstream in(kModelConfig, std::ios::binary);
    json config = json::parse(in);
    config["phoneme_type"] = "openjtalk";
    if (split) {
        config["inference"]["phoneme_silence"] = {{"_", 0.05}};
    } else if (config.contains("inference")) {
        config["inference"].erase("phoneme_silence");
    }
    const fs::path path =
        fs::temp_directory_path() /
        (std::string("piper_phrase_prosody_openjtalk_") + (split ? "split" : "plain") + ".json");
    std::ofstream out(path, std::ios::binary);
    out << config.dump(2);
    return path.string();
}

struct PhraseRun {
    std::vector<int64_t> ids;
    std::vector<int64_t> prosody;  // flat [a1, a2, a3] per id
};

std::string runToString(const PhraseRun& run) {
    std::ostringstream out;
    for (std::size_t i = 0; i < run.ids.size(); ++i) {
        out << (i ? " " : "") << run.ids[i];
        if (i * 3 + 2 < run.prosody.size()) {
            out << "[" << run.prosody[i * 3] << "," << run.prosody[i * 3 + 1] << ","
                << run.prosody[i * 3 + 2] << "]";
        }
    }
    return out.str();
}

// The runs the training layout gives for `text`: each sentence of
// phonemizeText, cut after every `_` when `split`; every ID of a phoneme
// gets that phoneme's row.
std::vector<PhraseRun> expectedRuns(const piper::Voice& voice, const std::string& text,
                                    bool split) {
    piper::PhonemizeResult result;
    piper::phonemizeText(voice, text, result);
    EXPECT_EQ(result.phonemes.size(), result.prosody.size());
    std::vector<PhraseRun> runs;
    for (std::size_t s = 0; s < result.phonemes.size() && s < result.prosody.size(); ++s) {
        const auto& phonemes = result.phonemes[s];
        const auto& rows = result.prosody[s];
        EXPECT_EQ(phonemes.size(), rows.size()) << "one prosody row per phoneme";
        PhraseRun current;
        for (std::size_t i = 0; i < phonemes.size() && i < rows.size(); ++i) {
            const auto it = voice.phonemizeConfig.phonemeIdMap.find(phonemes[i]);
            EXPECT_NE(it, voice.phonemizeConfig.phonemeIdMap.end())
                << "phoneme U+" << std::hex << static_cast<uint32_t>(phonemes[i])
                << " is not in the map";
            if (it == voice.phonemizeConfig.phonemeIdMap.end()) {
                continue;
            }
            for (const auto id : it->second) {
                current.ids.push_back(id);
                current.prosody.push_back(rows[i].a1);
                current.prosody.push_back(rows[i].a2);
                current.prosody.push_back(rows[i].a3);
            }
            if (split && phonemes[i] == U'_') {
                runs.push_back(std::move(current));
                current = PhraseRun{};
            }
        }
        if (!current.ids.empty()) {
            runs.push_back(std::move(current));
        }
    }
    return runs;
}

// Records every synthesis ORT Run() while alive.
class RunRecorder {
   public:
    RunRecorder() {
        piper::setSynthesisRunObserver([this](const piper::SynthesisRunInputs& run) {
            runs.push_back(PhraseRun{run.phonemeIds, run.prosodyFeatures});
        });
    }
    ~RunRecorder() { piper::setSynthesisRunObserver({}); }
    RunRecorder(const RunRecorder&) = delete;
    RunRecorder& operator=(const RunRecorder&) = delete;

    std::vector<PhraseRun> runs;
};

void expectRuns(const std::vector<PhraseRun>& actual, const std::vector<PhraseRun>& expected) {
    ASSERT_EQ(actual.size(), expected.size()) << "one inference per phrase";
    for (std::size_t i = 0; i < expected.size(); ++i) {
        SCOPED_TRACE("phrase " + std::to_string(i + 1));
        EXPECT_EQ(actual[i].ids, expected[i].ids);
        EXPECT_EQ(actual[i].prosody, expected[i].prosody)
            << "\n  actual:   " << runToString(actual[i])
            << "\n  expected: " << runToString(expected[i]);
    }
}

// The inputs are meant to split: more than one phrase, and a phrase after the
// first with a non-zero row (so a phrase read from the sentence's start would
// differ).
void expectSplitInput(const std::vector<PhraseRun>& expected) {
    ASSERT_GE(expected.size(), 2u) << "the input must split into phrases";
    bool nonZeroLater = false;
    for (std::size_t i = 1; i < expected.size(); ++i) {
        for (const auto v : expected[i].prosody) {
            nonZeroLater = nonZeroLater || v != 0;
        }
    }
    EXPECT_TRUE(nonZeroLater);
}

}  // namespace

// ---------------------------------------------------------------------------
// textToAudio / textToAudioStreaming (the CLI)
// ---------------------------------------------------------------------------

class PhraseProsodyOpenJTalkTest : public ::testing::Test {
   protected:
    static void SetUpTestSuite() {
        usePost9Dictionary();
        if (!haveModel()) {
            return;
        }
        for (const bool split : {false, true}) {
            auto* voice = new piper::Voice();
            std::optional<piper::SpeakerId> speakerId;
            piper::loadVoice(config_, kModel, writeOpenJTalkConfig(split), *voice, speakerId);
            // Deterministic inference; the test reads the inputs, not the audio.
            voice->synthesisConfig.noiseScale = 0.0f;
            voice->synthesisConfig.noiseW = 0.0f;
            (split ? split_ : plain_) = voice;
        }
    }

    static void TearDownTestSuite() {
        delete plain_;
        delete split_;
        plain_ = split_ = nullptr;
    }

    void SetUp() override {
        std::ifstream sysDic(std::string(PIPER_PLUS_OPENJTALK_POST9_DIC_DIR) + "/sys.dic");
        ASSERT_TRUE(sysDic.good())
            << "post9 dictionary not built at " << PIPER_PLUS_OPENJTALK_POST9_DIC_DIR;
        if (!haveModel()) {
            GTEST_SKIP() << "test model not found: " << kModel;
        }
        ASSERT_NE(plain_, nullptr);
        ASSERT_NE(split_, nullptr);
        ASSERT_EQ(split_->phonemizeConfig.phonemeType, piper::OpenJTalkPhonemes);
        ASSERT_FALSE(split_->phonemizeConfig.interspersePad);
        ASSERT_TRUE(split_->session.hasProsodyInput);
        ASSERT_TRUE(split_->synthesisConfig.phonemeSilenceSeconds.has_value());
    }

    static std::vector<PhraseRun> synthesize(piper::Voice& voice, const std::string& text) {
        RunRecorder recorder;
        std::vector<int16_t> audio;
        piper::SynthesisResult result;
        piper::textToAudio(config_, voice, text, audio, result, nullptr);
        return recorder.runs;
    }

    static std::vector<PhraseRun> stream(piper::Voice& voice, const std::string& text) {
        RunRecorder recorder;
        std::vector<int16_t> audio;
        piper::SynthesisResult result;
        piper::textToAudioStreaming(config_, voice, text, audio, result,
                                    [](const std::vector<int16_t>&) {});
        return recorder.runs;
    }

    static piper::PiperConfig config_;
    static piper::Voice* plain_;
    static piper::Voice* split_;
};

piper::PiperConfig PhraseProsodyOpenJTalkTest::config_;
piper::Voice* PhraseProsodyOpenJTalkTest::plain_ = nullptr;
piper::Voice* PhraseProsodyOpenJTalkTest::split_ = nullptr;

// Without phoneme silence: one inference per sentence, the rows by position.
TEST_F(PhraseProsodyOpenJTalkTest, WholeSentenceGetsItsRows) {
    for (const auto& text : kTexts) {
        SCOPED_TRACE(text);
        expectRuns(synthesize(*plain_, text), expectedRuns(*plain_, text, false));
    }
}

// With phoneme silence: each phrase gets the rows of its own phonemes, and the
// phrases together are the whole sentence's IDs and rows.
TEST_F(PhraseProsodyOpenJTalkTest, EachPhraseGetsTheRowsOfItsPhonemes) {
    for (const auto& text : kTexts) {
        SCOPED_TRACE(text);
        const auto expected = expectedRuns(*split_, text, true);
        expectSplitInput(expected);
        expectRuns(synthesize(*split_, text), expected);

        PhraseRun joined;
        for (const auto& run : expected) {
            joined.ids.insert(joined.ids.end(), run.ids.begin(), run.ids.end());
            joined.prosody.insert(joined.prosody.end(), run.prosody.begin(), run.prosody.end());
        }
        const auto whole = expectedRuns(*plain_, text, false);
        ASSERT_EQ(whole.size(), 1u);
        EXPECT_EQ(joined.ids, whole[0].ids);
        EXPECT_EQ(joined.prosody, whole[0].prosody);
    }
}

TEST_F(PhraseProsodyOpenJTalkTest, StreamingPhrasesGetTheRowsOfTheirPhonemes) {
    for (const auto& text : kTexts) {
        SCOPED_TRACE(text);
        expectRuns(stream(*split_, text), expectedRuns(*split_, text, true));
    }
}

// ---------------------------------------------------------------------------
// C API: piper_plus_synthesize and the iterator
// ---------------------------------------------------------------------------

class CApiPhraseProsodyOpenJTalkTest : public ::testing::Test {
   protected:
    static void SetUpTestSuite() {
        usePost9Dictionary();
        if (!haveModel()) {
            return;
        }
        configPath_ = new std::string(writeOpenJTalkConfig(true));
        PiperPlusConfig config = {};
        config.model_path = kModel.c_str();
        config.config_path = configPath_->c_str();
        config.provider = "cpu";
        if (piper_plus_create(&config, &engine_) != PIPER_PLUS_OK) {
            engine_ = nullptr;
        }
        // The same voice, for the expected runs.
        voice_ = new piper::Voice();
        std::optional<piper::SpeakerId> speakerId;
        piper::loadVoice(pconfig_, kModel, *configPath_, *voice_, speakerId);
    }

    static void TearDownTestSuite() {
        if (engine_) {
            piper_plus_free(engine_);
            engine_ = nullptr;
        }
        delete voice_;
        voice_ = nullptr;
        delete configPath_;
        configPath_ = nullptr;
    }

    void SetUp() override {
        std::ifstream sysDic(std::string(PIPER_PLUS_OPENJTALK_POST9_DIC_DIR) + "/sys.dic");
        ASSERT_TRUE(sysDic.good())
            << "post9 dictionary not built at " << PIPER_PLUS_OPENJTALK_POST9_DIC_DIR;
        if (!haveModel()) {
            GTEST_SKIP() << "test model not found: " << kModel;
        }
        ASSERT_NE(engine_, nullptr) << piper_plus_get_last_error();
        opts_ = piper_plus_default_options();
        opts_.noise_scale = 0.0f;
        opts_.noise_w = 0.0f;
    }

    std::vector<PhraseRun> synthesize(const std::string& text) {
        RunRecorder recorder;
        float* samples = nullptr;
        int32_t numSamples = 0;
        int32_t sampleRate = 0;
        EXPECT_EQ(piper_plus_synthesize(engine_, text.c_str(), &opts_, &samples, &numSamples,
                                        &sampleRate),
                  PIPER_PLUS_OK)
            << piper_plus_get_last_error();
        piper_plus_free_audio(samples);
        return recorder.runs;
    }

    std::vector<PhraseRun> iterate(const std::string& text) {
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

    static PiperPlusEngine* engine_;
    static piper::Voice* voice_;
    static piper::PiperConfig pconfig_;
    static std::string* configPath_;
    PiperPlusSynthOptions opts_{};
};

PiperPlusEngine* CApiPhraseProsodyOpenJTalkTest::engine_ = nullptr;
piper::Voice* CApiPhraseProsodyOpenJTalkTest::voice_ = nullptr;
piper::PiperConfig CApiPhraseProsodyOpenJTalkTest::pconfig_;
std::string* CApiPhraseProsodyOpenJTalkTest::configPath_ = nullptr;

TEST_F(CApiPhraseProsodyOpenJTalkTest, SynthesizePhrasesGetTheRowsOfTheirPhonemes) {
    for (const auto& text : kTexts) {
        SCOPED_TRACE(text);
        const auto expected = expectedRuns(*voice_, text, true);
        expectSplitInput(expected);
        expectRuns(synthesize(text), expected);
    }
}

TEST_F(CApiPhraseProsodyOpenJTalkTest, IteratorPhrasesGetTheRowsOfTheirPhonemes) {
    for (const auto& text : kTexts) {
        SCOPED_TRACE(text);
        expectRuns(iterate(text), expectedRuns(*voice_, text, true));
    }
}
