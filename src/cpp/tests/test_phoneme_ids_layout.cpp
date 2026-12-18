/**
 * test_phoneme_ids_layout.cpp — the phoneme IDs the C++ runtime feeds the
 * model are the IDs the model was trained on (Issue #1067).
 *
 * Multilingual / bilingual models were trained on the layout of
 * `_post_process_ids` (src/python/piper_train/tools/prepare_multilingual_dataset.py):
 *
 *   BOS, PAD, (id, PAD)..., EOS
 *
 * with no extra PAD after an ID that is itself PAD (the pause `_`). A Japanese
 * question ending in `?` ends with `?` as the EOS (`piper_train.preprocess`).
 * Before the fix the C++ text path wrote no BOS and no EOS for these models
 * (`usesOpenJTalk` was true for them, so `phonemes_to_ids` was told the
 * phonemizer had already written them) and put a PAD after a pause too.
 *
 * openjtalk models keep their layout: `^`, the IDs, and `$` (or the question
 * marker), with no PAD, which `piper_train.preprocess` writes (the golden in
 * tests/fixtures/preprocess/legacy_paths_golden.json; before #300 it also
 * ended a statement with `$`, which the runtime keeps).
 *
 * The expected sequences below were written by the training-side functions
 * (`_post_process_ids` for EN/ZH/ES/FR/PT, `piper_train.preprocess` for JA),
 * as in src/python/tests/test_runtime_phoneme_ids_parity.py, which checks the
 * Python runtime against the same functions.
 *
 * The text-path and C API cases read the IDs the runtime actually hands to
 * the model from the debug line every synthesis unit logs
 * ("Converted N phoneme(s) to M phoneme id(s): ..."), before the short-text
 * padding. They need test/models/multilingual-test-medium.onnx and skip
 * without it; the Japanese cases also skip when OpenJTalk is unavailable.
 *
 * The Japanese IDs are pyopenjtalk-plus readings with its post9 dictionary.
 * With another dictionary (r9y9 open_jtalk_dic 1.11 puts other accent marks
 * in "いい天気") the Japanese text cases are checked for the layout only; the
 * IDs of the golden phonemes are checked always. The C++ CI jobs load the
 * post9 dictionary and require the full comparison
 * (PIPER_PLUS_EXPECT_POST9_DICTIONARY=1).
 */

#include <gtest/gtest.h>
#include <spdlog/sinks/ostream_sink.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "json.hpp"
#include "openjtalk_phonemize.hpp"
#include "piper.hpp"
#include "piper_plus.h"

namespace fs = std::filesystem;
using Ids = std::vector<int64_t>;

namespace {

// ---------------------------------------------------------------------------
// Expected IDs, written by the training-side preprocessing for the phonemes
// the runtime G2P gives these texts (multilingual-test-medium.onnx.json map).
// ---------------------------------------------------------------------------

struct TextCase {
    const char* language;
    const char* text;
    Ids ids;
};

const std::vector<TextCase>& textCases() {
    static const std::vector<TextCase> cases = {
        {"en", "Hello world.", {1,  0, 54, 0, 68, 0, 77, 0, 87, 0, 14, 0, 74, 0, 89, 0,
                                63, 0, 87, 0, 72, 0, 75, 0, 77, 0, 40, 0, 91, 0, 2}},
        // A "?" outside Japanese is a phoneme: "?", PAD, then "$".
        {"en", "Is it raining?", {1,  0, 73, 0, 50, 0, 89, 0, 73, 0, 38, 0, 89, 0, 80, 0,
                                  87, 0, 13, 0, 73, 0, 57, 0, 73, 0, 79, 0, 3,  0, 2}},
        {"zh", u8"你好，世界。", {1,   0, 57,  0, 11,  0, 143, 0, 108, 0, 113, 0, 144, 0, 90, 0,
                                  105, 0, 140, 0, 145, 0, 100, 0, 121, 0, 145, 0, 91,  0, 2}},
        {"es",
         u8"¿Dónde está la biblioteca?",
         {1,  0,  154, 0,  40, 0,  87, 0,  14, 0,  57, 0,  40, 0,  13, 0,  89, 0,  13, 0,   48,
          0,  38, 0,   87, 0,  10, 0,  89, 0,  77, 0,  10, 0,  89, 0,  44, 0,  11, 0,  150, 0,
          77, 0,  11,  0,  14, 0,  38, 0,  87, 0,  13, 0,  32, 0,  10, 0,  3,  0,  2}},
        {"fr", "Il fait beau aujourd'hui.", {1,   0,  11, 0,  77,  0,  89, 0,  53, 0,  70, 0,  89,
                                             0,   44, 0,  14, 0,   89, 0,  14, 0,  82, 0,  12, 0,
                                             161, 0,  89, 0,  160, 0,  11, 0,  91, 0,  2}},
        {"pt", u8"O gato está dormindo.", {1,  0, 14,  0, 89, 0, 78, 0, 10, 0, 38, 0, 12, 0, 89,  0,
                                           13, 0, 48,  0, 38, 0, 10, 0, 89, 0, 40, 0, 14, 0, 161, 0,
                                           59, 0, 169, 0, 40, 0, 12, 0, 91, 0, 2}},
        // The pause "_" (ID 0) after こんにちは gets no second PAD ("10, 0, 0, 33").
        // Same sequence as tests/fixtures/audio-corpus/parity/deterministic_phoneme_ids.jsonl.
        {"ja",
         u8"こんにちは、今日はいい天気ですね。",
         {1,  0,  32, 0,  14, 0,  8, 0,  27, 0,  57, 0,  11, 0,  46, 0,  11, 0,
          63, 0,  10, 0,  0,  33, 0, 14, 0,  9,  0,  8,  0,  14, 0,  63, 0,  10,
          0,  11, 0,  8,  0,  11, 0, 38, 0,  13, 0,  9,  0,  8,  0,  28, 0,  32,
          0,  11, 0,  40, 0,  13, 0, 48, 0,  17, 0,  57, 0,  13, 0,  2}},
        // A Japanese question ends with "?" (ID 3) as the EOS, not "$".
        {"ja", u8"元気ですか？", {1, 0,  35, 0,  13, 0,  9, 0,  8, 0,  28, 0,  32, 0, 11,
                                  0, 40, 0,  13, 0,  48, 0, 17, 0, 32, 0,  10, 0,  3}},
        {"ja", u8"こんにちは。", {1,  0, 32, 0, 14, 0, 8,  0, 27, 0, 57, 0,
                                  11, 0, 46, 0, 11, 0, 63, 0, 10, 0, 2}},
    };
    return cases;
}

bool isJapanese(const TextCase& c) { return std::string(c.language) == "ja"; }

std::string caseName(const TextCase& c) { return std::string(c.language) + ": " + c.text; }

// ---------------------------------------------------------------------------
// Fixture files
// ---------------------------------------------------------------------------

std::optional<std::string> findModel() {
    for (const char* path : {"test/models/multilingual-test-medium.onnx",
                             "../test/models/multilingual-test-medium.onnx",
                             "../../test/models/multilingual-test-medium.onnx"}) {
        if (fs::exists(path) && fs::exists(std::string(path) + ".json")) {
            return std::string(path);
        }
    }
    return std::nullopt;
}

// The repository root: the model lives in <root>/test/models.
std::optional<fs::path> repoRoot() {
    auto model = findModel();
    if (!model) {
        return std::nullopt;
    }
    return fs::absolute(*model).parent_path().parent_path().parent_path();
}

nlohmann::json readJson(const fs::path& path) {
    std::ifstream file(path);
    return nlohmann::json::parse(file);
}

// The Japanese case of tests/fixtures/preprocess/legacy_paths_golden.json.
nlohmann::json japaneseGolden(const fs::path& root) {
    return readJson(root / "tests/fixtures/preprocess/legacy_paths_golden.json")["cases"]["ja"];
}

// The phonemes piper_train.preprocess wrote for golden row i, with the "$"
// the runtime keeps after a statement (see OpenJTalkTextMatchesPreprocessGolden).
std::vector<piper::Phoneme> goldenPhonemes(const nlohmann::json& golden, std::size_t i) {
    std::vector<piper::Phoneme> phonemes;
    for (const auto& phoneme : golden["dataset"][i]["phonemes"]) {
        auto codepoints =
            piper::parsePhonemeString(phoneme.get<std::string>(), piper::PHONEME_TYPE_OPENJTALK);
        phonemes.insert(phonemes.end(), codepoints.begin(), codepoints.end());
    }
    if (phonemes.empty() || phonemes.back() != U'?') {
        phonemes.push_back(U'$');
    }
    return phonemes;
}

// True when the OpenJTalk dictionary this process loads reads every golden
// text as pyopenjtalk-plus did. The golden (and the Japanese IDs pinned in
// textCases) come from the pyopenjtalk-plus post9 dictionary, which the
// runtime downloads by default; another dictionary (r9y9 open_jtalk_dic 1.11
// puts other accent marks in "いい天気") falls back to the layout check.
//
// The C++ CI jobs load the post9 dictionary the build extracts and set
// PIPER_PLUS_EXPECT_POST9_DICTIONARY=1, so there a dictionary that reads the
// golden otherwise fails instead of falling back without a word (#1075).
bool openjtalkReadsLikeTheGolden(const fs::path& root) {
    const char* expect = std::getenv("PIPER_PLUS_EXPECT_POST9_DICTIONARY");
    const bool post9Expected = expect != nullptr && std::string(expect) == "1";
    const auto golden = japaneseGolden(root);
    for (std::size_t i = 0; i < golden["texts"].size(); ++i) {
        const auto text = golden["texts"][i].get<std::string>();
        std::vector<std::vector<piper::Phoneme>> sentences;
        piper::phonemize_openjtalk(text, sentences);
        if (sentences.size() != 1 || sentences[0] != goldenPhonemes(golden, i)) {
            // No sentences: OpenJTalk is unavailable, which the tests skip on.
            if (post9Expected && !sentences.empty()) {
                ADD_FAILURE() << "PIPER_PLUS_EXPECT_POST9_DICTIONARY=1, but the OpenJTalk "
                                 "dictionary reads \""
                              << text << "\" otherwise than the pyopenjtalk-plus post9 golden";
            }
            return false;
        }
    }
    return true;
}

// BOS, PAD, (id, PAD)..., EOS with no second PAD after a pause (ID 0): the
// layout of _post_process_ids, whatever the phonemes are.
bool isTrainingLayout(const Ids& ids) {
    if (ids.size() < 3 || ids[0] != 1 || ids[1] != 0 || (ids.back() != 2 && ids.back() != 3)) {
        return false;
    }
    std::size_t i = 2;
    while (i + 1 < ids.size()) {
        if (ids[i] == 0) {
            i += 1;
        } else if (ids[i + 1] == 0) {
            i += 2;
        } else {
            return false;
        }
    }
    return i == ids.size() - 1;
}

// The pinned IDs for EN/ZH/ES/FR/PT, and for JA when the dictionary reads the
// golden texts as pyopenjtalk-plus did; otherwise the JA IDs are checked for
// the training layout only (see openjtalkReadsLikeTheGolden).
void expectCaseIds(const Ids& got, const TextCase& c, bool japanesePinned,
                   const std::string& label) {
    if (isJapanese(c) && !japanesePinned) {
        EXPECT_TRUE(isTrainingLayout(got)) << label << caseName(c);
    } else {
        EXPECT_EQ(got, c.ids) << label << caseName(c);
    }
}

// ---------------------------------------------------------------------------
// The IDs each synthesis unit hands to the model, read from its debug line.
// ---------------------------------------------------------------------------

class UnitIdsCapture {
   public:
    UnitIdsCapture() {
        auto logger = spdlog::default_logger();
        previousLevel_ = logger->level();
        for (auto& sink : logger->sinks()) {
            otherSinks_.emplace_back(sink, sink->level());
            // Keep the console as quiet as it was.
            sink->set_level(std::max(previousLevel_, sink->level()));
        }
        sink_ = std::make_shared<spdlog::sinks::ostream_sink_mt>(stream_);
        sink_->set_pattern("%v");
        sink_->set_level(spdlog::level::debug);
        logger->sinks().push_back(sink_);
        logger->set_level(spdlog::level::debug);
    }

    ~UnitIdsCapture() {
        auto logger = spdlog::default_logger();
        auto& sinks = logger->sinks();
        sinks.erase(std::remove(sinks.begin(), sinks.end(), sink_), sinks.end());
        for (auto& [sink, level] : otherSinks_) {
            sink->set_level(level);
        }
        logger->set_level(previousLevel_);
    }

    std::vector<Ids> units() {
        std::vector<Ids> result;
        std::istringstream lines(stream_.str());
        std::string line;
        const std::string marker = "phoneme id(s): ";
        while (std::getline(lines, line)) {
            auto pos = line.find(marker);
            if (line.rfind("Converted ", 0) != 0 || pos == std::string::npos) {
                continue;
            }
            Ids ids;
            std::istringstream numbers(line.substr(pos + marker.size()));
            std::string token;
            while (std::getline(numbers, token, ',')) {
                // spdlog ends a line with "\r\n" on Windows, so the blank after
                // the last ", " is " \r" there.
                if (token.find_first_not_of(" \t\r\n") != std::string::npos) {
                    ids.push_back(std::stoll(token));
                }
            }
            result.push_back(std::move(ids));
        }
        return result;
    }

   private:
    std::ostringstream stream_;
    std::shared_ptr<spdlog::sinks::ostream_sink_mt> sink_;
    std::vector<std::pair<spdlog::sink_ptr, spdlog::level::level_enum>> otherSinks_;
    spdlog::level::level_enum previousLevel_ = spdlog::level::info;
};

piper::PhonemeIdMap tinyMap() {
    return {
        {U'_', {0}},  {U'^', {1}},  {U'$', {2}},      {U'?', {3}},
        {U'a', {10}}, {U'b', {11}}, {U'x', {12, 13}},
    };
}

Ids toIds(const std::vector<piper::Phoneme>& phonemes, piper::PhonemeIdConfig config,
          std::vector<std::ptrdiff_t>* sourceIndex = nullptr) {
    std::vector<piper::PhonemeId> ids;
    std::map<piper::Phoneme, std::size_t> missing;
    piper::phonemes_to_ids(phonemes, config, ids, missing, sourceIndex);
    return Ids(ids.begin(), ids.end());
}

piper::PhonemeIdConfig multilingualConfig() {
    piper::PhonemizeConfig phonemize;
    phonemize.phonemeType = piper::MultilingualPhonemes;
    phonemize.interspersePad = true;
    phonemize.phonemeIdMap = tinyMap();
    return piper::phonemeIdConfigFor(phonemize);
}

}  // namespace

// ===========================================================================
// phonemes_to_ids: the layout itself (no model)
// ===========================================================================

// The cases of test_synthetic_phonemes_match_training (Python), whose expected
// values _post_process_ids writes.
TEST(PhonemeIdsLayout, MultilingualMatchesPostProcessIds) {
    const auto config = multilingualConfig();
    struct Case {
        std::vector<piper::Phoneme> phonemes;
        Ids ids;
    };
    const std::vector<Case> cases = {
        {{}, {1, 0, 2}},
        {{U'a'}, {1, 0, 10, 0, 2}},
        {{U'_'}, {1, 0, 0, 2}},
        {{U'a', U'_', U'_', U'b'}, {1, 0, 10, 0, 0, 0, 11, 0, 2}},
        {{U'_', U'a', U'_'}, {1, 0, 0, 10, 0, 0, 2}},
        {{U'x', U'a', U'?'}, {1, 0, 12, 0, 13, 0, 10, 0, 3, 0, 2}},
    };
    for (const auto& c : cases) {
        EXPECT_EQ(toIds(c.phonemes, config), c.ids) << c.phonemes.size() << " phonemes";
    }
}

TEST(PhonemeIdsLayout, MultilingualEndsWithTheGivenEos) {
    piper::PhonemizeConfig phonemize;
    phonemize.phonemeType = piper::MultilingualPhonemes;
    phonemize.phonemeIdMap = tinyMap();

    EXPECT_EQ(toIds({U'a'}, piper::phonemeIdConfigFor(phonemize, U'?')), (Ids{1, 0, 10, 0, 3}));
    // A marker the map does not have (the PUA ?! here) falls back to "$",
    // as piper_train.preprocess does.
    EXPECT_EQ(toIds({U'a'}, piper::phonemeIdConfigFor(phonemize, 0xE016)), (Ids{1, 0, 10, 0, 2}));
}

TEST(PhonemeIdsLayout, SourceIndexPointsAtThePhonemeOfEachId) {
    std::vector<std::ptrdiff_t> source;
    const Ids ids = toIds({U'x', U'_', U'q', U'a'}, multilingualConfig(), &source);
    // "q" is not in the map and writes nothing.
    EXPECT_EQ(ids, (Ids{1, 0, 12, 0, 13, 0, 0, 10, 0, 2}));
    EXPECT_EQ(source, (std::vector<std::ptrdiff_t>{-1, -1, 0, -1, 0, -1, 1, 3, -1, -1}));
}

// openjtalk: the phonemizer writes "^ ... $" itself and there is no PAD.
TEST(PhonemeIdsLayout, OpenJTalkKeepsItsPhonemesAsIs) {
    piper::PhonemizeConfig phonemize;
    phonemize.phonemeType = piper::OpenJTalkPhonemes;
    phonemize.interspersePad = false;
    phonemize.phonemeIdMap = tinyMap();
    const auto config = piper::phonemeIdConfigFor(phonemize);

    EXPECT_EQ(toIds({U'^', U'a', U'_', U'b', U'$'}, config), (Ids{1, 10, 0, 11, 2}));
    EXPECT_EQ(toIds({U'^', U'a', U'?'}, config), (Ids{1, 10, 3}));
}

// openjtalk text to IDs against what piper_train.preprocess writes. The IDs
// of the golden phonemes are checked whatever the dictionary; the text is
// checked only with a dictionary that reads it as pyopenjtalk-plus did.
TEST(PhonemeIdsLayout, OpenJTalkTextMatchesPreprocessGolden) {
    auto root = repoRoot();
    if (!root) {
        GTEST_SKIP() << "repository root not found (test model absent)";
    }
    const auto golden = japaneseGolden(*root);
    ASSERT_EQ(golden["config"]["phoneme_type"], "openjtalk");

    piper::PhonemizeConfig phonemize;
    phonemize.phonemeType = piper::OpenJTalkPhonemes;
    phonemize.interspersePad = false;
    for (auto& [phoneme, ids] : golden["config"]["phoneme_id_map"].items()) {
        auto codepoints = piper::parsePhonemeString(phoneme, piper::PHONEME_TYPE_OPENJTALK);
        if (codepoints.size() != 1) {
            continue;
        }
        phonemize.phonemeIdMap[codepoints[0]] = ids.get<std::vector<piper::PhonemeId>>();
    }
    const auto config = piper::phonemeIdConfigFor(phonemize);
    const int64_t eos = golden["config"]["phoneme_id_map"]["$"][0].get<int64_t>();

    const auto& texts = golden["texts"];
    const auto& rows = golden["dataset"];
    ASSERT_EQ(texts.size(), rows.size());
    std::vector<Ids> expected;
    for (std::size_t i = 0; i < texts.size(); ++i) {
        Ids ids = rows[i]["phoneme_ids"].get<Ids>();
        // Since #300 preprocess ends a statement with no EOS; the runtime keeps
        // the "$" the released openjtalk models were trained with (before #300).
        if (ids.back() != 3) {
            ids.push_back(eos);
        }
        EXPECT_EQ(toIds(goldenPhonemes(golden, i), config), ids) << texts[i].get<std::string>();
        expected.push_back(std::move(ids));
    }

    for (std::size_t i = 0; i < texts.size(); ++i) {
        const auto text = texts[i].get<std::string>();
        std::vector<std::vector<piper::Phoneme>> sentences;
        piper::phonemize_openjtalk(text, sentences);
        if (sentences.empty()) {
            GTEST_SKIP() << "OpenJTalk unavailable";
        }
        ASSERT_EQ(sentences.size(), 1u) << text;
    }
    // Not GTEST_SKIP: CI fails on a skip outside docs/spec/test-skip-allowlist.toml,
    // and the IDs of the golden phonemes were checked above.
    if (!openjtalkReadsLikeTheGolden(*root)) {
        std::cerr << "note: this OpenJTalk dictionary reads the golden texts otherwise "
                     "(the golden is pyopenjtalk-plus post9); text not compared\n";
        return;
    }
    for (std::size_t i = 0; i < texts.size(); ++i) {
        const auto text = texts[i].get<std::string>();
        std::vector<std::vector<piper::Phoneme>> sentences;
        piper::phonemize_openjtalk(text, sentences);
        EXPECT_EQ(toIds(sentences[0], config), expected[i]) << text;
    }
}

// The inline Japanese golden is the shared audio parity fixture.
TEST(PhonemeIdsLayout, JapaneseGoldenIsTheAudioParityFixture) {
    auto root = repoRoot();
    if (!root) {
        GTEST_SKIP() << "repository root not found (test model absent)";
    }
    std::ifstream file(*root /
                       "tests/fixtures/audio-corpus/parity/deterministic_phoneme_ids.jsonl");
    std::string line;
    ASSERT_TRUE(std::getline(file, line));
    const auto fixture = nlohmann::json::parse(line);
    const auto it = std::find_if(textCases().begin(), textCases().end(), [](const TextCase& c) {
        return std::string(c.text) == u8"こんにちは、今日はいい天気ですね。";
    });
    ASSERT_NE(it, textCases().end());
    EXPECT_EQ(fixture["phoneme_ids"].get<Ids>(), it->ids);
}

// ===========================================================================
// Text to IDs through the runtime (model required)
// ===========================================================================

class PhonemeIdsTextPathTest : public ::testing::Test {
   protected:
    void SetUp() override {
        model_ = findModel();
        if (!model_) {
            GTEST_SKIP() << "Test model not found";
        }
    }

    // True when OpenJTalk produced no Japanese phonemes (dictionary missing).
    static bool japaneseUnavailable(const std::vector<Ids>& units) {
        return units.empty() || (units.size() == 1 && units[0].empty());
    }

    std::optional<std::string> model_;
};

// piper::textToAudio: the CLI's text path.
TEST_F(PhonemeIdsTextPathTest, TextToAudioWritesTheTrainingLayout) {
    piper::PiperConfig config;
    piper::Voice voice;
    std::optional<piper::SpeakerId> speakerId;
    piper::loadVoice(config, *model_, *model_ + ".json", voice, speakerId, "cpu");
    piper::initialize(config);
    ASSERT_TRUE(voice.modelConfig.languageIdMap.has_value());
    const bool japanesePinned = openjtalkReadsLikeTheGolden(*repoRoot());

    for (const auto& c : textCases()) {
        voice.synthesisConfig.languageId = voice.modelConfig.languageIdMap->at(c.language);
        std::vector<int16_t> audio;
        piper::SynthesisResult result;
        std::vector<Ids> units;
        {
            UnitIdsCapture capture;
            piper::textToAudio(config, voice, c.text, audio, result, nullptr);
            units = capture.units();
        }
        if (isJapanese(c) && japaneseUnavailable(units)) {
            GTEST_SKIP() << "OpenJTalk unavailable";
        }
        ASSERT_EQ(units.size(), 1u) << caseName(c);
        expectCaseIds(units[0], c, japanesePinned, "");
    }
    piper::terminate(config);
}

// The C API one-shot (textToAudioFloat) and iterator (phonemesToAudioFloat)
// paths, which Swift, Dart, Godot and the Kotlin JNI wrapper call.
TEST_F(PhonemeIdsTextPathTest, CApiWritesTheTrainingLayout) {
    PiperPlusConfig engineConfig = {};
    const std::string configPath = *model_ + ".json";
    engineConfig.model_path = model_->c_str();
    engineConfig.config_path = configPath.c_str();
    engineConfig.provider = "cpu";
    engineConfig.num_threads = 1;
    PiperPlusEngine* engine = nullptr;
    ASSERT_EQ(piper_plus_create(&engineConfig, &engine), PIPER_PLUS_OK)
        << piper_plus_get_last_error();
    const bool japanesePinned = openjtalkReadsLikeTheGolden(*repoRoot());

    for (const auto& c : textCases()) {
        auto opts = piper_plus_default_options();
        opts.language_id = piper_plus_language_id(engine, c.language);
        ASSERT_GE(opts.language_id, 0) << c.language;

        std::vector<Ids> oneShot;
        {
            UnitIdsCapture capture;
            float* samples = nullptr;
            int32_t numSamples = 0, sampleRate = 0;
            ASSERT_EQ(
                piper_plus_synthesize(engine, c.text, &opts, &samples, &numSamples, &sampleRate),
                PIPER_PLUS_OK)
                << piper_plus_get_last_error();
            piper_plus_free_audio(samples);
            oneShot = capture.units();
        }

        std::vector<Ids> iterator;
        {
            UnitIdsCapture capture;
            ASSERT_EQ(piper_plus_synth_start(engine, c.text, &opts), PIPER_PLUS_OK)
                << piper_plus_get_last_error();
            for (;;) {
                PiperPlusAudioChunk chunk = {};
                PiperPlusStatus rc = piper_plus_synth_next(engine, &chunk);
                ASSERT_NE(rc, PIPER_PLUS_ERR) << piper_plus_get_last_error();
                if (rc == PIPER_PLUS_DONE) {
                    break;
                }
            }
            iterator = capture.units();
        }

        if (isJapanese(c) && japaneseUnavailable(oneShot)) {
            piper_plus_free(engine);
            GTEST_SKIP() << "OpenJTalk unavailable";
        }
        ASSERT_EQ(oneShot.size(), 1u) << "one-shot, " << caseName(c);
        expectCaseIds(oneShot[0], c, japanesePinned, "one-shot, ");
        ASSERT_EQ(iterator.size(), 1u) << "iterator, " << caseName(c);
        expectCaseIds(iterator[0], c, japanesePinned, "iterator, ");
    }
    piper_plus_free(engine);
}
