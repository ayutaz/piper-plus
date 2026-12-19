/**
 * test_text_prosody_parity.cpp — for a multilingual model, the C++ text path
 * hands the model the phoneme IDs and the prosody_features rows (A1/A2/A3 per
 * ID) the training side wrote for the same sentence.
 *
 * The expected values are tests/fixtures/g2p/text_prosody_cases.json, made by
 * scripts/regenerate_text_prosody_fixture.py from
 * piper_plus_g2p.MultilingualPhonemizer.phonemize_with_prosody laid out on the
 * IDs as piper_train.tools.prepare_multilingual_dataset did; the Python, Rust
 * and Go runtimes read the same file.
 *
 * Each case is made into IDs and prosody as textToAudio does for a
 * multilingual voice with a prosody_features input: phonemizeText (with the
 * requested language as the language id, which picks the Latin-script
 * default), phonemeIdConfigFor with the sentence's EOS, phonemes_to_ids and
 * prosodyForIds. No model is needed: the case's config is parsed as loadVoice
 * parses the .onnx.json, and the CMU / pinyin dictionaries are the canonical
 * ones loadVoice would find (src/rust/piper-plus-g2p/data).
 *
 * The Japanese cases need OpenJTalk; the fixture was made with the
 * pyopenjtalk-plus post9 dictionary, so the test loads the post9 dictionary
 * the build extracts (as test_openjtalk_runtime_ids.cpp does).
 */

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "chinese_phonemize.hpp"
#include "english_phonemize.hpp"
#include "json.hpp"
#include "piper.hpp"

#ifndef PIPER_PLUS_SOURCE_DIR
#error "PIPER_PLUS_SOURCE_DIR must point at the repository root"
#endif
#ifndef PIPER_PLUS_OPENJTALK_POST9_DIC_DIR
#error "PIPER_PLUS_OPENJTALK_POST9_DIC_DIR must point at the post9 dictionary"
#endif

namespace piper {
// Defined in piper.cpp; loadVoice calls them on the model's config.
void parsePhonemizeConfig(nlohmann::json& configRoot, PhonemizeConfig& phonemizeConfig);
void parseModelConfig(nlohmann::json& configRoot, ModelConfig& modelConfig);
}  // namespace piper

namespace {

using nlohmann::json;
using Ids = std::vector<int64_t>;
using Row = std::array<int64_t, 3>;
using Prosody = std::vector<Row>;

const std::string kRoot = PIPER_PLUS_SOURCE_DIR;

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

std::string rowsToString(const Prosody& rows) {
    std::ostringstream out;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        out << (i ? " " : "") << "[" << rows[i][0] << "," << rows[i][1] << "," << rows[i][2] << "]";
    }
    return out.str();
}

}  // namespace

TEST(TextProsodyParity, TextPathMatchesTrainingSide) {
    std::ifstream sysDic(std::string(PIPER_PLUS_OPENJTALK_POST9_DIC_DIR) + "/sys.dic");
    ASSERT_TRUE(sysDic.good()) << "post9 dictionary not built at "
                               << PIPER_PLUS_OPENJTALK_POST9_DIC_DIR;
    usePost9Dictionary();

    const std::string dataDir = kRoot + "/src/rust/piper-plus-g2p/data";
    std::unordered_map<std::string, std::string> cmuDict;
    std::unordered_map<int, std::string> pinyinSingle;
    std::unordered_map<std::string, std::string> pinyinPhrase;
    ASSERT_TRUE(piper::loadCmuDict(dataDir + "/cmudict_data.json", cmuDict));
    ASSERT_TRUE(piper::loadPinyinDicts(dataDir + "/pinyin_single.json",
                                       dataDir + "/pinyin_phrases.json", pinyinSingle,
                                       pinyinPhrase));

    const json fixture = loadJson("tests/fixtures/g2p/text_prosody_cases.json");
    ASSERT_FALSE(fixture["cases"].empty());

    int failed = 0;
    for (const auto& c : fixture["cases"]) {
        const auto language = c["language"].get<std::string>();
        const auto text = c["text"].get<std::string>();
        SCOPED_TRACE(c["config"].get<std::string>() + " " + language + " " + text);

        json config = fixture["configs"][c["config"].get<std::string>()];
        piper::Voice voice;
        piper::parsePhonemizeConfig(config, voice.phonemizeConfig);
        piper::parseModelConfig(config, voice.modelConfig);
        ASSERT_EQ(voice.phonemizeConfig.phonemeType, piper::MultilingualPhonemes);
        ASSERT_TRUE(voice.modelConfig.languageIdMap.has_value());
        // The requested language (--language / the C API language) as the
        // language id; phonemizeText picks the Latin-script default from it.
        voice.synthesisConfig.languageId = voice.modelConfig.languageIdMap->at(language);
        // A model with a prosody_features input (loadVoice sets this from the
        // ONNX inputs); phonemizeText writes the prosody only for such a model.
        voice.session.hasProsodyInput = true;
        voice.cmuDict = cmuDict;
        voice.pinyinSingleDict = pinyinSingle;
        voice.pinyinPhraseDict = pinyinPhrase;

        piper::PhonemizeResult result;
        piper::phonemizeText(voice, text, result);
        if (result.phonemes.size() != 1 || result.prosody.size() != 1) {
            ADD_FAILURE() << result.phonemes.size() << " phoneme units and "
                          << result.prosody.size() << " prosody units for one sentence";
            ++failed;
            continue;
        }
        EXPECT_EQ(result.prosody[0].size(), result.phonemes[0].size())
            << "one prosody row per phoneme";

        // textToAudio without --phoneme-silence: one phrase, the sentence EOS.
        const piper::Phoneme eos = result.eos.empty() ? U'$' : result.eos[0];
        piper::PhonemeIdConfig idConfig = piper::phonemeIdConfigFor(voice.phonemizeConfig, eos);
        std::vector<piper::PhonemeId> ids;
        std::vector<std::ptrdiff_t> idSource;
        std::map<piper::Phoneme, std::size_t> missing;
        piper::phonemes_to_ids(result.phonemes[0], idConfig, ids, missing, &idSource);
        ASSERT_TRUE(voice.phonemizeConfig.interspersePad);
        const auto flat = piper::prosodyForIds(idSource, result.prosody[0], 0);

        Prosody actual;
        for (std::size_t i = 0; i + 2 < flat.size(); i += 3) {
            actual.push_back({flat[i], flat[i + 1], flat[i + 2]});
        }
        const Ids actualIds(ids.begin(), ids.end());
        const auto wantIds = c["phoneme_ids"].get<Ids>();
        const auto wantRows = c["prosody_features"].get<Prosody>();

        EXPECT_TRUE(missing.empty()) << "phonemes missing from the map";
        EXPECT_EQ(actualIds, wantIds);
        EXPECT_EQ(actual, wantRows) << "\n  actual:   " << rowsToString(actual)
                                    << "\n  expected: " << rowsToString(wantRows);
        if (actualIds != wantIds || actual != wantRows) {
            ++failed;
        }
    }
    EXPECT_EQ(failed, 0) << failed << " of " << fixture["cases"].size() << " cases differ";
}
