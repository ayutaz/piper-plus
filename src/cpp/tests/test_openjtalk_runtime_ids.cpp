/**
 * test_openjtalk_runtime_ids.cpp — for a single-language openjtalk model, the
 * C++ text path hands the model the phoneme IDs the Python runtime writes
 * (PiperVoice.phonemize -> phonemes_to_ids) and the prosody
 * piper_train.preprocess writes.
 *
 * The expected values are tests/fixtures/g2p/ja_openjtalk_runtime_ids.json,
 * made by scripts/regenerate_ja_openjtalk_runtime_ids.py; the Go runtime reads
 * the same file (src/go/piperplus/openjtalk_runtime_ids_test.go). The cases
 * cover the C port of the pyopenjtalk-plus NJD rules in openjtalk_api.c,
 * among them retreat_acc_nuc ("3度"), modify_filler_accent ("ギットハブ",
 * "apiキー", "ゴーゲンゴ入門") and the "記号,空白" morphs pyopenjtalk-plus
 * drops ("こんにちは こんにちは").
 *
 * The fixture is read with the pyopenjtalk-plus post9 dictionary, so this
 * test loads the post9 dictionary the build extracts from the same sdist
 * (OPENJTALK_DIC_DIR in cmake/ExternalDeps.cmake), whatever
 * OPENJTALK_DICTIONARY_PATH says: another dictionary (r9y9 open_jtalk_dic
 * 1.11) reads some of these texts otherwise. The C++ CI jobs point
 * OPENJTALK_DICTIONARY_PATH at a copy of the same post9 dictionary.
 *
 * The text is split with splitTextToSentences, as the C API (synth_start) and
 * textToAudioStreaming split it, and each sentence is made into IDs and
 * prosody as textToAudio does for an openjtalk voice: phonemizeText,
 * phonemeIdConfigFor with the sentence's EOS, phonemes_to_ids, and the
 * prosody of each phoneme matched one to one.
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

#include "json.hpp"
#include "piper.hpp"

#ifndef PIPER_PLUS_SOURCE_DIR
#error "PIPER_PLUS_SOURCE_DIR must point at the repository root"
#endif
#ifndef PIPER_PLUS_OPENJTALK_POST9_DIC_DIR
#error "PIPER_PLUS_OPENJTALK_POST9_DIC_DIR must point at the post9 dictionary"
#endif

namespace piper {
// Defined in piper.cpp; loadVoice calls it on the model's config.
void parsePhonemizeConfig(nlohmann::json& configRoot, PhonemizeConfig& phonemizeConfig);
}  // namespace piper

namespace {

using nlohmann::json;
using Ids = std::vector<int64_t>;
using Prosody = std::vector<std::array<int64_t, 3>>;

json loadJson(const std::string& relative) {
    std::ifstream in(std::string(PIPER_PLUS_SOURCE_DIR) + "/" + relative, std::ios::binary);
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

}  // namespace

TEST(OpenJTalkRuntimeIds, TextPathMatchesPython) {
    std::ifstream sysDic(std::string(PIPER_PLUS_OPENJTALK_POST9_DIC_DIR) + "/sys.dic");
    ASSERT_TRUE(sysDic.good()) << "post9 dictionary not built at "
                               << PIPER_PLUS_OPENJTALK_POST9_DIC_DIR;
    usePost9Dictionary();

    json config =
        loadJson("tests/fixtures/preprocess/legacy_paths_golden.json")["cases"]["ja"]["config"];
    const json fixture = loadJson("tests/fixtures/g2p/ja_openjtalk_runtime_ids.json");
    ASSERT_FALSE(fixture["cases"].empty());

    piper::Voice voice;
    piper::parsePhonemizeConfig(config, voice.phonemizeConfig);
    ASSERT_EQ(voice.phonemizeConfig.phonemeType, piper::OpenJTalkPhonemes);
    // A model with a prosody_features input (loadVoice sets this from the
    // ONNX inputs); phonemizeText writes the prosody only for such a model.
    voice.session.hasProsodyInput = true;

    for (const auto& c : fixture["cases"]) {
        const auto text = c["text"].get<std::string>();
        SCOPED_TRACE(text);

        // The C API (synth_start) and textToAudioStreaming split as
        // PiperVoice.phonemize does and synthesize each sentence alone.
        const auto sentences = piper::splitTextToSentences(text, piper::OpenJTalkPhonemes);
        const auto& expected = c["sentences"];
        if (sentences.size() != expected.size()) {
            ADD_FAILURE() << sentences.size() << " sentences, Python has " << expected.size();
            continue;
        }

        for (std::size_t s = 0; s < expected.size(); ++s) {
            const auto& want = expected[s];
            SCOPED_TRACE(want["text"].get<std::string>());
            EXPECT_EQ(sentences[s], want["text"].get<std::string>());

            piper::PhonemizeResult result;
            piper::phonemizeText(voice, sentences[s], result);
            if (result.phonemes.size() != 1 || result.prosody.size() != 1) {
                ADD_FAILURE() << result.phonemes.size() << " phoneme units and "
                              << result.prosody.size() << " prosody units for one sentence";
                continue;
            }

            const piper::Phoneme eos = result.eos.empty() ? U'$' : result.eos[0];
            piper::PhonemeIdConfig idConfig = piper::phonemeIdConfigFor(voice.phonemizeConfig, eos);
            std::vector<piper::PhonemeId> ids;
            std::map<piper::Phoneme, std::size_t> missing;
            piper::phonemes_to_ids(result.phonemes[0], idConfig, ids, missing);
            EXPECT_TRUE(missing.empty()) << "phonemes missing from the map";
            EXPECT_EQ(Ids(ids.begin(), ids.end()), want["phoneme_ids"].get<Ids>());

            // textToAudio's openjtalk branch: one prosody row per ID, zeros
            // past the phonemizer's rows.
            Prosody prosody(ids.size(), {0, 0, 0});
            const auto& rows = result.prosody[0];
            for (std::size_t i = 0; i < prosody.size() && i < rows.size(); ++i) {
                prosody[i] = {rows[i].a1, rows[i].a2, rows[i].a3};
            }
            EXPECT_EQ(prosody, want["prosody"].get<Prosody>());
        }
    }
}
