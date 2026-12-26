/**
 * test_encode_training_layout.cpp — the C++ runtime turns phoneme tokens into
 * the phoneme IDs the training side writes for them (Issue #1066).
 *
 * Fixture: tests/fixtures/g2p/encode_training_layout.json. Each case gives the
 * phoneme tokens of one utterance (BOS/EOS stripped, as MultilingualPhonemizer
 * returns them), its EOS (`$`, or `?` for a Japanese question) and the IDs
 * `_post_process_ids` (src/python/piper_train/tools/prepare_multilingual_dataset.py,
 * the canonical source) writes for them:
 *
 *   BOS, PAD, (id, PAD)..., EOS
 *
 * with no extra PAD after an id that is itself PAD (the pause `_`), and a
 * token missing from the map dropped with no PAD. The map is the
 * phoneme_id_map of the config the fixture names
 * (test/models/multilingual-test-medium.onnx.json).
 *
 * The IDs are made with the functions the C++ multilingual text path uses
 * (textToAudio in piper.cpp): parsePhonemizeConfig reads the config as
 * loadVoice does, each token becomes its codepoints through the pua.json table
 * of phoneme_parser.cpp (piper::phonemeTokenToPhonemes, the token rule of
 * parsePhonemeString), and phonemeIdConfigFor(config, eos) + phonemes_to_ids
 * write the IDs with the case's EOS. No model and no G2P are needed.
 *
 * Every case of the fixture is compared, whatever its language, and the test
 * checks that the number of cases compared is the number in the fixture.
 */

#include <gtest/gtest.h>

#include <cstdint>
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

namespace piper {
// Defined in piper.cpp; loadVoice calls it on the model's config.
void parsePhonemizeConfig(nlohmann::json& configRoot, PhonemizeConfig& phonemizeConfig);
}  // namespace piper

namespace {

using nlohmann::json;
using Ids = std::vector<int64_t>;

const std::string kRoot = PIPER_PLUS_SOURCE_DIR;
const char* const kFixture = "tests/fixtures/g2p/encode_training_layout.json";

json loadJson(const std::string& relative) {
    std::ifstream in(kRoot + "/" + relative, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open " + relative);
    }
    std::stringstream buf;
    buf << in.rdbuf();
    return json::parse(buf.str());
}

std::string idsToString(const Ids& ids) {
    std::ostringstream out;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        out << (i ? ", " : "") << ids[i];
    }
    return out.str();
}

// The phonemes of the case's tokens, one token at a time. No map is given: a
// pua.json token becomes its PUA symbol even when the model lacks it, and
// phonemes_to_ids then drops it with no PAD, as the training side drops a
// mapped token missing from id_map (map_token, then `in id_map`). The phonemes
// the C++ G2P hands to phonemes_to_ids are PUA symbols in the same way.
std::vector<piper::Phoneme> tokensToPhonemes(const std::vector<std::string>& tokens) {
    std::vector<piper::Phoneme> phonemes;
    for (const auto& token : tokens) {
        const auto symbols = piper::phonemeTokenToPhonemes(token);
        phonemes.insert(phonemes.end(), symbols.begin(), symbols.end());
    }
    return phonemes;
}

}  // namespace

TEST(EncodeTrainingLayout, TokensGiveTheTrainingSideIds) {
    const json fixture = loadJson(kFixture);
    ASSERT_TRUE(fixture["cases"].is_array());
    const std::size_t caseCount = fixture["cases"].size();
    ASSERT_GT(caseCount, 0u);

    json config = loadJson(fixture["phoneme_id_map"].get<std::string>());
    piper::PhonemizeConfig phonemizeConfig;
    piper::parsePhonemizeConfig(config, phonemizeConfig);
    ASSERT_EQ(phonemizeConfig.phonemeType, piper::MultilingualPhonemes);

    std::size_t compared = 0;
    for (const auto& c : fixture["cases"]) {
        const std::string name = c["name"].get<std::string>();
        const auto tokens = c["tokens"].get<std::vector<std::string>>();
        const auto eosToken = c["eos"].get<std::string>();
        const auto expected = c["expected_ids"].get<Ids>();

        const auto eos = piper::phonemeTokenToPhonemes(eosToken);
        ASSERT_EQ(eos.size(), 1u) << name << ": EOS '" << eosToken << "' is not one symbol";

        const auto phonemes = tokensToPhonemes(tokens);
        piper::PhonemeIdConfig idConfig = piper::phonemeIdConfigFor(phonemizeConfig, eos.front());
        std::vector<piper::PhonemeId> ids;
        std::map<piper::Phoneme, std::size_t> missing;
        piper::phonemes_to_ids(phonemes, idConfig, ids, missing);

        EXPECT_EQ(ids, expected) << name << " (" << c["language"].get<std::string>() << ")\n"
                                 << "  actual:   " << idsToString(ids) << "\n"
                                 << "  expected: " << idsToString(expected);
        ++compared;
    }
    EXPECT_EQ(compared, caseCount);
}
