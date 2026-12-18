/**
 * Test: the [[ phonemes ]] notation and the --raw-phonemes tokens follow the
 * rules every runtime shares (Issue #1087).
 *
 * Cases: tests/fixtures/phoneme_input/inline_cases.json, read here directly.
 * Canonical behaviour: C# InlinePhonemeParser / RawPhonemeParser (#1011,
 * #1014).
 *
 *   * parse_cases: parsePhonemeNotation() splits the input into the same
 *     text / phoneme segments.
 *   * token_cases: parsePhonemeString() with the model's map, then the IDs
 *     the production phonemes_to_ids() writes with no BOS, EOS or PAD, give
 *     the case's IDs. A symbol the map lacks is dropped there (and counted as
 *     missing), which is the fixture's "skipped with a warning".
 *
 *   * raw_cases: parseRawPhonemeLine() (what main.cpp reads a
 *     --raw-phonemes line with), then phonemes_to_ids() with the IDs config
 *     phonemeIdConfigFor() gives that layout, give the case's IDs (Issues
 *     #1015, #1088).
 *
 * assembly_cases are not run here: C++ has no function that joins the
 * segments into one utterance. phonemizeText() makes each segment its own
 * sentence, and its text segments call the real OpenJTalk / multilingual
 * G2P, so the fixture's stub G2P cannot be put in.
 */

#include <gtest/gtest.h>

#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../json.hpp"
#include "../phoneme_ids.hpp"
#include "../phoneme_parser.hpp"
#include "../utf8.h"

#ifndef PIPER_PLUS_SOURCE_DIR
#error "PIPER_PLUS_SOURCE_DIR must point at the repository root"
#endif

namespace {

using nlohmann::json;
using piper::Phoneme;
using piper::PhonemeId;
using piper::PhonemeIdMap;

const std::string kFixture =
    std::string(PIPER_PLUS_SOURCE_DIR) + "/tests/fixtures/phoneme_input/inline_cases.json";

const json& cases() {
    static const json doc = [] {
        std::ifstream in(kFixture, std::ios::binary);
        if (!in) throw std::runtime_error("cannot open " + kFixture);
        std::stringstream buf;
        buf << in.rdbuf();
        return json::parse(buf.str());
    }();
    return doc;
}

std::vector<char32_t> codepoints(const std::string& s) {
    std::vector<char32_t> out;
    utf8::utf8to32(s.begin(), s.end(), std::back_inserter(out));
    return out;
}

// A fixture map as the C++ runtime holds a model's map: keyed by codepoint.
// Every key of the fixture maps is one codepoint.
PhonemeIdMap idMapNamed(const std::string& name) {
    PhonemeIdMap map;
    for (const auto& [key, ids] : cases()["phoneme_id_maps"][name].items()) {
        const auto cps = codepoints(key);
        if (cps.size() != 1) {
            ADD_FAILURE() << "map '" << name << "' key '" << key << "' is not one codepoint";
            continue;
        }
        map[cps.front()] = ids.get<std::vector<PhonemeId>>();
    }
    return map;
}

piper::PhonemeTypeInt phonemeTypeFor(const std::string& mapName) {
    return mapName == "ja" ? piper::PHONEME_TYPE_OPENJTALK : piper::PHONEME_TYPE_MULTILINGUAL;
}

std::string describe(const std::vector<PhonemeId>& ids) {
    std::string s = "[";
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i) s += ", ";
        s += std::to_string(ids[i]);
    }
    return s + "]";
}

}  // namespace

TEST(InlinePhonemeContract, FixtureHasCases) {
    EXPECT_EQ(cases()["schema_version"].get<int>(), 1);
    EXPECT_FALSE(cases()["parse_cases"].empty());
    EXPECT_FALSE(cases()["token_cases"].empty());
}

TEST(InlinePhonemeContract, ParseCases) {
    for (const auto& c : cases()["parse_cases"]) {
        const std::string name = c["name"];
        const auto segments = piper::parsePhonemeNotation(c["input"].get<std::string>());
        const auto& expected = c["segments"];
        ASSERT_EQ(segments.size(), expected.size()) << name;
        for (std::size_t i = 0; i < segments.size(); ++i) {
            EXPECT_EQ(segments[i].isPhonemes, expected[i]["phonemes"].get<bool>())
                << name << " segment " << i;
            EXPECT_EQ(segments[i].text, expected[i]["text"].get<std::string>())
                << name << " segment " << i;
        }
    }
}

TEST(InlinePhonemeContract, RawCases) {
    ASSERT_FALSE(cases()["raw_cases"].empty());
    for (const auto& c : cases()["raw_cases"]) {
        const std::string name = c["name"];
        const std::string layout = c["layout"];
        const std::string mapName = cases()["layouts"][layout]["map"];
        const PhonemeIdMap idMap = idMapNamed(mapName);
        const bool multilingual = layout == "multilingual";

        const auto phonemes = piper::parseRawPhonemeLine(
            c["phonemes"].get<std::string>(),
            multilingual ? piper::PHONEME_TYPE_MULTILINGUAL : piper::PHONEME_TYPE_OPENJTALK,
            &idMap);

        // phonemeIdConfigFor() (piper.hpp, which needs onnxruntime): the
        // multilingual layout adds BOS, PAD and EOS; openjtalk adds nothing.
        piper::PhonemeIdConfig idConfig;
        idConfig.phonemeIdMap = std::make_shared<PhonemeIdMap>(idMap);
        idConfig.interspersePad = multilingual;
        idConfig.addBos = multilingual;
        idConfig.addEos = multilingual;
        std::vector<PhonemeId> ids;
        std::map<Phoneme, std::size_t> missing;
        piper::phonemes_to_ids(phonemes, idConfig, ids, missing);

        const auto expected = c["ids"].get<std::vector<PhonemeId>>();
        EXPECT_EQ(ids, expected) << name << ": got " << describe(ids) << ", want "
                                 << describe(expected);
    }
}

TEST(InlinePhonemeContract, TokenCases) {
    std::map<std::string, PhonemeIdMap> maps;
    for (const auto& c : cases()["token_cases"]) {
        const std::string name = c["name"];
        const std::string mapName = c["map"];
        if (!maps.count(mapName)) maps[mapName] = idMapNamed(mapName);
        const PhonemeIdMap& idMap = maps[mapName];

        const auto phonemes = piper::parsePhonemeString(c["phonemes"].get<std::string>(),
                                                        phonemeTypeFor(mapName), &idMap);

        // The production ID writer, without BOS, EOS or PAD.
        piper::PhonemeIdConfig idConfig;
        idConfig.phonemeIdMap = std::make_shared<PhonemeIdMap>(idMap);
        idConfig.addBos = false;
        idConfig.addEos = false;
        idConfig.interspersePad = false;
        std::vector<PhonemeId> ids;
        std::map<Phoneme, std::size_t> missing;
        piper::phonemes_to_ids(phonemes, idConfig, ids, missing);

        const auto expected = c["ids"].get<std::vector<PhonemeId>>();
        EXPECT_EQ(ids, expected) << name << ": got " << describe(ids) << ", want "
                                 << describe(expected);
    }
}
