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
 *   * assembly_cases: assembleInlineUtterance() (what phonemizeText() joins
 *     an input with [[ ]] blocks into one utterance with) with the fixture's
 *     stub G2P (text_phonemes) in the shape the layout's real G2P returns,
 *     then phonemes_to_ids() with that layout's IDs config, give the case's
 *     IDs (Issue #1015).
 *
 *   * raw_blank_lines / raw_non_blank_lines: isBlankRawPhonemeLine(), with
 *     which main.cpp skips a blank --raw-phonemes line.
 *
 * MultilingualUserBosEos adds the same kind of input with text around the
 * block: the Python runtime's IDs (PiperVoice.phonemes_to_ids drops one
 * leading '^' and one trailing '$').
 */

#include <gtest/gtest.h>

#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../inline_phoneme_assembly.hpp"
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

// phonemeIdConfigFor() (piper.hpp, which needs onnxruntime): the
// multilingual layout adds BOS, PAD and EOS; openjtalk adds nothing.
std::vector<PhonemeId> layoutIds(const std::vector<Phoneme>& phonemes, const PhonemeIdMap& idMap,
                                 bool multilingual, Phoneme eos = U'$') {
    piper::PhonemeIdConfig idConfig;
    idConfig.phonemeIdMap = std::make_shared<PhonemeIdMap>(idMap);
    idConfig.interspersePad = multilingual;
    idConfig.addBos = multilingual;
    idConfig.addEos = multilingual;
    idConfig.eos = idMap.count(eos) > 0 ? eos : U'$';
    std::vector<PhonemeId> ids;
    std::map<Phoneme, std::size_t> missing;
    piper::phonemes_to_ids(phonemes, idConfig, ids, missing);
    return ids;
}

// A prosody row; the stub G2P gives every text phoneme {1, 2, 3}.
struct Row {
    int a1;
    int a2;
    int a3;
};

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

namespace {

// The fixture's stub G2P in the shape the layout's real G2P returns:
// openjtalk "^ tokens... EOS" (phonemize_openjtalk), multilingual the tokens
// with the EOS on the side (phonemizeText's multilingual branch).
std::vector<piper::G2PSentence<Row>> stubG2P(const std::string& layout, const std::string& text,
                                             const PhonemeIdMap& idMap) {
    std::string key = text;
    key.erase(0, key.find_first_not_of(' '));
    key.erase(key.find_last_not_of(' ') + 1);
    const auto& entry = cases()["text_phonemes"][layout];
    if (!entry.contains(key)) {
        ADD_FAILURE() << "no stub G2P for '" << key << "' in layout " << layout;
        return {};
    }
    piper::G2PSentence<Row> sentence;
    sentence.hasRows = true;
    std::vector<Phoneme> tokens;
    for (const auto& token : entry[key]["tokens"]) {
        const auto cps = codepoints(token.get<std::string>());
        EXPECT_EQ(cps.size(), 1u) << token;
        EXPECT_GT(idMap.count(cps.front()), 0u) << token;
        tokens.push_back(cps.front());
    }
    const Phoneme eos = codepoints(entry[key]["eos"].get<std::string>()).front();
    if (layout == "openjtalk") {
        sentence.phonemes.push_back(U'^');
        sentence.rows.push_back({0, 0, 0});
    }
    for (Phoneme p : tokens) {
        sentence.phonemes.push_back(p);
        sentence.rows.push_back({1, 2, 3});
    }
    if (layout == "openjtalk") {
        sentence.phonemes.push_back(eos);
        sentence.rows.push_back({0, 0, 0});
    } else {
        sentence.eos = eos;
    }
    return {sentence};
}

piper::InlineUtterance<Row> assemble(const std::string& layout, const std::string& input,
                                     const PhonemeIdMap& idMap) {
    return piper::assembleInlineUtterance<Row>(
        piper::parsePhonemeNotation(input), phonemeTypeFor(cases()["layouts"][layout]["map"]),
        &idMap, [&](const std::string& text) { return stubG2P(layout, text, idMap); });
}

}  // namespace

TEST(InlinePhonemeContract, AssemblyCases) {
    ASSERT_FALSE(cases()["assembly_cases"].empty());
    for (const auto& c : cases()["assembly_cases"]) {
        const std::string name = c["name"];
        const std::string layout = c["layout"];
        const PhonemeIdMap idMap = idMapNamed(cases()["layouts"][layout]["map"]);
        const auto utterance = assemble(layout, c["input"].get<std::string>(), idMap);
        const auto ids =
            layoutIds(utterance.phonemes, idMap, layout == "multilingual", utterance.eos);
        const auto expected = c["ids"].get<std::vector<PhonemeId>>();
        EXPECT_EQ(ids, expected) << name << ": got " << describe(ids) << ", want "
                                 << describe(expected);
    }
}

// Text phonemes keep the G2P's rows; [[ ]] phonemes, BOS and EOS get zeros.
TEST(InlinePhonemeContract, AssemblyKeepsTextProsodyRows) {
    const PhonemeIdMap ja = idMapNamed("ja");
    const auto oj = assemble("openjtalk", "ka [[ o ]] ka", ja);
    ASSERT_TRUE(oj.hasRows);
    ASSERT_EQ(oj.rows.size(), oj.phonemes.size());
    // ^ k a o k a $
    const std::vector<int> ojA1 = {0, 1, 1, 0, 1, 1, 0};
    for (std::size_t i = 0; i < oj.rows.size(); ++i) {
        EXPECT_EQ(oj.rows[i].a1, ojA1[i]) << "openjtalk row " << i;
    }

    const PhonemeIdMap ml = idMapNamed("multilingual");
    const auto mlUtt = assemble("multilingual", "[[ o ]] ka?", ml);
    ASSERT_TRUE(mlUtt.hasRows);
    ASSERT_EQ(mlUtt.rows.size(), mlUtt.phonemes.size());
    // o k a (BOS, PAD and EOS come from phonemes_to_ids)
    const std::vector<int> mlA1 = {0, 1, 1};
    for (std::size_t i = 0; i < mlUtt.rows.size(); ++i) {
        EXPECT_EQ(mlUtt.rows[i].a1, mlA1[i]) << "multilingual row " << i;
    }
    EXPECT_EQ(mlUtt.eos, U'?');
}

// A '^' the user writes first and a '$' written last are the utterance's BOS
// and EOS in the multilingual layout too: the Python runtime
// (PiperVoice.phonemize -> phonemes_to_ids) gives these IDs.
TEST(InlinePhonemeContract, MultilingualUserBosEos) {
    const PhonemeIdMap ml = idMapNamed("multilingual");
    struct Case {
        const char* phonemes;
        std::vector<PhonemeId> ids;
    };
    const std::vector<Case> cases_ = {
        {"^ o $", {1, 0, 12, 0, 2}},
        {"^ o i", {1, 0, 12, 0, 11, 0, 2}},
        {"o i $", {1, 0, 12, 0, 11, 0, 2}},
        {"^ $", {1, 0, 2}},
        // Only one of each is the frame; a '$' in the middle is a phoneme.
        {"^ ^ o", {1, 0, 1, 0, 12, 0, 2}},
        {"o $ $", {1, 0, 12, 0, 2, 0, 2}},
        {"o $ i", {1, 0, 12, 0, 2, 0, 11, 0, 2}},
        // '?' is a phoneme of the multilingual layout, followed by PAD and '$'.
        {"o ?", {1, 0, 12, 0, 3, 0, 2}},
    };
    for (const auto& c : cases_) {
        const std::string inline_ = std::string("[[ ") + c.phonemes + " ]]";
        const auto utterance = assemble("multilingual", inline_, ml);
        EXPECT_EQ(layoutIds(utterance.phonemes, ml, true, utterance.eos), c.ids)
            << "[[ " << c.phonemes << " ]]";

        const auto raw =
            piper::parseRawPhonemeLine(c.phonemes, piper::PHONEME_TYPE_MULTILINGUAL, &ml);
        EXPECT_EQ(layoutIds(raw, ml, true), c.ids) << "raw line '" << c.phonemes << "'";
    }

    // "[[ ^ o ]] ka" / "ka [[ o $ ]]": the frame of the whole utterance.
    EXPECT_EQ(layoutIds(assemble("multilingual", "[[ ^ o ]] ka", ml).phonemes, ml, true),
              (std::vector<PhonemeId>{1, 0, 12, 0, 13, 0, 10, 0, 2}));
    EXPECT_EQ(layoutIds(assemble("multilingual", "ka [[ o $ ]]", ml).phonemes, ml, true),
              (std::vector<PhonemeId>{1, 0, 13, 0, 10, 0, 12, 0, 2}));
}

// openjtalk: the Python runtime's IDs for a block with '^' / '$' / markers.
TEST(InlinePhonemeContract, OpenJTalkUserBosEos) {
    const PhonemeIdMap ja = idMapNamed("ja");
    struct Case {
        const char* input;
        std::vector<PhonemeId> ids;
    };
    const std::vector<Case> cases_ = {
        {"[[ ^ o $ ]]", {1, 11, 2}},
        {"[[ o $ i ]]", {1, 11, 2, 8, 2}},
        {"[[ ^ ]]", {1, 2}},
        {"[[ ]]", {1, 2}},
        {"[[ o ? ]]", {1, 11, 3}},
        // A symbol the model lacks is skipped before the leading '^' is looked at.
        {"[[ x ^ o ]]", {1, 11, 2}},
    };
    for (const auto& c : cases_) {
        const auto utterance = assemble("openjtalk", c.input, ja);
        EXPECT_EQ(layoutIds(utterance.phonemes, ja, false), c.ids) << c.input;
    }
}

// rules.raw: an empty or white-space-only --raw-phonemes line is no utterance
// (main.cpp skips it); a line with any other character is one.
TEST(InlinePhonemeContract, RawBlankLines) {
    ASSERT_FALSE(cases()["raw_blank_lines"].empty());
    for (const auto& c : cases()["raw_blank_lines"]) {
        EXPECT_TRUE(piper::isBlankRawPhonemeLine(c["line"].get<std::string>())) << c["name"];
    }
    ASSERT_FALSE(cases()["raw_non_blank_lines"].empty());
    for (const auto& c : cases()["raw_non_blank_lines"]) {
        EXPECT_FALSE(piper::isBlankRawPhonemeLine(c["line"].get<std::string>())) << c["name"];
    }
}
