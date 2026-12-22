/**
 * Test: getQuestionType() picks the Japanese question marker (EOS) the same
 * way in every runtime.
 *
 * Cases: tests/fixtures/g2p/ja_question_marker_cases.json, read here directly.
 * Issue #204 (the markers), #1079 (closing brackets after the question mark).
 *
 * Regression focus: before #1079, a closing bracket or quote after the
 * question mark (元気ですか？」, 「元気ですか？」) made getQuestionType()
 * return "$", so a quoted question was read as a statement. Trailing
 * whitespace and the 14 closing punctuation codepoints of
 * docs/spec/text-splitter-contract.toml are now skipped first.
 *
 * Self-contained: links openjtalk_phonemize_utils.cpp, gtest and json.hpp.
 */

#include <gtest/gtest.h>

#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

#include "../json.hpp"
#include "../openjtalk_phonemize_utils.hpp"
#include "../sentence_split.hpp"
#include "../utf8_utils.hpp"

#ifndef PIPER_PLUS_SOURCE_DIR
#error "PIPER_PLUS_SOURCE_DIR must point at the repository root"
#endif

namespace {

using nlohmann::json;

const std::string kRoot = PIPER_PLUS_SOURCE_DIR;

json loadCases() {
    std::ifstream in(kRoot + "/tests/fixtures/g2p/ja_question_marker_cases.json", std::ios::binary);
    if (!in) throw std::runtime_error("cannot open ja_question_marker_cases.json");
    std::stringstream buf;
    buf << in.rdbuf();
    return json::parse(buf.str());
}

TEST(JaQuestionMarkerContract, EveryFixtureCaseMatches) {
    const json doc = loadCases();
    ASSERT_EQ(doc.at("schema_version").get<int>(), 1);
    const auto& cases = doc.at("cases");
    ASSERT_FALSE(cases.empty());

    int failed = 0;
    for (const auto& c : cases) {
        const std::string text = c.at("text").get<std::string>();
        const std::string expected = c.at("expected").get<std::string>();
        const std::string actual = piper::getQuestionType(text);
        if (actual != expected) ++failed;
        EXPECT_EQ(actual, expected) << "text: '" << text << "'";
    }
    EXPECT_EQ(failed, 0) << failed << " of " << cases.size() << " cases failed";
}

// The fixture lists the closing set it was written against; the set the
// C++ code skips (isClosingPunctuation in sentence_split.hpp) must be the same.
TEST(JaQuestionMarkerContract, ClosingPunctuationMatchesFixture) {
    const json doc = loadCases();
    std::set<char32_t> fromFixture;
    for (const auto& s : doc.at("closing_punctuation")) {
        const std::u32string cps = piper::utf8_util::utf8ToU32(s.get<std::string>());
        ASSERT_EQ(cps.size(), 1u) << "not one codepoint: " << s;
        fromFixture.insert(cps[0]);
    }
    EXPECT_EQ(fromFixture.size(), 14u);
    for (char32_t cp : fromFixture) {
        EXPECT_TRUE(piper::isClosingPunctuation(cp)) << "U+" << std::hex << (uint32_t)cp;
    }
    // Every closing codepoint the C++ code knows is in the fixture.
    int known = 0;
    for (char32_t cp = 0; cp < 0x10000; ++cp) {
        if (piper::isClosingPunctuation(cp)) {
            ++known;
            EXPECT_TRUE(fromFixture.count(cp)) << "U+" << std::hex << (uint32_t)cp;
        }
    }
    EXPECT_EQ(known, 14);
}

}  // namespace
