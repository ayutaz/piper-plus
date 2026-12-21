/**
 * Test: Portuguese BR / EU dialect parity (docs/spec/pt-dialect-contract.toml).
 *
 * Reads tests/fixtures/g2p/pt_dialect_parity.json, the tokens the canonical
 * Python PortuguesePhonemizer gives for each word under BR and EU. Every
 * runtime has the same test. The fixture spells the affricates tʃ / dʒ in IPA;
 * phonemize_portuguese holds them as one PUA codepoint, which the EU rules
 * must still treat as a consonant (estilo, altitude). The Android and Swift
 * G2P wrappers go through this code (libpiper_plus).
 */

#include <gtest/gtest.h>

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "../json.hpp"
#include "../phoneme_parser.hpp"
#include "../portuguese_phonemize.hpp"

#ifndef PIPER_PLUS_SOURCE_DIR
#error "PIPER_PLUS_SOURCE_DIR must point at the repository root"
#endif

namespace {

using nlohmann::json;

const json& fixture() {
    static const json doc = [] {
        std::ifstream in(
            std::string(PIPER_PLUS_SOURCE_DIR) + "/tests/fixtures/g2p/pt_dialect_parity.json",
            std::ios::binary);
        if (!in) throw std::runtime_error("cannot open pt_dialect_parity.json");
        std::stringstream buf;
        buf << in.rdbuf();
        return json::parse(buf.str());
    }();
    return doc;
}

// The fixture's IPA tokens as phonemize_portuguese emits them (tʃ -> PUA).
std::vector<piper::Phoneme> expected(const json& tokens) {
    std::string joined;
    for (const auto& t : tokens) {
        if (!joined.empty()) joined += ' ';
        joined += t.get<std::string>();
    }
    return piper::parsePhonemeString(joined, piper::PHONEME_TYPE_MULTILINGUAL);
}

std::vector<piper::Phoneme> flatten(const std::vector<std::vector<piper::Phoneme>>& sentences) {
    std::vector<piper::Phoneme> out;
    for (const auto& s : sentences) out.insert(out.end(), s.begin(), s.end());
    return out;
}

void checkDialect(const char* dialect,
                  void (*phonemize)(const std::string&,
                                    std::vector<std::vector<piper::Phoneme>>&,
                                    std::vector<std::vector<piper::ProsodyFeature>>*)) {
    int count = 0;
    for (const auto& tc : fixture()["test_cases"]) {
        const auto phenomenon = tc["phenomenon"].get<std::string>();
        for (const auto& ex : tc["examples"]) {
            const auto word = ex["word"].get<std::string>();
            std::vector<std::vector<piper::Phoneme>> sentences;
            phonemize(word, sentences, nullptr);
            EXPECT_EQ(flatten(sentences), expected(ex[dialect]))
                << dialect << " drift on " << phenomenon << " / " << word;
            ++count;
        }
    }
    EXPECT_GT(count, 0) << "fixture has no examples";
}

}  // namespace

TEST(PtDialectParity, BrazilianMatchesFixture) { checkDialect("br", piper::phonemize_portuguese); }

TEST(PtDialectParity, EuropeanMatchesFixture) {
    checkDialect("eu", piper::phonemize_european_portuguese);
}
