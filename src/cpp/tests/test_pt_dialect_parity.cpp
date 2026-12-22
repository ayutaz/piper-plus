/**
 * Test: Portuguese BR / EU dialect parity (docs/spec/pt-dialect-contract.toml).
 *
 * Reads tests/fixtures/g2p/pt_dialect_parity.json, the tokens the canonical
 * Python PortuguesePhonemizer gives for each word under BR and EU. Every
 * runtime has the same test. The fixture spells the affricates tʃ / dʒ in IPA;
 * phonemize_portuguese holds them as one PUA codepoint, which the EU rules
 * must still treat as a consonant (estilo, altitude). The Android and Swift
 * G2P wrappers go through this code (libpiper_plus).
 *
 * The C API cases go through the language code: each of the five
 * [language_codes] codes passed to piper_plus_g2p_phonemize must read the
 * fixture's BR or EU tokens (Issue #1399). The engine API
 * (piper_plus_phonemize, piper_plus_language_id) has the same cases in
 * test_c_api_integration.cpp, which needs the test model.
 */

#include <gtest/gtest.h>

#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../json.hpp"
#include "../phoneme_parser.hpp"
#include "../piper_plus.h"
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
                  void (*phonemize)(const std::string&, std::vector<std::vector<piper::Phoneme>>&,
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

// The five codes of docs/spec/pt-dialect-contract.toml [language_codes] and
// the fixture key each one reads.
const std::vector<std::pair<std::string, std::string>>& languageCodes() {
    static const std::vector<std::pair<std::string, std::string>> codes = {
        {"pt", "br"}, {"pt-BR", "br"}, {"pt-br", "br"}, {"pt-PT", "eu"}, {"pt-pt", "eu"},
    };
    return codes;
}

// The fixture words through piper_plus_g2p_phonemize with `language`. The
// C API returns one codepoint per space-separated token (PUA for tʃ / dʒ).
void checkG2pLanguage(const std::string& language, const char* dialect) {
    PiperPlusG2pHandle* h = piper_plus_g2p_create(nullptr);
    ASSERT_NE(h, nullptr);
    int count = 0;
    for (const auto& tc : fixture()["test_cases"]) {
        const auto phenomenon = tc["phenomenon"].get<std::string>();
        for (const auto& ex : tc["examples"]) {
            const auto word = ex["word"].get<std::string>();
            PiperPlusPhonemeResult result{};
            ASSERT_EQ(piper_plus_g2p_phonemize(h, word.c_str(), language.c_str(), &result),
                      PIPER_PLUS_OK)
                << language << " / " << word << ": "
                << (piper_plus_get_last_error() ? piper_plus_get_last_error() : "");
            EXPECT_STREQ(result.language, "pt") << language;
            EXPECT_EQ(piper::parsePhonemeString(result.phonemes, piper::PHONEME_TYPE_MULTILINGUAL),
                      expected(ex[dialect]))
                << language << " (" << dialect << ") drift on " << phenomenon << " / " << word;
            ++count;
        }
    }
    EXPECT_GT(count, 0) << "fixture has no examples";
    piper_plus_g2p_free(h);
}

}  // namespace

TEST(PtDialectParity, G2pLanguageCodesMatchFixture) {
    for (const auto& [code, dialect] : languageCodes()) {
        SCOPED_TRACE(code);
        checkG2pLanguage(code, dialect.c_str());
    }
}

// Only the five codes of the contract: another spelling is an unknown code.
TEST(PtDialectParity, G2pRejectsOtherPortugueseSpellings) {
    PiperPlusG2pHandle* h = piper_plus_g2p_create(nullptr);
    ASSERT_NE(h, nullptr);
    for (const char* code : {"PT-pt", "pt-Pt", "pt_PT", "PT"}) {
        PiperPlusPhonemeResult result{};
        EXPECT_EQ(piper_plus_g2p_phonemize(h, "noite", code, &result), PIPER_PLUS_ERR_TEXT)
            << code;
        ASSERT_NE(piper_plus_get_last_error(), nullptr);
        EXPECT_NE(std::string(piper_plus_get_last_error()).find(code), std::string::npos)
            << piper_plus_get_last_error();
    }
    piper_plus_g2p_free(h);
}

// An EU call does not leave the handle in EU: the next bare pt is BR again.
TEST(PtDialectParity, G2pDialectDoesNotLeakAcrossCalls) {
    PiperPlusG2pHandle* h = piper_plus_g2p_create(nullptr);
    ASSERT_NE(h, nullptr);
    PiperPlusPhonemeResult result{};
    ASSERT_EQ(piper_plus_g2p_phonemize(h, "noite", "pt-PT", &result), PIPER_PLUS_OK);
    const std::string eu = result.phonemes;
    ASSERT_EQ(piper_plus_g2p_phonemize(h, "noite", "pt", &result), PIPER_PLUS_OK);
    EXPECT_NE(std::string(result.phonemes), eu);
    ASSERT_EQ(piper_plus_g2p_phonemize(h, "noite", nullptr, &result), PIPER_PLUS_OK);
    EXPECT_NE(std::string(result.phonemes), eu);
    piper_plus_g2p_free(h);
}

TEST(PtDialectParity, BrazilianMatchesFixture) { checkDialect("br", piper::phonemize_portuguese); }

TEST(PtDialectParity, EuropeanMatchesFixture) {
    checkDialect("eu", piper::phonemize_european_portuguese);
}
