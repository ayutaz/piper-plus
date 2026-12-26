/**
 * Test: language code resolution (src/cpp/language_code.hpp), the code the
 * CLI uses for --language and the --json-input `language` / `language_id`
 * fields (Issue #1019 / #1399).
 *
 *   - The five codes of docs/spec/pt-dialect-contract.toml [language_codes]
 *     give the language id of "pt", and pt-PT / pt-pt the European dialect.
 *     Through phonemizeText each reads the BR / EU tokens of
 *     tests/fixtures/g2p/pt_dialect_parity.json (fixture tʃ / dʒ -> PUA).
 *   - A code the language_id_map lacks, and an out-of-range id, throw
 *     LanguageCodeError naming the code and the model's codes.
 *   - A model without a language_id_map: a warning and no language id.
 *
 * The CLI binary itself is run by cli_language_code_test.cmake.
 */

#include <gtest/gtest.h>

#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../json.hpp"
#include "../language_code.hpp"
#include "../phoneme_parser.hpp"
#include "../piper.hpp"

#ifndef PIPER_PLUS_SOURCE_DIR
#error "PIPER_PLUS_SOURCE_DIR must point at the repository root"
#endif

namespace {

using nlohmann::json;

// The language_id_map of the 6lang models.
piper::ModelConfig sixLangConfig() {
    piper::ModelConfig config;
    config.numLanguages = 6;
    config.languageIdMap = std::map<std::string, piper::LanguageId>{
        {"ja", 0}, {"en", 1}, {"zh", 2}, {"es", 3}, {"fr", 4}, {"pt", 5}};
    return config;
}

const std::vector<std::pair<std::string, bool>>& portugueseCodes() {
    static const std::vector<std::pair<std::string, bool>> codes = {
        {"pt", false}, {"pt-BR", false}, {"pt-br", false}, {"pt-PT", true}, {"pt-pt", true},
    };
    return codes;
}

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

std::vector<piper::Phoneme> expected(const json& tokens) {
    std::string joined;
    for (const auto& t : tokens) {
        if (!joined.empty()) joined += ' ';
        joined += t.get<std::string>();
    }
    return piper::parsePhonemeString(joined, piper::PHONEME_TYPE_MULTILINGUAL);
}

std::string errorOf(const std::string& value, const piper::ModelConfig& config) {
    try {
        piper::resolveLanguageOption(value, config);
    } catch (const piper::LanguageCodeError& e) {
        return e.what();
    }
    return "";
}

}  // namespace

TEST(LanguageCode, PortugueseCodesResolveToThePtId) {
    const auto config = sixLangConfig();
    for (const auto& [code, european] : portugueseCodes()) {
        const auto selection = piper::resolveLanguageOption(code, config);
        ASSERT_TRUE(selection.languageId.has_value()) << code;
        EXPECT_EQ(*selection.languageId, 5) << code;
        EXPECT_EQ(selection.europeanPortuguese, european) << code;
        EXPECT_TRUE(selection.warning.empty()) << code;
    }
}

TEST(LanguageCode, PlainCodesAndIdsResolve) {
    const auto config = sixLangConfig();
    EXPECT_EQ(piper::resolveLanguageOption("ja", config).languageId, 0);
    EXPECT_EQ(piper::resolveLanguageOption("fr", config).languageId, 4);
    EXPECT_EQ(piper::resolveLanguageOption("0", config).languageId, 0);
    EXPECT_EQ(piper::resolveLanguageOption("5", config).languageId, 5);
    EXPECT_FALSE(piper::resolveLanguageOption("5", config).europeanPortuguese);
}

TEST(LanguageCode, UnknownCodeIsAnErrorNamingTheCodes) {
    const auto config = sixLangConfig();
    // "" is listed for the resolver alone: its callers (the CLI --language,
    // the --json-input `language`, the C API) treat an empty code as no
    // language before resolving (rule 8, cli_language_code_test.cmake and
    // test_c_api_integration.cpp).
    for (const char* code : {"xx", "ko", "PT-pt", "pt-Pt", "pt_PT", "PT", "5a", ""}) {
        const auto err = errorOf(code, config);
        ASSERT_FALSE(err.empty()) << "'" << code << "' was accepted";
        EXPECT_NE(err.find("'" + std::string(code) + "'"), std::string::npos) << err;
        EXPECT_NE(err.find("en, es, fr, ja, pt, zh"), std::string::npos) << err;
    }
}

TEST(LanguageCode, OutOfRangeIdIsAnError) {
    const auto config = sixLangConfig();
    for (const char* id : {"6", "99", "-1", "99999999999999999999999"}) {
        EXPECT_NE(errorOf(id, config).find("out of range [0, 6)"), std::string::npos) << id;
    }
    EXPECT_THROW(piper::resolveLanguageId(6, config), piper::LanguageCodeError);
    EXPECT_THROW(piper::resolveLanguageId(-1, config), piper::LanguageCodeError);
    EXPECT_EQ(piper::resolveLanguageId(2, config).languageId, 2);
}

TEST(LanguageCode, ModelWithoutMapWarnsAndPassesNoId) {
    piper::ModelConfig config;  // single-language: no map, numLanguages 1
    for (const char* value : {"ja", "xx", "0", "3"}) {
        const auto selection = piper::resolveLanguageOption(value, config);
        EXPECT_FALSE(selection.languageId.has_value()) << value;
        EXPECT_NE(selection.warning.find("no language_id_map"), std::string::npos) << value;
        EXPECT_NE(selection.warning.find(value), std::string::npos) << selection.warning;
    }
    // The dialect is still the one the code names.
    EXPECT_TRUE(piper::resolveLanguageOption("pt-PT", config).europeanPortuguese);
}

TEST(LanguageCode, ApplyKeepsTheIdWhenThereIsNone) {
    piper::SynthesisConfig synth;
    synth.languageId = 3;
    synth.europeanPortuguese = true;
    piper::LanguageSelection none;  // map-less model
    piper::applyLanguageSelection(synth, none);
    EXPECT_EQ(synth.languageId, 3);
    EXPECT_FALSE(synth.europeanPortuguese);

    piper::applyLanguageSelection(synth, piper::resolveLanguageOption("pt-pt", sixLangConfig()));
    EXPECT_EQ(synth.languageId, 5);
    EXPECT_TRUE(synth.europeanPortuguese);
}

// The CLI path: --language <code> -> resolveLanguageOption ->
// applyLanguageSelection -> phonemizeText, on a multilingual Voice without an
// ONNX session (as the engine-less G2P handle does).
TEST(LanguageCode, PortugueseCodesPhonemizeAsTheFixture) {
    piper::Voice voice;
    voice.phonemizeConfig.phonemeType = piper::MultilingualPhonemes;
    voice.modelConfig = sixLangConfig();

    for (const auto& [code, european] : portugueseCodes()) {
        const char* dialect = european ? "eu" : "br";
        voice.synthesisConfig = piper::SynthesisConfig{};
        piper::applyLanguageSelection(voice.synthesisConfig,
                                      piper::resolveLanguageOption(code, voice.modelConfig));
        int count = 0;
        for (const auto& tc : fixture()["test_cases"]) {
            for (const auto& ex : tc["examples"]) {
                const auto word = ex["word"].get<std::string>();
                piper::PhonemizeResult result;
                piper::phonemizeText(voice, word, result);
                std::vector<piper::Phoneme> got;
                for (const auto& s : result.phonemes) got.insert(got.end(), s.begin(), s.end());
                EXPECT_EQ(got, expected(ex[dialect]))
                    << code << " (" << dialect << ") drift on "
                    << tc["phenomenon"].get<std::string>() << " / " << word;
                ++count;
            }
        }
        EXPECT_GT(count, 0) << "fixture has no examples";
    }
}

// piper_plus_set_language (C API): the options' language_id of one synthesis
// call against the language set on the engine. -1 (the default) takes the
// engine's id and dialect; an id >= 0 wins and keeps the dialect only when
// it is the id of the engine's language.
TEST(LanguageCode, SynthesisLanguageCombinesEngineAndOptions) {
    const auto config = sixLangConfig();
    const auto ptPT = piper::resolveLanguageCode("pt-PT", config);

    auto s = piper::synthesisLanguage(ptPT, -1);
    EXPECT_EQ(s.languageId, 5);
    EXPECT_TRUE(s.europeanPortuguese);

    s = piper::synthesisLanguage(ptPT, 5);  // the same language: dialect kept
    EXPECT_EQ(s.languageId, 5);
    EXPECT_TRUE(s.europeanPortuguese);

    s = piper::synthesisLanguage(ptPT, 1);  // another language: no dialect
    EXPECT_EQ(s.languageId, 1);
    EXPECT_FALSE(s.europeanPortuguese);

    // Nothing set: -1 leaves the id alone (auto-detect), an id is used as is.
    const piper::LanguageSelection unset;
    s = piper::synthesisLanguage(unset, -1);
    EXPECT_FALSE(s.languageId.has_value());
    EXPECT_FALSE(s.europeanPortuguese);
    s = piper::synthesisLanguage(unset, 5);
    EXPECT_EQ(s.languageId, 5);
    EXPECT_FALSE(s.europeanPortuguese);

    // A model without a language_id_map: the engine has the dialect only.
    const auto noMap = piper::resolveLanguageCode("pt-pt", piper::ModelConfig{});
    s = piper::synthesisLanguage(noMap, -1);
    EXPECT_FALSE(s.languageId.has_value());
    EXPECT_TRUE(s.europeanPortuguese);
    s = piper::synthesisLanguage(noMap, 0);
    EXPECT_EQ(s.languageId, 0);
    EXPECT_FALSE(s.europeanPortuguese);
    EXPECT_TRUE(s.warning.empty());
}

// The C++ entry points take one language code, not a combination such as
// "ja-en" or "ja-pt-PT": such a value is a code the map lacks, an error like
// any other unknown code (rule 9 has no combined-code entry to cover here).
TEST(LanguageCode, CombinedCodesAreNotAccepted) {
    const auto config = sixLangConfig();
    for (const char* code : {"ja-en", "ja-pt-PT", "en-pt"}) {
        EXPECT_THROW(piper::resolveLanguageOption(code, config), piper::LanguageCodeError) << code;
    }
}
