// Issue #1011: the phoneme type that callers hand to parsePhonemeString() must
// be the PhonemeType enum from piper.hpp, not a separate set of numbers.
//
// The production callers (the [[ ]] notation in piper.cpp's phonemizeText and
// the raw phoneme input in main.cpp) pass voice.phonemizeConfig.phonemeType
// cast to int. phoneme_parser.hpp used to keep the eSpeak-era numbering
// (eSpeak = 0, Text = 1, OpenJTalk = 2) while the enum is OpenJTalk = 0,
// Multilingual = 1, so an OpenJTalk model's "ch" / "ts" / "ky" / "N_m" reached
// the eSpeak branch and were split into one codepoint per letter instead of
// the PUA codepoint the phoneme_id_map is keyed on. test_phoneme_parser.cpp
// passes the parser's own constants, so it could not see the mismatch; these
// tests go through the enum the callers use.
//
// No model is needed: the [[ ]] segment of phonemizeText() never reaches
// OpenJTalk or ONNX Runtime.

#include <gtest/gtest.h>

#include <fstream>
#include <string>
#include <vector>

#include "../phoneme_parser.hpp"
#include "../piper.hpp"

namespace {

using piper::Phoneme;

// "k o N n i ch i w a" (こんにちは). "ch" has the PUA codepoint U+E00E
// (src/python/g2p/piper_plus_g2p/data/pua.json). A bare "N" is not in pua.json
// and stays 'N'; only the N_* variants are PUA.
const std::string kKonnichiwa = "k o N n i ch i w a";
const std::vector<Phoneme> kKonnichiwaOpenJTalk = {
    U'k', U'o', U'N', U'n', U'i', static_cast<Phoneme>(0xE00E), U'i', U'w', U'a'};

// "s a N_m p o" (さんぽ): N_m -> U+E019.
const std::string kSanpo = "s a N_m p o";
const std::vector<Phoneme> kSanpoOpenJTalk = {U's', U'a', static_cast<Phoneme>(0xE019), U'p', U'o'};

// The phonemes of a [[ ]]-only input without the utterance's frame: an
// OpenJTalk voice's phonemes carry the BOS and EOS its phonemizer writes for
// text (Issue #1015: a [[ ]]-only input used to go without them), checked
// and taken off here.
std::vector<Phoneme> withoutOpenJTalkFrame(piper::PhonemeType type,
                                           const piper::PhonemizeResult& result) {
    EXPECT_EQ(result.phonemes.size(), 1u) << "one [[ ]] segment is one sentence";
    if (result.phonemes.empty()) return {};
    std::vector<Phoneme> phonemes = result.phonemes.front();
    if (type == piper::OpenJTalkPhonemes) {
        EXPECT_GE(phonemes.size(), 2u);
        if (phonemes.size() < 2) return {};
        EXPECT_EQ(phonemes.front(), U'^');
        EXPECT_EQ(phonemes.back(), U'$');
        phonemes = std::vector<Phoneme>(phonemes.begin() + 1, phonemes.end() - 1);
    }
    return phonemes;
}

std::vector<Phoneme> phonemizeInline(piper::PhonemeType type, const std::string& phonemes) {
    piper::Voice voice;
    voice.phonemizeConfig.phonemeType = type;
    piper::PhonemizeResult result;
    piper::phonemizeText(voice, "[[ " + phonemes + " ]]", result);
    return withoutOpenJTalkFrame(type, result);
}

}  // namespace

// The parser's constants and the enum must be the same numbers. Before the fix
// PHONEME_TYPE_OPENJTALK was 2 and piper::OpenJTalkPhonemes was 0.
static_assert(piper::PHONEME_TYPE_OPENJTALK == static_cast<int>(piper::OpenJTalkPhonemes),
              "phoneme_parser OpenJTalk constant must equal piper::OpenJTalkPhonemes");
static_assert(piper::PHONEME_TYPE_MULTILINGUAL == static_cast<int>(piper::MultilingualPhonemes),
              "phoneme_parser multilingual constant must equal piper::MultilingualPhonemes");

TEST(PhonemeTypeContract, ParserConstantsMatchPhonemeTypeEnum) {
    EXPECT_EQ(static_cast<int>(piper::OpenJTalkPhonemes), piper::PHONEME_TYPE_OPENJTALK);
    EXPECT_EQ(static_cast<int>(piper::MultilingualPhonemes), piper::PHONEME_TYPE_MULTILINGUAL);
    EXPECT_NE(piper::PHONEME_TYPE_OPENJTALK, piper::PHONEME_TYPE_MULTILINGUAL);
}

// The raw phoneme input in main.cpp casts the voice's phoneme type to int.
TEST(PhonemeTypeContract, OpenJTalkEnumCastMapsMultiLetterPhonemesToPua) {
    const int openjtalk = static_cast<int>(piper::OpenJTalkPhonemes);
    EXPECT_EQ(piper::parsePhonemeString(kKonnichiwa, openjtalk), kKonnichiwaOpenJTalk);
    EXPECT_EQ(piper::parsePhonemeString(kSanpo, openjtalk), kSanpoOpenJTalk);
}

// The [[ ]] notation in phonemizeText() for an OpenJTalk voice.
TEST(PhonemeTypeContract, InlineNotationOnOpenJTalkVoiceMapsMultiLetterPhonemesToPua) {
    EXPECT_EQ(phonemizeInline(piper::OpenJTalkPhonemes, kKonnichiwa), kKonnichiwaOpenJTalk);
    EXPECT_EQ(phonemizeInline(piper::OpenJTalkPhonemes, kSanpo), kSanpoOpenJTalk);
}

// --- One rule for every phoneme type (Issue #1011) --------------------------
//
// OpenJTalk and multilingual voices read [[ ]] / raw phonemes the same way, as
// C# (RawPhonemeParser) and Rust (encode_ipa) do:
//   1. "pau" and "_" -> '_' (phonemize_openjtalk also writes pau as '_')
//   2. a token in pua.json -> its PUA codepoint (every language: the tokens
//      are unique across languages)
//   3. one codepoint -> itself (a PUA codepoint written directly as well)
//   4. any other token -> its codepoints, one by one (with a warning)
// Before the fix a multilingual voice split "ch" into 'c' 'h' and "ɔɪ" into
// 'ɔ' 'ɪ', and an OpenJTalk voice did the same for everything but pau.

namespace {

struct TokenCase {
    const char* token;
    std::vector<Phoneme> expected;
};

const std::vector<TokenCase>& tokenCases() {
    static const std::vector<TokenCase> cases = {
        {"ch", {0xE00E}},            // ja
        {"N_m", {0xE019}},           // ja
        {"a:", {0xE000}},            // ja long vowel
        {"?!", {0xE016}},            // ja question marker
        {"\u0254\u026A", {0xE062}},  // ɔɪ  en
        {"\u0153\u0303", {0xE063}},  // œ̃  fr
        {"t\u0283", {0xE054}},       // tʃ  es / pt
        {"o\u028A", {0xE02B}},       // oʊ  zh
        {"pau", {U'_'}},
        {"_", {U'_'}},
        {"N", {U'N'}},                       // not in pua.json: stays one letter
        {"\u026F", {0x026F}},                // ɯ  one non-ASCII codepoint
        {"\uE00E", {0xE00E}},                // a PUA codepoint written directly
        {"\u025C\u02D0", {0x025C, 0x02D0}},  // ɜː  not in pua.json: split
    };
    return cases;
}

void expectTokenCases(piper::PhonemeType type) {
    for (const auto& c : tokenCases()) {
        EXPECT_EQ(piper::parsePhonemeString(c.token, static_cast<int>(type)), c.expected)
            << "token '" << c.token << "', phoneme type " << static_cast<int>(type);
    }
}

}  // namespace

TEST(PhonemeTypeContract, OpenJTalkEnumCastReadsEveryTokenKind) {
    expectTokenCases(piper::OpenJTalkPhonemes);
}

TEST(PhonemeTypeContract, MultilingualEnumCastReadsEveryTokenKind) {
    expectTokenCases(piper::MultilingualPhonemes);
}

TEST(PhonemeTypeContract, MultilingualMapsMultiLetterPhonemesToPua) {
    const int multilingual = static_cast<int>(piper::MultilingualPhonemes);
    EXPECT_EQ(piper::parsePhonemeString(kKonnichiwa, multilingual), kKonnichiwaOpenJTalk);
    EXPECT_EQ(piper::parsePhonemeString(kSanpo, multilingual), kSanpoOpenJTalk);

    const std::vector<Phoneme> hello = {U'h', U'\u0259', U'l', 0xE02B};  // h ə l oʊ
    EXPECT_EQ(piper::parsePhonemeString("h \u0259 l o\u028A", multilingual), hello);
}

TEST(PhonemeTypeContract, InlineNotationOnMultilingualVoiceMapsMultiLetterPhonemesToPua) {
    EXPECT_EQ(phonemizeInline(piper::MultilingualPhonemes, kKonnichiwa), kKonnichiwaOpenJTalk);
    EXPECT_EQ(phonemizeInline(piper::MultilingualPhonemes, kSanpo), kSanpoOpenJTalk);
}

// --- The model's phoneme_id_map decides (Issue #1011) ------------------------
//
// pua.json tokens are matched in any language, so the English long vowel "iː"
// is the Swedish PUA U+E059. A model without that symbol would drop it, so the
// [[ ]] path passes the voice's phoneme_id_map and a PUA the model lacks is
// read as its characters instead.

namespace {

// A slice of a 6-language model's map: 'i', 'ː', 'a', U+E00E (ch) and U+E062
// (ɔɪ), but not U+E059 (Swedish iː).
piper::PhonemeIdMap sixLanguageLikeMap() {
    piper::PhonemeIdMap map;
    piper::PhonemeId next = 10;
    for (Phoneme p : {U'i', U'ː', U'a', U'd', Phoneme(0xE00E), Phoneme(0xE062)}) {
        map[p] = {next++};
    }
    return map;
}

std::vector<Phoneme> phonemizeInlineWithMap(piper::PhonemeType type, const piper::PhonemeIdMap& map,
                                            const std::string& phonemes) {
    piper::Voice voice;
    voice.phonemizeConfig.phonemeType = type;
    voice.phonemizeConfig.phonemeIdMap = map;
    piper::PhonemizeResult result;
    piper::phonemizeText(voice, "[[ " + phonemes + " ]]", result);
    return withoutOpenJTalkFrame(type, result);
}

}  // namespace

TEST(PhonemeTypeContract, InlineNotationSplitsPuaTheModelLacks) {
    const auto map = sixLanguageLikeMap();
    // d iː ch ɔɪ
    const std::vector<Phoneme> expected = {U'd', U'i', U'ː', Phoneme(0xE00E), Phoneme(0xE062)};
    for (auto type : {piper::OpenJTalkPhonemes, piper::MultilingualPhonemes}) {
        EXPECT_EQ(phonemizeInlineWithMap(type, map, "d iː ch ɔɪ"), expected)
            << "phoneme type " << static_cast<int>(type);
    }
}

TEST(PhonemeTypeContract, ParserChecksPuaAgainstGivenMap) {
    const auto map = sixLanguageLikeMap();
    for (auto type : {piper::OpenJTalkPhonemes, piper::MultilingualPhonemes}) {
        const int t = static_cast<int>(type);
        // Not in the map: the characters.
        EXPECT_EQ(piper::parsePhonemeString("iː", t, &map), (std::vector<Phoneme>{U'i', U'ː'}));
        // In the map: the PUA.
        EXPECT_EQ(piper::parsePhonemeString("ch", t, &map),
                  (std::vector<Phoneme>{Phoneme(0xE00E)}));
        EXPECT_EQ(piper::parsePhonemeString("ɔɪ", t, &map),
                  (std::vector<Phoneme>{Phoneme(0xE062)}));
        // No map: the PUA without a check.
        EXPECT_EQ(piper::parsePhonemeString("iː", t), (std::vector<Phoneme>{Phoneme(0xE059)}));
        EXPECT_EQ(piper::parsePhonemeString("iː", t, nullptr),
                  (std::vector<Phoneme>{Phoneme(0xE059)}));
    }
}

// The repository's 6-language test model has no Swedish symbols.
TEST(PhonemeTypeContract, SixLanguageTestModelReadsEnglishLongVowelAsCharacters) {
    std::ifstream in;
    for (const char* path : {"test/models/multilingual-test-medium.onnx.json",
                             "../test/models/multilingual-test-medium.onnx.json",
                             "../../test/models/multilingual-test-medium.onnx.json",
                             "../../../test/models/multilingual-test-medium.onnx.json",
                             "../../../../test/models/multilingual-test-medium.onnx.json"}) {
        in.open(path);
        if (in) break;
        in.clear();
    }
    if (!in) {
        GTEST_SKIP() << "multilingual-test-medium.onnx.json not found";
    }
    const auto config = nlohmann::json::parse(in);
    piper::PhonemeIdMap map;
    for (const auto& [key, ids] : config["phoneme_id_map"].items()) {
        if (piper::isSingleCodepoint(key)) {
            map[piper::getCodepoint(key)] = ids.get<std::vector<piper::PhonemeId>>();
        }
    }
    ASSERT_EQ(map.count(Phoneme(0xE059)), 0u) << "the fixture gained Swedish iː";
    ASSERT_EQ(map.count(Phoneme(0xE00E)), 1u);

    const int multilingual = static_cast<int>(piper::MultilingualPhonemes);
    EXPECT_EQ(piper::parsePhonemeString("d iː ch", multilingual, &map),
              (std::vector<Phoneme>{U'd', U'i', U'ː', Phoneme(0xE00E)}));
}
