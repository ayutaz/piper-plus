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
const std::vector<Phoneme> kSanpoOpenJTalk = {
    U's', U'a', static_cast<Phoneme>(0xE019), U'p', U'o'};

std::vector<Phoneme> phonemizeInline(piper::PhonemeType type, const std::string& phonemes) {
    piper::Voice voice;
    voice.phonemizeConfig.phonemeType = type;
    piper::PhonemizeResult result;
    piper::phonemizeText(voice, "[[ " + phonemes + " ]]", result);
    EXPECT_EQ(result.phonemes.size(), 1u) << "one [[ ]] segment is one sentence";
    return result.phonemes.empty() ? std::vector<Phoneme>{} : result.phonemes.front();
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
        {"ch", {0xE00E}},                // ja
        {"N_m", {0xE019}},               // ja
        {"a:", {0xE000}},                // ja long vowel
        {"?!", {0xE016}},                // ja question marker
        {"\u0254\u026A", {0xE062}},      // ɔɪ  en
        {"\u0153\u0303", {0xE063}},      // œ̃  fr
        {"t\u0283", {0xE054}},           // tʃ  es / pt
        {"o\u028A", {0xE02B}},           // oʊ  zh
        {"pau", {U'_'}},
        {"_", {U'_'}},
        {"N", {U'N'}},                   // not in pua.json: stays one letter
        {"\u026F", {0x026F}},            // ɯ  one non-ASCII codepoint
        {"\uE00E", {0xE00E}},            // a PUA codepoint written directly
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
