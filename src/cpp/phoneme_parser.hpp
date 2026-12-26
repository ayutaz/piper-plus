#ifndef PHONEME_PARSER_H_
#define PHONEME_PARSER_H_

#include <cstdint>
#include <map>
#include <regex>
#include <string>
#include <vector>

namespace piper {

// The phoneme type of a voice (config.json "phoneme_type"). Defined here, not
// in piper.hpp, so that parsePhonemeString() and every caller read the same
// numbers: piper.hpp includes this header.
enum PhonemeType { OpenJTalkPhonemes, MultilingualPhonemes };

// parsePhonemeString() takes the phoneme type as an int, and callers pass a
// voice's PhonemeType cast to int. Issue #1011: these constants used to keep
// the eSpeak-era numbering (eSpeak = 0 / Text = 1 / OpenJTalk = 2), so an
// OpenJTalk voice took the non-OpenJTalk branch. They are now the enum values.
typedef int PhonemeTypeInt;
constexpr PhonemeTypeInt PHONEME_TYPE_OPENJTALK = OpenJTalkPhonemes;
constexpr PhonemeTypeInt PHONEME_TYPE_MULTILINGUAL = MultilingualPhonemes;
static_assert(PHONEME_TYPE_OPENJTALK == 0 && PHONEME_TYPE_MULTILINGUAL == 1,
              "PhonemeType values are passed as int by the [[ ]] notation and "
              "the raw phoneme input");

typedef char32_t Phoneme;
typedef int64_t PhonemeId;
// A model's phoneme_id_map (config.json). Defined here rather than in
// phoneme_ids.hpp, which includes this header, so parsePhonemeString() can
// take one.
typedef std::map<Phoneme, std::vector<PhonemeId>> PhonemeIdMap;

// A1/A2/A3 of one phoneme, the prosody_features row of the model. Japanese
// (OpenJTalk): accent-relative position, position in the accent phrase and
// its morae. Other languages: the values of the training side's
// phonemize_with_prosody (piper_plus_g2p). Defined here, not in piper.hpp, so
// the per-language phonemizers can write it: piper.hpp includes this header.
struct ProsodyFeature {
    int a1;
    int a2;
    int a3;
};

// Structure to hold either text or phonemes
struct TextOrPhonemes {
    bool isPhonemes;
    std::string text;
    std::vector<Phoneme> phonemes;
};

// Parse text containing [[ phonemes ]] notation
// Returns a vector of TextOrPhonemes segments
std::vector<TextOrPhonemes> parsePhonemeNotation(const std::string& input);

// The codepoints of one phoneme token (rules 1-4 of parsePhonemeString
// below). A token is taken whole, so a space token (" ", the word boundary of
// the Latin-script languages) is the space symbol. This is how a token of
// piper_plus_g2p's MultilingualPhonemizer becomes the symbols the
// phoneme_id_map is keyed by (Python piper_plus_g2p.encode.pua.map_token;
// tests/fixtures/g2p/encode_training_layout.json, Issue #1066): with no idMap
// a pua.json token is its PUA symbol whether or not the model has it, as
// map_token does. An empty token gives no symbol.
std::vector<Phoneme> phonemeTokenToPhonemes(const std::string& token,
                                            const PhonemeIdMap* idMap = nullptr);

// Convert a whitespace-separated phoneme string to Phoneme codepoints.
// The same rule applies to every phoneme type (phonemeType is kept for
// compatibility), in this order:
//   1. "pau" and "_" become '_'.
//   2. A token in pua.json ("ch", "ky", "N_m", "a:", "?!", "ɔɪ", "tʃ", ...)
//      becomes its PUA codepoint. pua.json tokens are matched in any
//      language: "aɪ" / "oʊ" are the Chinese PUA, "iː" the Swedish one.
//      When idMap is given and that PUA codepoint is not in it, the token is
//      split into its codepoints instead, with a warning, so an English "iː"
//      reaches a model without the Swedish symbol as 'i' 'ː'. With no idMap
//      (nullptr) the PUA codepoint is used without a check.
//   3. A single codepoint is kept (a PUA codepoint written directly as well).
//   4. Any other token is split into its codepoints, with a warning.
std::vector<Phoneme> parsePhonemeString(const std::string& phonemeStr, PhonemeTypeInt phonemeType,
                                        const PhonemeIdMap* idMap = nullptr);

// The phonemes of one --raw-phonemes line, one utterance: what the input
// "[[ line ]]" gives (rules.raw of tests/fixtures/phoneme_input/inline_cases.json,
// Issues #1015, #1088; assembleInlineUtterance in inline_phoneme_assembly.hpp).
// openjtalk: "^ symbols... EOS", where a '^' the line starts with is not
// repeated and an EOS symbol it ends with ('$', '?', or the '?!' '?.' '?~'
// PUA symbols) is the EOS. multilingual: the symbols, without a '^' the line
// starts with and a '$' it ends with (phonemes_to_ids writes BOS, PAD and
// EOS). With idMap, a symbol the map lacks is dropped first, so a line with
// no known token is the frame alone. A blank line is no utterance: the CLI
// skips it (isBlankRawPhonemeLine).
std::vector<Phoneme> parseRawPhonemeLine(const std::string& line, PhonemeTypeInt phonemeType,
                                         const PhonemeIdMap* idMap = nullptr);

// Whether a --raw-phonemes line is empty or only Unicode white space. Such a
// line is no utterance and the CLIs skip it, as they skip a blank text line
// (rules.raw; raw_blank_lines of inline_cases.json).
bool isBlankRawPhonemeLine(const std::string& line);

// The phonemes of one [[ ]] block: parsePhonemeString(), then, when idMap is
// given and not empty, without the symbols the map lacks (each with a
// warning), as the other runtimes read a block (rules.tokens of
// inline_cases.json). The utterance's BOS and EOS are then found among the
// symbols the model has, as in the Python runtime (resolve_inline_phonemes).
std::vector<Phoneme> parseInlinePhonemeBlock(const std::string& phonemes,
                                             PhonemeTypeInt phonemeType,
                                             const PhonemeIdMap* idMap = nullptr);

// '$', '?' and the '?!' '?.' '?~' PUA symbols: the openjtalk EOS symbols.
inline bool isOpenJTalkEosSymbol(Phoneme p) {
    return p == U'$' || p == U'?' || p == 0xE016 /* ?! */ || p == 0xE017 /* ?. */ ||
           p == 0xE018 /* ?~ */;
}

} // namespace piper

#endif // PHONEME_PARSER_H_
