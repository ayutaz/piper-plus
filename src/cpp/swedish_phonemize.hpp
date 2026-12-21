#ifndef SWEDISH_PHONEMIZE_HPP
#define SWEDISH_PHONEMIZE_HPP

#include <string>
#include <vector>

#include "phoneme_parser.hpp" // Phoneme = char32_t

namespace piper {

// Phonemize Swedish text using rule-based G2P.
// Output is a vector of sentences, each sentence a vector of Phoneme (char32_t)
// codepoints.  Multi-codepoint IPA symbols are mapped to PUA codepoints so that
// every phoneme is a single char32_t.
//
// `prosody` (optional) receives one A1/A2/A3 row per phoneme, as swedish.py
// phonemize_swedish_with_prosody: a1 = 0; a2 = 2 for a primary stress marker
// (1 for a secondary one), 0 for every other phoneme; a3 = the word's
// phonemes without stress markers; punctuation and the word-boundary space
// are [0, 0, 0].
void phonemize_swedish(const std::string& text, std::vector<std::vector<Phoneme>>& phonemes,
                       std::vector<std::vector<ProsodyFeature>>* prosody = nullptr);

} // namespace piper

#endif // SWEDISH_PHONEMIZE_HPP
