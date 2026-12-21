#ifndef FRENCH_PHONEMIZE_HPP
#define FRENCH_PHONEMIZE_HPP

#include <string>
#include <vector>

#include "phoneme_parser.hpp" // Phoneme = char32_t

namespace piper {

// Phonemize French text using rule-based G2P.
// Output is a vector of sentences, each sentence a vector of Phoneme (char32_t)
// codepoints.  Multi-codepoint IPA symbols are mapped to PUA codepoints so that
// every phoneme is a single char32_t.
//
// `prosody` (optional) receives one A1/A2/A3 row per phoneme, as french.py
// phonemize_french_with_prosody: a1 = 0; a2 = 2 for the last vowel of the
// word (its liaison consonant included), else 0; a3 = the word's phonemes;
// punctuation and the word-boundary space are [0, 0, 0].
void phonemize_french(const std::string& text, std::vector<std::vector<Phoneme>>& phonemes,
                      std::vector<std::vector<ProsodyFeature>>* prosody = nullptr);

} // namespace piper

#endif // FRENCH_PHONEMIZE_HPP
