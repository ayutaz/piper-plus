#ifndef SPANISH_PHONEMIZE_HPP
#define SPANISH_PHONEMIZE_HPP

#include <string>
#include <vector>

#include "phoneme_parser.hpp" // Phoneme = char32_t

namespace piper {

// Phonemize Spanish text using rule-based G2P (Latin American seseo).
// Output is a vector of sentences, each sentence a vector of Phoneme (char32_t)
// codepoints.  Multi-codepoint IPA symbols are mapped to PUA codepoints so that
// every phoneme is a single char32_t.
//
// `prosody` (optional) receives one A1/A2/A3 row per phoneme, as spanish.py
// phonemize_spanish_with_prosody: a1 = 0; a2 = 2 for the stress marker and
// the vowel right after it, else 0; a3 = the word's phonemes without the
// marker; punctuation and the word-boundary space are [0, 0, 0].
void phonemize_spanish(const std::string& text, std::vector<std::vector<Phoneme>>& phonemes,
                       std::vector<std::vector<ProsodyFeature>>* prosody = nullptr);

} // namespace piper

#endif // SPANISH_PHONEMIZE_HPP
