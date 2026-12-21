#ifndef KOREAN_PHONEMIZE_HPP
#define KOREAN_PHONEMIZE_HPP

#include <string>
#include <vector>

#include "phoneme_parser.hpp" // Phoneme = char32_t

namespace piper {

// Phonemize Korean text using Hangul decomposition + IPA mapping.
// Output is a vector of sentences, each sentence a vector of Phoneme (char32_t)
// codepoints.  Multi-codepoint IPA symbols are mapped to PUA codepoints so that
// every phoneme is a single char32_t.
//
// Without g2pk2 (C++ has no access to the Python G2P engine), this performs
// pure Hangul decomposition with basic liaison as the only phonological rule.
//
// `prosody` (optional) receives one A1/A2/A3 row per phoneme, as korean.py
// phonemize_korean_with_prosody: a1 = 0, a2 = 0, a3 = the Hangul syllables
// of the whitespace-delimited word (at least 1); punctuation and the
// word-boundary space are [0, 0, 0].
void phonemize_korean(const std::string& text, std::vector<std::vector<Phoneme>>& phonemes,
                      std::vector<std::vector<ProsodyFeature>>* prosody = nullptr);

} // namespace piper

#endif // KOREAN_PHONEMIZE_HPP
