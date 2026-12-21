#ifndef PORTUGUESE_PHONEMIZE_HPP
#define PORTUGUESE_PHONEMIZE_HPP

#include <string>
#include <vector>

#include "phoneme_parser.hpp" // Phoneme = char32_t

namespace piper {

// Phonemize Brazilian Portuguese text using rule-based G2P.
// Output is a vector of sentences, each sentence a vector of Phoneme (char32_t)
// codepoints.  Multi-codepoint IPA symbols are mapped to PUA codepoints so that
// every phoneme is a single char32_t.
//
// `prosody` (optional) receives one A1/A2/A3 row per phoneme, as
// portuguese.py phonemize_portuguese_with_prosody: a1 = 0; a2 = 2 for the
// stressed vowel, else 0; a3 = the word's phonemes; punctuation and the
// word-boundary space are [0, 0, 0].
void phonemize_portuguese(const std::string& text, std::vector<std::vector<Phoneme>>& phonemes,
                          std::vector<std::vector<ProsodyFeature>>* prosody = nullptr);

// Phonemize European Portuguese (pt-PT) text. Mirror of Python
// `_apply_eu_postprocessing`. Reuses `phonemize_portuguese` and applies the
// 5 BR↔EU contrast rewrites in-place. See
// `docs/spec/pt-dialect-contract.toml` (spec_version 2).
// The EU rewrites keep the phoneme count, so `prosody` is the BR one
// (phonemize_european_portuguese_with_prosody).
void phonemize_european_portuguese(const std::string& text,
                                   std::vector<std::vector<Phoneme>>& phonemes,
                                   std::vector<std::vector<ProsodyFeature>>* prosody = nullptr);

} // namespace piper

#endif // PORTUGUESE_PHONEMIZE_HPP
