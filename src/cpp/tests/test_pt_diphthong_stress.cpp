/**
 * Test: stress (A2) placement on Portuguese diphthongs and hiatuses.
 *
 * Mirror of src/python/g2p/tests/test_portuguese_diphthong_stress.py: the same
 * words, phonemes and stress indices. The expected values come from
 * Portuguese syllabification and stress rules, not from an implementation:
 *
 * - A falling diphthong (vowel + unstressed i/u, and the nasal ãe/ão/õe) is
 *   one syllable whose nucleus is the first vowel, so A2 = 2 goes on the first
 *   vowel (mais -> m [a] i s, muito -> m [u] i t u).
 * - iu/ui are falling diphthongs too (partiu, fui); in caiu the i starts the
 *   iu diphthong and is in hiatus with the a before it.
 * - i/u stay in hiatus when accented (país, saída, ruído), before nh
 *   (rainha), before a nasal coda (ainda, ruim) and before an l/r/z coda
 *   (Raul, cair, juiz).
 * - An acute or circumflex accent marks the stress even when a later
 *   syllable carries a tilde (órgão).
 * - Rising sequences (dia) are two syllables.
 *
 * The phoneme lists also pin that moving the stress mark does not change the
 * phonemes. phonemize_portuguese is what the CLI, piper_plus_synthesize and
 * the engine C API (piper.cpp phonemizeText) use for pt / pt-BR / pt-PT.
 */

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "../phoneme_parser.hpp"
#include "../portuguese_phonemize.hpp"

namespace {

struct StressCase {
    const char* word;
    std::vector<const char*> phonemes;
    int stress;  // index of the phoneme that carries A2 = 2
};

// The IPA tokens as phonemize_portuguese emits them (tʃ / dʒ -> PUA).
std::vector<piper::Phoneme> toPhonemes(const std::vector<const char*>& tokens) {
    std::vector<piper::Phoneme> out;
    for (const char* t : tokens) {
        if (std::string(t) == " ") {
            out.push_back(U' ');
            continue;
        }
        auto parsed = piper::parsePhonemeString(t, piper::PHONEME_TYPE_MULTILINGUAL);
        out.insert(out.end(), parsed.begin(), parsed.end());
    }
    return out;
}

using PhonemizeFn = void (*)(const std::string&, std::vector<std::vector<piper::Phoneme>>&,
                             std::vector<std::vector<piper::ProsodyFeature>>*);

void phonemizeFlat(PhonemizeFn fn, const std::string& text, std::vector<piper::Phoneme>& phonemes,
                   std::vector<piper::ProsodyFeature>& prosody) {
    std::vector<std::vector<piper::Phoneme>> sentences;
    std::vector<std::vector<piper::ProsodyFeature>> rows;
    fn(text, sentences, &rows);
    ASSERT_EQ(sentences.size(), rows.size()) << text;
    for (std::size_t s = 0; s < sentences.size(); ++s) {
        ASSERT_EQ(sentences[s].size(), rows[s].size()) << text;
        phonemes.insert(phonemes.end(), sentences[s].begin(), sentences[s].end());
        prosody.insert(prosody.end(), rows[s].begin(), rows[s].end());
    }
}

std::vector<int> stressPositions(const std::vector<piper::ProsodyFeature>& prosody) {
    std::vector<int> out;
    for (std::size_t i = 0; i < prosody.size(); ++i) {
        if (prosody[i].a2 == 2) out.push_back(static_cast<int>(i));
    }
    return out;
}

void checkCases(PhonemizeFn fn, const std::vector<StressCase>& cases) {
    for (const auto& c : cases) {
        SCOPED_TRACE(c.word);
        std::vector<piper::Phoneme> phonemes;
        std::vector<piper::ProsodyFeature> prosody;
        phonemizeFlat(fn, c.word, phonemes, prosody);
        EXPECT_EQ(phonemes, toPhonemes(c.phonemes)) << c.word;
        EXPECT_EQ(stressPositions(prosody), std::vector<int>{c.stress}) << c.word;
    }
}

const std::vector<StressCase> kBrCases = {
    // falling oral diphthongs, oxytone by the default rule
    {"mais", {"m", "a", "i", "s"}, 1},
    {"pai", {"p", "a", "i"}, 1},
    {"teu", {"t", "e", "u"}, 1},
    {"meu", {"m", "e", "u"}, 1},
    {"sei", {"s", "e", "i"}, 1},
    {"foi", {"f", "o", "i"}, 1},
    {"dois", {"d", "o", "i", "s"}, 1},
    {"fui", {"f", "u", "i"}, 1},
    {"viu", {"v", "i", "u"}, 1},
    {"azuis", {"a", "z", "u", "i", "s"}, 2},
    {"quais", {"k", "w", "a", "i", "s"}, 2},
    {"cantei", {"k", "ã", "t", "e", "i"}, 3},
    {"partiu", {"p", "a", "ʁ", "tʃ", "i", "u"}, 4},
    {"falou", {"f", "a", "l", "o"}, 3},
    // falling diphthong in the penultimate (paroxytone) syllable
    {"muito", {"m", "u", "i", "t", "u"}, 1},
    {"noite", {"n", "o", "i", "tʃ", "i"}, 1},
    {"coisa", {"k", "o", "i", "z", "a"}, 1},
    {"queijo", {"k", "e", "i", "ʒ", "u"}, 1},
    {"praia", {"p", "ʁ", "a", "i", "a"}, 2},
    {"saia", {"s", "a", "i", "a"}, 1},
    {"ideia", {"i", "d", "e", "i", "a"}, 2},
    {"Europa", {"e", "u", "ɾ", "o", "p", "a"}, 3},
    // accented first vowel of a falling diphthong
    {"céu", {"s", "ɛ", "u"}, 1},
    {"chapéu", {"ʃ", "a", "p", "ɛ", "u"}, 3},
    {"herói", {"e", "ɾ", "ɔ", "i"}, 2},
    // nasal diphthongs
    {"mãe", {"m", "ã", "i"}, 1},
    {"pão", {"p", "ã", "u"}, 1},
    {"põe", {"p", "õ", "i"}, 1},
    {"órgão", {"ɔ", "ʁ", "ɡ", "ã", "u"}, 0},
    // hiatus: accented i/u
    {"país", {"p", "a", "i", "s"}, 2},
    {"saída", {"s", "a", "i", "d", "a"}, 2},
    {"ruído", {"ʁ", "u", "i", "d", "u"}, 2},
    // hiatus without an accent mark
    {"caiu", {"k", "a", "i", "u"}, 2},
    {"rainha", {"ʁ", "a", "i", "ɲ", "a"}, 2},
    {"ainda", {"a", "ĩ", "d", "a"}, 1},
    {"ruim", {"ʁ", "u", "ĩ"}, 2},
    {"Raul", {"ʁ", "a", "u", "w"}, 2},
    {"cair", {"k", "a", "i", "ʁ"}, 2},
    {"juiz", {"ʒ", "u", "i", "z"}, 2},
    // rising sequence: two syllables
    {"dia", {"dʒ", "i", "a"}, 1},
};

const std::vector<StressCase> kEuCases = {
    {"mais", {"m", "a", "i", "ʃ"}, 1},
    {"teu", {"t", "e", "u"}, 1},
    {"noite", {"n", "o", "i", "t", "ɨ"}, 1},
    {"cantei", {"k", "ã", "t", "e", "i"}, 3},
    {"pão", {"p", "ã", "u"}, 1},
    {"país", {"p", "a", "i", "ʃ"}, 2},
};

}  // namespace

TEST(PtDiphthongStress, BrazilianStressOnSyllableNucleus) {
    checkCases(piper::phonemize_portuguese, kBrCases);
}

TEST(PtDiphthongStress, EuropeanStressOnSyllableNucleus) {
    checkCases(piper::phonemize_european_portuguese, kEuCases);
}

TEST(PtDiphthongStress, StressPerWordInPhrase) {
    std::vector<piper::Phoneme> phonemes;
    std::vector<piper::ProsodyFeature> prosody;
    phonemizeFlat(piper::phonemize_portuguese, "Meu pai, mais muito.", phonemes, prosody);
    EXPECT_EQ(phonemes, toPhonemes({"m", "e", "u", " ", "p", "a", "i", ",", " ", "m",
                                    "a", "i", "s", " ", "m", "u", "i", "t", "u", "."}));
    EXPECT_EQ(stressPositions(prosody), (std::vector<int>{1, 5, 10, 15}));
}
