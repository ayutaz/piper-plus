// One utterance from text with [[ phonemes ]] blocks (Issue #1015).
//
// rules.assembly of tests/fixtures/phoneme_input/inline_cases.json, as the
// Python runtime applies it (piper_plus.inline_phonemes.assemble_inline_phonemes,
// PiperVoice._phonemize_inline and phonemes_to_ids) and C#
// (InlinePhonemeAssembler): text segments are phonemized as usual, a block
// adds its phonemes with no prosody, and the joined phonemes are framed once
// in the model's layout.
//
// phonemizeText() (piper.cpp) used to make every segment its own sentence, so
// an openjtalk voice got no BOS / EOS for "[[ o i ]]" (its phonemizer writes
// them for text, and phonemes_to_ids adds none), and a '^' / '$' written in a
// multilingual block came on top of the BOS / EOS phonemes_to_ids adds.
//
// Header-only and free of onnxruntime: the G2P of a text segment is passed in,
// so test_inline_phoneme_contract.cpp runs the fixture's stub G2P through the
// same code as phonemizeText().

#ifndef PIPER_PLUS_INLINE_PHONEME_ASSEMBLY_HPP
#define PIPER_PLUS_INLINE_PHONEME_ASSEMBLY_HPP

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "phoneme_parser.hpp"

namespace piper {

// One sentence as the layout's G2P returns it for a text segment.
//   openjtalk:    "^ phonemes... EOS" (phonemize_openjtalk); `eos` unused.
//   multilingual: the phonemes without BOS / EOS, the EOS in `eos`.
// `rows` holds one prosody row per phoneme when `hasRows` is set.
template <typename Row>
struct G2PSentence {
    std::vector<Phoneme> phonemes;
    std::vector<Row> rows;
    bool hasRows = false;
    Phoneme eos = U'$';
};

// The joined utterance, in the shape phonemizeText() hands textToAudio():
//   openjtalk:    "^ phonemes... EOS" (phonemes_to_ids adds no BOS / EOS);
//                 `eos` is '$'.
//   multilingual: the phonemes without BOS / EOS (phonemes_to_ids adds them,
//                 with PAD); `eos` is the EOS phonemeIdConfigFor() takes.
// `rows` is parallel to `phonemes` when `hasRows` is set; [[ ]] phonemes,
// BOS and EOS get Row{} (zeros).
template <typename Row>
struct InlineUtterance {
    std::vector<Phoneme> phonemes;
    std::vector<Row> rows;
    bool hasRows = false;
    Phoneme eos = U'$';
};

namespace inline_assembly_detail {

inline bool isBlank(const std::string& text) {
    return text.find_first_not_of(" \t\r\n\v\f") == std::string::npos;
}

}  // namespace inline_assembly_detail

// Join `segments` (parsePhonemeNotation) into one utterance.
//
// `phonemizeText(const std::string&)` returns the
// std::vector<G2PSentence<Row>> of a text segment. Its sentences are joined:
// each one's BOS is dropped, and so is its EOS (openjtalk: a trailing '$',
// '?' or '?!' '?.' '?~'; multilingual: a trailing '$', the EOS being
// `G2PSentence::eos`). The utterance ends with the EOS of the last text
// segment when it ends with text, otherwise '$'; a text EOS in the middle is
// dropped. A whitespace-only text segment adds nothing.
//
// A block's phonemes are parseInlinePhonemeBlock(). openjtalk: a block's
// leading '^' is the utterance's BOS and not repeated; a block that ends with
// an EOS symbol ends the utterance with it when no text follows, and loses it
// otherwise. multilingual: one leading '^' and one trailing '$' of the whole
// utterance are the BOS and EOS phonemes_to_ids writes, so they are dropped
// here (PiperVoice.phonemes_to_ids does the same); any other '^' / '$' / '?'
// is a phoneme.
template <typename Row, typename TextG2P>
InlineUtterance<Row> assembleInlineUtterance(const std::vector<TextOrPhonemes>& segments,
                                             PhonemeTypeInt phonemeType, const PhonemeIdMap* idMap,
                                             TextG2P&& phonemizeText) {
    const bool openjtalk = phonemeType == PHONEME_TYPE_OPENJTALK;
    auto isEos = [openjtalk](Phoneme p) { return openjtalk ? isOpenJTalkEosSymbol(p) : p == U'$'; };

    InlineUtterance<Row> out;
    std::vector<Phoneme> body;
    std::vector<Row> rows;
    Phoneme eos = U'$';
    // openjtalk: the EOS symbol the last block ended with; it ends the
    // utterance only when no text follows.
    std::optional<Phoneme> blockEos;

    for (const auto& segment : segments) {
        if (segment.isPhonemes) {
            std::vector<Phoneme> symbols =
                parseInlinePhonemeBlock(segment.text, phonemeType, idMap);
            eos = U'$';
            blockEos.reset();
            if (openjtalk) {
                if (!symbols.empty() && symbols.front() == U'^') {
                    symbols.erase(symbols.begin());
                }
                if (!symbols.empty() && isEos(symbols.back())) {
                    blockEos = symbols.back();
                    symbols.pop_back();
                }
            }
            body.insert(body.end(), symbols.begin(), symbols.end());
            rows.resize(body.size(), Row{});
            continue;
        }
        if (inline_assembly_detail::isBlank(segment.text)) {
            continue;
        }
        blockEos.reset();
        eos = U'$';
        for (const auto& sentence : phonemizeText(segment.text)) {
            std::vector<Phoneme> tokens = sentence.phonemes;
            std::vector<Row> tokenRows;
            if (sentence.hasRows) {
                out.hasRows = true;
                tokenRows = sentence.rows;
            }
            tokenRows.resize(tokens.size(), Row{});
            if (!tokens.empty() && tokens.front() == U'^') {
                tokens.erase(tokens.begin());
                tokenRows.erase(tokenRows.begin());
            }
            eos = openjtalk ? U'$' : sentence.eos;
            if (!tokens.empty() && isEos(tokens.back())) {
                eos = tokens.back();
                tokens.pop_back();
                tokenRows.pop_back();
            }
            body.insert(body.end(), tokens.begin(), tokens.end());
            rows.insert(rows.end(), tokenRows.begin(), tokenRows.end());
        }
    }

    if (openjtalk) {
        out.phonemes.reserve(body.size() + 2);
        out.phonemes.push_back(U'^');
        out.phonemes.insert(out.phonemes.end(), body.begin(), body.end());
        out.phonemes.push_back(blockEos ? *blockEos : eos);
        rows.insert(rows.begin(), Row{});
        rows.push_back(Row{});
        out.eos = U'$';
    } else {
        std::size_t begin = 0;
        std::size_t end = body.size();
        if (begin < end && body[begin] == U'^') ++begin;
        if (begin < end && body[end - 1] == U'$') --end;
        out.phonemes.assign(body.begin() + begin, body.begin() + end);
        rows = std::vector<Row>(rows.begin() + begin, rows.begin() + end);
        out.eos = eos;
    }
    if (out.hasRows) {
        out.rows = std::move(rows);
    }
    return out;
}

}  // namespace piper

#endif  // PIPER_PLUS_INLINE_PHONEME_ASSEMBLY_HPP
