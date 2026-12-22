// Sentence splitting, shared by src/cpp/piper.cpp and
// src/cpp/tests/test_split_sentences.cpp.
//
// `isPunctCodepoint`, `calculateDynamicChunkSize` and `isClosingPunctuation`
// were `static` in piper.cpp -- internal linkage, so no test could reach them
// -- and `splitTextToSentences` was reachable in principle but only from a
// translation unit that links onnxruntime. test_split_sentences.cpp therefore
// carried hand-written copies of all four and said so:
//
//     // These tests mirror the algorithm in piper.cpp but are self-contained
//     // ---- Mirror of piper.cpp isPunctCodepoint ----
//     // ---- Mirror of piper.cpp calculateDynamicChunkSize ----
//     // ---- Mirror of piper.cpp isClosingPunctuation ----
//     // ---- Mirror of piper.cpp splitTextToSentences ----
//
// Its ~70 assertions ran against those copies. A mirror cannot catch drift in
// the thing it mirrors, and this one had already lost a guard: production
// rejects invalid UTF-8 up front (`utf8::is_valid`, because `toCodepoints`
// uses `utf8::unchecked` and walks off the end otherwise), and the replica
// had no such check -- so the one input that can crash the real function was
// the one the tests could not reach (issue #703).
//
// The rules are those of docs/spec/text-splitter-contract.toml and the
// Python canonical piper_plus.text_splitter, the same for every model and
// language (Issue #1079). Until then this header had three punctuation sets
// picked from the PhonemeType (`SentenceSplitMode`): OpenJTalk models did not
// split on the ASCII . ! ?, U+2026 (…) and 、 were taken into a run of
// terminators, and a chunk that outgrew a length computed from the text's
// punctuation density was cut at …, 、 or , ; : -- a long-sentence split the
// streaming contract rules out ([buffering].long_sentence_split = false).
// Only the seven terminators end a sentence now, and a sentence is never cut
// for its length; isPunctCodepoint and calculateDynamicChunkSize, which
// measured that length, are gone.
//
// Warnings are delivered through a callback rather than spdlog so this header
// stays dependency-free; piper.cpp passes a lambda that calls spdlog::warn.
//
// Depends only on utf8_utils.hpp / utf8.h and the standard library, so the
// test links neither onnxruntime nor spdlog.

#ifndef PIPER_PLUS_SENTENCE_SPLIT_HPP
#define PIPER_PLUS_SENTENCE_SPLIT_HPP

#include <cstddef>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "utf8.h"
#include "utf8_utils.hpp"

namespace piper {

// Closing brackets and quotes consumed after a sentence terminator, so
// 「こんにちは。」 stays in one chunk (issue #346, matches Rust/C#).
//
// 14 codepoints: the all-runtime superset covering the 8 supported languages,
// canonically defined in docs/spec/text-splitter-contract.toml. U+0022 and
// U+0027 are ambiguous (they open as well as close) but safe here, because
// this is only consulted after a terminator has been seen.
inline bool isClosingPunctuation(char32_t c) {
  switch (c) {
    case U')':       // U+0029  Right Parenthesis
    case U']':       // U+005D  Right Square Bracket
    case U'}':       // U+007D  Right Curly Bracket
    case U'"':       // U+0022  Quotation Mark
    case U'\'':      // U+0027  Apostrophe
    case U'」':  // 」 Right Corner Bracket
    case U'』':  // 』 Right White Corner Bracket
    case U'）':  // ） Fullwidth Right Parenthesis
    case U'］':  // ］ Fullwidth Right Square Bracket
    case U'】':  // 】 Right Black Lenticular Bracket
    case U'｣':  // ｣  Halfwidth Right Corner Bracket
    case U'”':  // "  Right Double Quotation Mark
    case U'’':  // '  Right Single Quotation Mark
    case U'»':  // »  Right-Pointing Double Angle Quotation Mark
      return true;
    default:
      return false;
  }
}

// The seven sentence terminators of docs/spec/text-splitter-contract.toml
// [[sentence_terminators]]: . ! ? 。 ！ ？ ．, whatever the language of the
// text or the model (Issue #1079). 、 and … are not terminators, and nothing
// else ends a sentence.
inline bool isSentenceTerminator(char32_t c) {
    switch (c) {
        case U'.':
        case U'!':
        case U'?':
        case U'。':  // U+3002 Ideographic Full Stop
        case U'！':  // U+FF01 Fullwidth Exclamation Mark
        case U'？':  // U+FF1F Fullwidth Question Mark
        case U'．':  // U+FF0E Fullwidth Full Stop
            return true;
        default:
            return false;
    }
}

// Issue #831: g2p_en reads the full stops of these abbreviations as part of
// the text ("e.g." is "for example", "i.e." is "that is"), and the training
// data is phonemized without sentence splitting, so they do not end a
// sentence. Canonically defined as [[non_terminating_abbreviations]] in
// docs/spec/text-splitter-contract.toml.
inline constexpr const char *kNonTerminatingAbbreviations[] = {"e.g.", "i.e."};

inline bool isFullStop(char32_t c) {
  return c == U'.' || c == U'．';  // U+002E, U+FF0E
}

// ASCII 0-9 or fullwidth U+FF10-FF19.
inline bool isDigitCodepoint(char32_t c) {
  return (c >= U'0' && c <= U'9') || (c >= U'０' && c <= U'９');
}

inline bool isAsciiAlnum(char32_t c) {
  return (c >= U'0' && c <= U'9') || (c >= U'a' && c <= U'z') ||
         (c >= U'A' && c <= U'Z');
}

// Whether the full stop at cps[i] does NOT end a sentence (Issue #831, see
// docs/spec/text-splitter-contract.toml): it sits between two digits
// ("3.14"), or it is one of the full stops of a kNonTerminatingAbbreviations
// entry, matched ASCII case-insensitively, that starts the text or follows a
// character other than an ASCII letter or digit ("Note.g." does not match).
inline bool isNonTerminatingFullStop(const std::vector<char32_t> &cps,
                                     std::size_t i) {
  if (!isFullStop(cps[i])) {
    return false;
  }
  const std::size_t n = cps.size();
  if (i > 0 && i + 1 < n && isDigitCodepoint(cps[i - 1]) &&
      isDigitCodepoint(cps[i + 1])) {
    return true;
  }
  for (const char *abbr : kNonTerminatingAbbreviations) {
    const std::string abbrText(abbr);
    for (std::size_t j = 0; j < abbrText.size(); ++j) {
      // Treat cps[i] as the abbreviation's j-th character, a full stop.
      if (abbrText[j] != '.' || j > i || i - j + abbrText.size() > n) {
        continue;
      }
      const std::size_t start = i - j;
      bool matches = true;
      for (std::size_t k = 0; k < abbrText.size(); ++k) {
        char32_t c = cps[start + k];
        if (c >= U'A' && c <= U'Z') {
          c += U'a' - U'A';
        }
        if (c != static_cast<char32_t>(abbrText[k])) {
          matches = false;
          break;
        }
      }
      if (matches && (start == 0 || !isAsciiAlnum(cps[start - 1]))) {
        return true;
      }
    }
  }
  return false;
}

// The [[ ]] inline phoneme blocks of cps as [start, end) codepoint indices,
// left to right (Issue #1016). A block runs from `[[` to the first `]` after
// it when that `]` starts `]]` -- the blocks phonemizeText's [[ ]] parser
// finds. A `[[` whose first `]` is a lone `]`, or that has no `]` after it,
// is text. One left-to-right scan, so input of many `[[` stays linear.
inline std::vector<std::pair<std::size_t, std::size_t>> findInlinePhonemeBlocks(
    const std::vector<char32_t>& cps) {
    std::vector<std::pair<std::size_t, std::size_t>> blocks;
    const std::size_t n = cps.size();
    std::size_t i = 0;
    while (i + 1 < n) {
        if (cps[i] != U'[' || cps[i + 1] != U'[') {
            ++i;
            continue;
        }
        std::size_t close = i + 2;
        while (close < n && cps[close] != U']') {
            ++close;
        }
        if (close >= n) {
            break;
        }
        if (close + 1 < n && cps[close + 1] == U']') {
            blocks.emplace_back(i, close + 2);
            i = close + 2;
        } else {
            // Every `[[` before `close` would stop at the same lone `]`.
            i = close + 1;
        }
    }
    return blocks;
}

// Whitespace trimmed from both ends of a chunk: the Unicode White_Space
// characters, which Rust's str::trim removes (Python's str.strip and Go's
// strings.TrimSpace agree on all of them). docs/spec/text-splitter-contract.toml
// [whitespace]. Only the ends are trimmed; closing punctuation is never removed.
inline bool isChunkWhitespace(char32_t c) {
    switch (c) {
        case U'\t':
        case U'\n':
        case 0x000B:  // vertical tab
        case 0x000C:  // form feed
        case U'\r':
        case U' ':
        case 0x0085:  // next line
        case 0x00A0:  // no-break space
        case 0x1680:  // ogham space mark
        case 0x2028:  // line separator
        case 0x2029:  // paragraph separator
        case 0x202F:  // narrow no-break space
        case 0x205F:  // medium mathematical space
        case 0x3000:  // ideographic space
            return true;
        default:
            return c >= 0x2000 && c <= 0x200A;  // en quad .. hair space
    }
}

// Appends cps[start, end) with the whitespace at both ends removed, unless
// nothing is left: a chunk of only whitespace is not a sentence.
inline void appendTrimmedChunk(std::vector<std::string>& chunks, const std::vector<char32_t>& cps,
                               std::size_t start, std::size_t end) {
    while (start < end && isChunkWhitespace(cps[start])) {
        ++start;
    }
    while (end > start && isChunkWhitespace(cps[end - 1])) {
        --end;
    }
    if (start < end) {
        chunks.push_back(utf8_util::cpsToUtf8(cps, start, end - start));
    }
}

// Split text into sentences (docs/spec/text-splitter-contract.toml; the
// Python canonical is piper_plus.text_splitter.split_sentences). Iterates
// codepoints via utf8_utils so multibyte UTF-8 (CJK punctuation, etc.) is
// handled correctly (issue #343). A sentence ends at a terminator, with the
// terminators right after it and then the closing punctuation after that run
// ([behavior].terminator_runs, Issue #1079), and nowhere else: not at 、 or …,
// and not because it is long. Each chunk is trimmed and a chunk of only
// whitespace is dropped ([whitespace]), so "   " gives no chunk and
// "Hello.   " one.
//
// `onInvalidUtf8` is invoked, when set, before returning the input unchanged:
// toCodepoints uses utf8::unchecked and requires well-formed input, so the
// only safe response is to hand the text back as a single chunk.
inline std::vector<std::string> splitTextToSentencesIn(
    const std::string& text, const std::function<void()>& onInvalidUtf8 = nullptr) {
    if (text.empty()) {
        return {};
    }

    if (!utf8::is_valid(text.begin(), text.end())) {
        if (onInvalidUtf8) {
            onInvalidUtf8();
        }
        return {text};
    }

    using utf8_util::toCodepoints;

    const std::vector<char32_t> cps = toCodepoints(text);
    const std::size_t cpLen = cps.size();

    std::vector<std::string> chunks;
    std::size_t sentenceStart = 0;
    const auto blocks = findInlinePhonemeBlocks(cps);
    std::size_t nextBlock = 0;

    for (std::size_t i = 0; i < cpLen; ++i) {
        // Issue #1016: nothing inside a [[ ]] block is a boundary, so a block is
        // never cut in two. `i` lands on every block start: the steps below move
        // one codepoint at a time or skip terminators and closing punctuation,
        // never a `[`.
        if (nextBlock < blocks.size() && blocks[nextBlock].first == i) {
            i = blocks[nextBlock].second - 1;  // the for-loop's ++ lands past it
            ++nextBlock;
            continue;
        }

        // A full stop in "3.14" or "e.g." does not end a sentence (Issue #831):
        // no split there, and no closing punctuation is consumed after it. Only
        // the first terminator of a run needs the check -- a full stop that
        // follows a terminator has neither a digit nor a letter before it.
        if (!isSentenceTerminator(cps[i]) || isNonTerminatingFullStop(cps, i)) {
            continue;
        }

        // The terminators right after this one ("...", "?!", "！？"), then the
        // closing punctuation after that run, are one boundary.
        std::size_t end = i + 1;
        while (end < cpLen && isSentenceTerminator(cps[end])) {
            ++end;
        }
        while (end < cpLen && isClosingPunctuation(cps[end])) {
            ++end;
        }
        i = end - 1;  // the for-loop's ++ lands just past the boundary

        appendTrimmedChunk(chunks, cps, sentenceStart, end);
        sentenceStart = end;
    }

    appendTrimmedChunk(chunks, cps, sentenceStart, cpLen);

    return chunks;
}

}  // namespace piper

#endif  // PIPER_PLUS_SENTENCE_SPLIT_HPP
