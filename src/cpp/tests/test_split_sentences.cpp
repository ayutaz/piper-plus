// Unit tests for the PRODUCTION sentence splitter (src/cpp/sentence_split.hpp,
// called by piper.cpp:splitTextToSentences). Issue #343 / #346 regressions.
//
// Until issue #703 this file carried hand-written copies of all four functions
// and said so ("These tests mirror the algorithm in piper.cpp"), so every
// assertion below ran against the copy rather than against what ships. A
// mirror cannot catch drift in the thing it mirrors, and this one had already
// lost production's `utf8::is_valid` guard -- the one input that can walk
// `utf8::unchecked` off the end was the one the tests could not reach.
//
// The rules are the same for every model (Issue #1079): the splitter no
// longer takes a SentenceSplitMode, so the OpenJTalkPhonemes /
// MultilingualPhonemes / EnglishPhonemes spellings these tests passed (the
// last invented, as production could not reach the ASCII branch) are gone.
//
// The integration path is covered by test_streaming.cpp, which calls
// textToAudioStreaming() -> splitTextToSentences().

#include <gtest/gtest.h>
#include <string>
#include <vector>
#include <cstdint>
#include <functional>

#include "sentence_split.hpp"
#include "utf8_utils.hpp"

namespace {

std::vector<std::string> splitTextToSentences(const std::string& text) {
    return piper::splitTextToSentencesIn(text);
}

} // anonymous namespace

// ========================================================================
// Issue #343 core regression: Japanese text must NOT be byte-shredded
// ========================================================================

TEST(SplitSentencesTest, JapaneseBasic) {
    auto result = splitTextToSentences(u8"こんにちは。今日はいい天気ですね。ありがとう！");
    ASSERT_EQ(result.size(), 3u);
    EXPECT_EQ(result[0], u8"こんにちは。");
    EXPECT_EQ(result[1], u8"今日はいい天気ですね。");
    EXPECT_EQ(result[2], u8"ありがとう！");
}

TEST(SplitSentencesTest, JapaneseQuestionMark) {
    auto result = splitTextToSentences(u8"元気ですか？はい、元気です。");
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result[0], u8"元気ですか？");
    EXPECT_EQ(result[1], u8"はい、元気です。");
}

TEST(SplitSentencesTest, JapaneseCommaIsNotTerminator) {
    // 、 (ideographic comma) is not a sentence terminator: no split there,
    // however long the sentence (see LongSentenceIsNeverCut below).
    auto result = splitTextToSentences(u8"今日は、天気がいい。");
    ASSERT_EQ(result.size(), 1u);
    EXPECT_EQ(result[0], u8"今日は、天気がいい。");
}

// ========================================================================
// English text
// ========================================================================

TEST(SplitSentencesTest, EnglishBasic) {
    auto result = splitTextToSentences("Hello world. This is a test. Multiple sentences here!");
    ASSERT_EQ(result.size(), 3u);
    EXPECT_EQ(result[0], "Hello world.");
    EXPECT_EQ(result[1], "This is a test.");
    EXPECT_EQ(result[2], "Multiple sentences here!");
}

TEST(SplitSentencesTest, EnglishSingleSentence) {
    auto result = splitTextToSentences("Just one sentence.");
    ASSERT_EQ(result.size(), 1u);
    EXPECT_EQ(result[0], "Just one sentence.");
}

TEST(SplitSentencesTest, EnglishCommaNotTerminator) {
    // Commas are not terminators.
    auto result = splitTextToSentences("Hello, world.");
    ASSERT_EQ(result.size(), 1u);
    EXPECT_EQ(result[0], "Hello, world.");
}

// ========================================================================
// Mixed scripts
// ========================================================================

TEST(SplitSentencesTest, MultilingualJapanese) {
    auto result = splitTextToSentences(u8"こんにちは。今日はいい天気ですね。");
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result[0], u8"こんにちは。");
    EXPECT_EQ(result[1], u8"今日はいい天気ですね。");
}

TEST(SplitSentencesTest, MultilingualEnglish) {
    auto result = splitTextToSentences("Hello. World!");
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result[0], "Hello.");
    EXPECT_EQ(result[1], "World!");
}

TEST(SplitSentencesTest, MultilingualMixed) {
    auto result = splitTextToSentences(u8"こんにちは。Hello! 你好。");
    ASSERT_EQ(result.size(), 3u);
    EXPECT_EQ(result[0], u8"こんにちは。");
    EXPECT_EQ(result[1], u8"Hello!");
    EXPECT_EQ(result[2], u8"你好。");
}

// ========================================================================
// Chinese text
// ========================================================================

TEST(SplitSentencesTest, ChineseBasic) {
    auto result = splitTextToSentences(u8"你好。今天天气很好。谢谢！");
    ASSERT_EQ(result.size(), 3u);
    EXPECT_EQ(result[0], u8"你好。");
    EXPECT_EQ(result[1], u8"今天天气很好。");
    EXPECT_EQ(result[2], u8"谢谢！");
}

TEST(SplitSentencesTest, ChineseQuestionMark) {
    auto result = splitTextToSentences(u8"你好吗？我很好。");
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result[0], u8"你好吗？");
    EXPECT_EQ(result[1], u8"我很好。");
}

// ========================================================================
// Edge cases
// ========================================================================

TEST(SplitSentencesTest, EmptyText) {
    auto result = splitTextToSentences("");
    EXPECT_TRUE(result.empty());
}

TEST(SplitSentencesTest, NoPunctuation) {
    auto result = splitTextToSentences(u8"こんにちは世界");
    ASSERT_EQ(result.size(), 1u);
    EXPECT_EQ(result[0], u8"こんにちは世界");
}

TEST(SplitSentencesTest, OnlyPunctuation) {
    auto result = splitTextToSentences(u8"。！？");
    ASSERT_EQ(result.size(), 1u);
    EXPECT_EQ(result[0], u8"。！？");
}

TEST(SplitSentencesTest, ConsecutivePunctuation) {
  // Multiple terminators in a row should be consumed as one run
  auto result = splitTextToSentences(u8"本当に！？信じられない。");
  ASSERT_EQ(result.size(), 2u);
  EXPECT_EQ(result[0], u8"本当に！？");
  EXPECT_EQ(result[1], u8"信じられない。");
}

TEST(SplitSentencesTest, TrailingTextAfterPunctuation) {
    auto result = splitTextToSentences(u8"テスト。残りのテキスト");
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result[0], u8"テスト。");
    EXPECT_EQ(result[1], u8"残りのテキスト");
}

TEST(SplitSentencesTest, SingleCharacter) {
    auto result = splitTextToSentences(u8"あ");
    ASSERT_EQ(result.size(), 1u);
    EXPECT_EQ(result[0], u8"あ");
}

TEST(SplitSentencesTest, SinglePunctuation) {
    auto result = splitTextToSentences(u8"。");
    ASSERT_EQ(result.size(), 1u);
    EXPECT_EQ(result[0], u8"。");
}

// ========================================================================
// Issue #343 reproduction: the exact debug output from the bug report
// ========================================================================

TEST(SplitSentencesTest, Issue343Reproduction) {
  // This text was reported to produce 13 broken byte fragments.
  // After fix: should produce exactly 2 sentences.
  std::string text = u8"こんにちは。今日はいい天気ですね。";
  auto result = splitTextToSentences(text);

  ASSERT_EQ(result.size(), 2u)
      << "Issue #343: text must NOT be byte-shredded into fragments";
  EXPECT_EQ(result[0], u8"こんにちは。");
  EXPECT_EQ(result[1], u8"今日はいい天気ですね。");

  // Verify no fragment contains invalid UTF-8
  for (size_t i = 0; i < result.size(); ++i) {
    EXPECT_FALSE(result[i].empty())
        << "Sentence " << i << " must not be empty";
    // Each sentence should start with a valid multibyte character, not a
    // bare continuation byte (0x80-0xBF).
    unsigned char firstByte = static_cast<unsigned char>(result[i][0]);
    EXPECT_FALSE(firstByte >= 0x80 && firstByte <= 0xBF)
        << "Sentence " << i << " starts with a UTF-8 continuation byte (broken)";
  }
}

TEST(SplitSentencesTest, Issue343MultilingualReproduction) {
    // Same text, with ASCII terminators between the sentences.
    std::string text = u8"こんにちは!今日はいい天気ですね?";
    auto result = splitTextToSentences(text);

    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result[0], u8"こんにちは!");
    EXPECT_EQ(result[1], u8"今日はいい天気ですね?");
}

// ========================================================================
// Ellipsis handling
// ========================================================================

TEST(SplitSentencesTest, MultilingualEllipsis) {
    // U+2026 (…) is NOT a sentence terminator.
    auto result = splitTextToSentences(u8"そうですか…次の話題。");
    ASSERT_EQ(result.size(), 1u);
    EXPECT_EQ(result[0], u8"そうですか…次の話題。");
}

TEST(SplitSentencesTest, AsciiEllipsis) {
    auto result = splitTextToSentences("Really... I see.");
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result[0], "Really...");
    EXPECT_EQ(result[1], "I see.");
}

// ========================================================================
// No length split (Issue #1079)
// ========================================================================
// A sentence ends at a terminator and nowhere else. Until #1079 a chunk that
// outgrew a size computed from the text's punctuation density
// (calculateDynamicChunkSize, 50 / 100 / 150 codepoints for a text of 100
// codepoints or more) was cut at 、 (OpenJTalk models), … (multilingual
// models) or , ; : -- a split no other runtime makes, and one the streaming
// contract rules out (long_sentence_split = false).

TEST(SplitSentencesTest, LongSentenceIsNeverCut) {
    std::string text;
    for (int i = 0; i < 60; ++i) {
        text += u8"あい、";  // 180 codepoints, a third of them 、
    }
    text += u8"それから…" + std::string(120, 'a') + ", b; c: d" + u8"。";
    const auto result = splitTextToSentences(text);
    ASSERT_EQ(result.size(), 1u);
    EXPECT_EQ(result[0], text);
}

TEST(SplitSentencesTest, ManyShortSentencesSplitAtEveryTerminator) {
    // 52 sentences, 104 codepoints: the density no longer changes anything.
    std::string text =
        u8"あ。い。う。え。お。か。き。く。け。こ。"
        u8"さ。し。す。せ。そ。た。ち。つ。て。と。"
        u8"な。に。ぬ。ね。の。は。ひ。ふ。へ。ほ。"
        u8"ま。み。む。め。も。や。ゆ。よ。ら。り。"
        u8"る。れ。ろ。わ。を。ん。が。ぎ。ぐ。げ。"
        u8"ご。ざ。";
    const auto result = splitTextToSentences(text);
    ASSERT_EQ(result.size(), 52u);
    EXPECT_EQ(result.front(), u8"あ。");
    EXPECT_EQ(result.back(), u8"ざ。");
}

// ========================================================================
// Issue #346: CJK closing bracket consumption
// ========================================================================

TEST(SplitSentencesTest, CJKClosingBracket_BasicKakko) {
    auto result = splitTextToSentences(u8"「こんにちは。」次の文。");
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result[0], u8"「こんにちは。」");
    EXPECT_EQ(result[1], u8"次の文。");
}

TEST(SplitSentencesTest, CJKClosingBracket_DoubleCornerBracket) {
    auto result = splitTextToSentences(u8"『素晴らしい！』感動した。");
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result[0], u8"『素晴らしい！』");
    EXPECT_EQ(result[1], u8"感動した。");
}

TEST(SplitSentencesTest, CJKClosingBracket_FullwidthParen) {
    auto result = splitTextToSentences(u8"結果は（成功です。）次へ。");
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result[0], u8"結果は（成功です。）");
    EXPECT_EQ(result[1], u8"次へ。");
}

TEST(SplitSentencesTest, CJKClosingBracket_Sumitsuki) {
    auto result = splitTextToSentences(u8"【テスト。】次。");
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result[0], u8"【テスト。】");
    EXPECT_EQ(result[1], u8"次。");
}

TEST(SplitSentencesTest, CJKClosingBracket_HalfwidthKakko) {
    auto result = splitTextToSentences(u8"｢テスト。｣次。");
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result[0], u8"｢テスト。｣");
    EXPECT_EQ(result[1], u8"次。");
}

TEST(SplitSentencesTest, CJKClosingBracket_MultipleBrackets) {
    auto result = splitTextToSentences(u8"「『OK。』」次。");
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result[0], u8"「『OK。』」");
    EXPECT_EQ(result[1], u8"次。");
}

TEST(SplitSentencesTest, WesternClosingQuote) {
    auto result = splitTextToSentences("She said \"Hello.\" Then left.");
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result[0], "She said \"Hello.\"");
    EXPECT_EQ(result[1], "Then left.");
}

TEST(SplitSentencesTest, WesternClosingParen) {
    auto result = splitTextToSentences("Result (ok.) Next.");
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result[0], "Result (ok.)");
    EXPECT_EQ(result[1], "Next.");
}

TEST(SplitSentencesTest, CJKClosingBracket_NoClosingNoop) {
    auto result = splitTextToSentences(u8"テスト。次のテスト。");
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result[0], u8"テスト。");
    EXPECT_EQ(result[1], u8"次のテスト。");
}

TEST(SplitSentencesTest, CJKClosingBracket_NoTerminatorNoop) {
  // 「テスト」 -- 」 の前に文末記号がないため分割しない
  auto result = splitTextToSentences(u8"「テスト」続き。");
  ASSERT_EQ(result.size(), 1u);
  EXPECT_EQ(result[0], u8"「テスト」続き。");
}

TEST(SplitSentencesTest, CJKClosingBracket_ConsecutiveThree) {
  // 3 consecutive closing brackets: all consumed greedily
  auto result = splitTextToSentences(u8"テスト。」』）次。");
  ASSERT_EQ(result.size(), 2u);
  EXPECT_EQ(result[0], u8"テスト。」』）");
  EXPECT_EQ(result[1], u8"次。");
}

TEST(SplitSentencesTest, CJKClosingBracket_EndOfString) {
  // Text ends with closing bracket, no trailing text
  auto result = splitTextToSentences(u8"「テスト。」");
  ASSERT_EQ(result.size(), 1u);
  EXPECT_EQ(result[0], u8"「テスト。」");
}

TEST(SplitSentencesTest, CJKClosingBracket_FullwidthPeriod) {
  // U+FF0E (fullwidth full stop) as sentence terminator + closing bracket
  auto result = splitTextToSentences(u8"「テスト．」次。");
  ASSERT_EQ(result.size(), 2u);
  EXPECT_EQ(result[0], u8"「テスト．」");
  EXPECT_EQ(result[1], u8"次。");
}

TEST(SplitSentencesTest, CJKClosingBracket_OpenJTalkMode) {
    // Bracket consumed after 。 as after any terminator.
    auto result = splitTextToSentences(u8"「こんにちは。」次の文。");
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result[0], u8"「こんにちは。」");
    EXPECT_EQ(result[1], u8"次の文。");
}

// ========================================================================
// The guard the replica had lost (issue #703).
//
// toCodepoints() uses utf8::unchecked, which walks off the end of malformed
// input. Production has guarded against that since #343 by validating first
// and handing the text back as a single chunk; the hand-written copy in this
// file had no such check, so the one input that can crash the real function
// was the one these tests could not reach.
// ========================================================================

TEST(SplitSentencesTest, InvalidUtf8IsReturnedAsOneChunkNotDecoded) {
  // 0xFF is not a legal UTF-8 lead byte anywhere.
  // The literal is split so `\xFE` cannot swallow the following `d` as a third
  // hex digit (\xFEd is out of range and does not compile).
  const std::string malformed = std::string("abc.\xFF\xFE" "def.");
  const auto result = splitTextToSentences(malformed);

  ASSERT_EQ(result.size(), 1u)
      << "malformed input was decoded instead of passed through";
  EXPECT_EQ(result[0], malformed);
}

TEST(SplitSentencesTest, InvalidUtf8CallbackFiresExactlyOnce) {
  int calls = 0;
  const std::string malformed = "a\xC3.";  // truncated 2-byte sequence
  const auto result = piper::splitTextToSentencesIn(malformed, [&calls]() { ++calls; });

  EXPECT_EQ(calls, 1);
  ASSERT_EQ(result.size(), 1u);
  EXPECT_EQ(result[0], malformed);
}

TEST(SplitSentencesTest, ValidUtf8DoesNotFireTheInvalidCallback) {
  // Anti-vacuity for the two cases above: a callback that fired on every
  // input would satisfy them while telling us nothing about validation.
  int calls = 0;
  const auto result =
      piper::splitTextToSentencesIn(u8"こんにちは。ありがとう。", [&calls]() { ++calls; });

  EXPECT_EQ(calls, 0);
  EXPECT_EQ(result.size(), 2u);
}

// A missing callback must not crash: piper.cpp always passes one, but the
// adapters in this file and any future caller may not.
TEST(SplitSentencesTest, InvalidUtf8WithNoCallbackStillPassesThrough) {
  const std::string malformed = "x\xF0\x9F.";  // truncated 4-byte sequence
  const auto result = piper::splitTextToSentencesIn(malformed);

  ASSERT_EQ(result.size(), 1u);
  EXPECT_EQ(result[0], malformed);
}

// The ellipsis (U+2026) is not a terminator, and since Issue #1079 it is not
// a boundary of any kind: a long run of text before it is not cut there
// (until then a chunk past the length limit was), and it is not taken into a
// run of terminators either -- "。…" splits after 。, as in every runtime
// (split case "そうですか。…わかりました。").
TEST(SplitSentencesTest, EllipsisDoesNotCutALongChunk) {
    const std::string text = std::string(400, 'a') + u8"…" + std::string(10, 'b');
    const auto result = splitTextToSentences(text);

    ASSERT_EQ(result.size(), 1u);
    EXPECT_EQ(result[0], text);
}

TEST(SplitSentencesTest, EllipsisAfterATerminatorStartsTheNextSentence) {
    const auto result = splitTextToSentences(u8"はい。…いいえ。");
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result[0], u8"はい。");
    EXPECT_EQ(result[1], u8"…いいえ。");
}

TEST(SplitSentencesTest, MultilingualEllipsisAloneDoesNotSplit) {
    const auto result = splitTextToSentences(u8"hola…mundo");

    ASSERT_EQ(result.size(), 1u);
    EXPECT_EQ(result[0], u8"hola…mundo");
}

// ========================================================================
// Whitespace (docs/spec/text-splitter-contract.toml [whitespace])
// ========================================================================
// Each chunk is trimmed and a chunk of only whitespace is dropped, as in the
// other runtimes. Before this the space after a terminator stayed at the start
// of the next chunk, and "Hello.   " gave a second chunk "   " that streaming
// synthesized as a sentence of its own.

TEST(SplitSentencesTest, WhitespaceOnlyTextGivesNoChunk) {
    EXPECT_TRUE(splitTextToSentences("   ").empty());
    EXPECT_TRUE(splitTextToSentences(" \n\t\r\v\f ").empty());
    EXPECT_TRUE(splitTextToSentences(u8"\u3000\u00A0\u2009").empty());
}

TEST(SplitSentencesTest, TrailingWhitespaceIsNotASentence) {
    const auto result = splitTextToSentences("Hello.   ");
    ASSERT_EQ(result.size(), 1u);
    EXPECT_EQ(result[0], "Hello.");
    const auto ja = splitTextToSentences(u8"こんにちは。\u3000 ");
    ASSERT_EQ(ja.size(), 1u);
    EXPECT_EQ(ja[0], u8"こんにちは。");
}

TEST(SplitSentencesTest, LeadingAndInnerWhitespaceIsTrimmed) {
    const auto result = splitTextToSentences("  Hello.\n\n  World!  ");
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result[0], "Hello.");
    EXPECT_EQ(result[1], "World!");
}

TEST(SplitSentencesTest, TrimKeepsClosingPunctuationAndInnerSpaces) {
    const auto result = splitTextToSentences(u8" 「本当？」\u3000 He said \"Hi.\" ");
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result[0], u8"「本当？」");
    EXPECT_EQ(result[1], "He said \"Hi.\"");
}

TEST(SplitSentencesTest, WhitespaceAfterALongUnterminatedTextIsDropped) {
    // The text after the last terminator is trimmed too, however long it is.
    const std::string text = std::string(120, 'a') + ",   ";
    const auto result = splitTextToSentences(text);
    ASSERT_EQ(result.size(), 1u);
    EXPECT_EQ(result[0], std::string(120, 'a') + ",");
}
