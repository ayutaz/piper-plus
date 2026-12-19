using PiperPlus.Core.Phonemize;

namespace PiperPlus.Core.Tests;

public class TextSplitterTests
{
    // ================================================================
    // Basic splitting
    // ================================================================
    [Fact]
    public void SingleSentence_NoSplitting()
    {
        List<string> result = TextSplitter.SplitSentences("Hello world.");
        Assert.Single(result);
        Assert.Equal("Hello world.", result[0]);
    }

    [Fact]
    public void MultipleEnglishSentences()
    {
        List<string> result = TextSplitter.SplitSentences("Hello. How are you? Fine!");
        Assert.Equal(3, result.Count);
        Assert.Equal("Hello.", result[0]);
        Assert.Equal("How are you?", result[1]);
        Assert.Equal("Fine!", result[2]);
    }

    [Fact]
    public void JapaneseSentences()
    {
        List<string> result = TextSplitter.SplitSentences(
            "\u3053\u3093\u306b\u3061\u306f\u3002\u4eca\u65e5\u306f\u826f\u3044\u5929\u6c17\u3067\u3059\u306d\u3002");
        Assert.Equal(2, result.Count);
        Assert.Equal("\u3053\u3093\u306b\u3061\u306f\u3002", result[0]);
        Assert.Equal("\u4eca\u65e5\u306f\u826f\u3044\u5929\u6c17\u3067\u3059\u306d\u3002", result[1]);
    }

    [Fact]
    public void MixedLanguageSentences()
    {
        List<string> result = TextSplitter.SplitSentences(
            "\u65e5\u672c\u8a9e\u306e\u30c6\u30b9\u30c8\u3002English test! \u6df7\u5408\u30c6\u30b9\u30c8\uff1f");
        Assert.Equal(3, result.Count);
        Assert.Equal("\u65e5\u672c\u8a9e\u306e\u30c6\u30b9\u30c8\u3002", result[0]);
        Assert.Equal("English test!", result[1]);
        Assert.Equal("\u6df7\u5408\u30c6\u30b9\u30c8\uff1f", result[2]);
    }

    // ================================================================
    // Closing punctuation
    // ================================================================
    [Fact]
    public void ClosingPunctuation_JapaneseQuotes()
    {
        // 「こんにちは。」次の文。
        List<string> result = TextSplitter.SplitSentences(
            "\u300c\u3053\u3093\u306b\u3061\u306f\u3002\u300d\u6b21\u306e\u6587\u3002");
        Assert.Equal(2, result.Count);
        Assert.Equal("\u300c\u3053\u3093\u306b\u3061\u306f\u3002\u300d", result[0]);
        Assert.Equal("\u6b21\u306e\u6587\u3002", result[1]);
    }

    [Fact]
    public void ClosingPunctuation_WesternQuotes()
    {
        List<string> result = TextSplitter.SplitSentences("She said \"Hello.\" Then left.");
        Assert.Equal(2, result.Count);
        Assert.Equal("She said \"Hello.\"", result[0]);
        Assert.Equal("Then left.", result[1]);
    }

    [Fact]
    public void ClosingPunctuation_RightDoubleQuotationMark()
    {
        // U+201D right double quotation mark
        List<string> result = TextSplitter.SplitSentences("She said \u201CHello.\u201D Then left.");
        Assert.Equal(2, result.Count);
        Assert.Equal("She said \u201CHello.\u201D", result[0]);
        Assert.Equal("Then left.", result[1]);
    }

    [Fact]
    public void ClosingPunctuation_RightSingleQuotationMark()
    {
        // U+2019 right single quotation mark
        List<string> result = TextSplitter.SplitSentences("She said \u2018Hello.\u2019 Then left.");
        Assert.Equal(2, result.Count);
        Assert.Equal("She said \u2018Hello.\u2019", result[0]);
        Assert.Equal("Then left.", result[1]);
    }

    [Fact]
    public void ClosingPunctuation_RightPointingDoubleAngleQuotationMark()
    {
        // U+00BB right-pointing double angle quotation mark
        List<string> result = TextSplitter.SplitSentences("\u00ABBonjour.\u00BB Au revoir.");
        Assert.Equal(2, result.Count);
        Assert.Equal("\u00ABBonjour.\u00BB", result[0]);
        Assert.Equal("Au revoir.", result[1]);
    }

    // ================================================================
    // Edge cases: empty and whitespace
    // ================================================================
    [Fact]
    public void EmptyInput_ReturnsEmptyList()
    {
        List<string> result = TextSplitter.SplitSentences(string.Empty);
        Assert.Empty(result);
    }

    [Fact]
    public void NullInput_ReturnsEmptyList()
    {
        List<string> result = TextSplitter.SplitSentences(null!);
        Assert.Empty(result);
    }

    [Fact]
    public void WhitespaceOnly_ReturnsEmptyList()
    {
        List<string> result = TextSplitter.SplitSentences("   ");
        Assert.Empty(result);
    }

    // ================================================================
    // Edge cases: no terminator
    // ================================================================
    [Fact]
    public void NoTerminator_ReturnsSingleSentence()
    {
        List<string> result = TextSplitter.SplitSentences("This has no ending punctuation");
        Assert.Single(result);
        Assert.Equal("This has no ending punctuation", result[0]);
    }

    // ================================================================
    // Edge cases: consecutive terminators
    // ================================================================
    [Fact]
    public void ConsecutiveTerminators()
    {
        // Issue #1079: a run of terminators is one boundary, so "?!" stays
        // with "Really" instead of making a chunk of "!" alone.
        List<string> result = TextSplitter.SplitSentences("Really?! Yes.");
        Assert.Equal(new[] { "Really?!", "Yes." }, result);
    }

    [Fact]
    public void TerminatorRun_ClosingPunctuationAfterRunOnly()
    {
        // Issue #1079: the run is taken first, then the closing punctuation
        // after it. A terminator after the closing punctuation starts the
        // next chunk (docs/spec/text-splitter-contract.toml terminator_runs).
        List<string> result = TextSplitter.SplitSentences("\u672c\u5f53\uff1f\u300d\uff01");
        Assert.Equal(new[] { "\u672c\u5f53\uff1f\u300d", "\uff01" }, result);
    }

    [Fact]
    public void TerminatorRun_EndsAtWhitespace()
    {
        // Issue #1079: whitespace ends the run.
        List<string> result = TextSplitter.SplitSentences("Wait. . .");
        Assert.Equal(new[] { "Wait.", ".", "." }, result);
    }

    [Fact]
    public void TerminatorRun_AfterDecimalNumber()
    {
        // Issue #1079 / #831: "3.14" does not end a sentence; the full stop
        // after "4" does and takes the rest of the run with it.
        List<string> result = TextSplitter.SplitSentences("Pi is 3.14... Next.");
        Assert.Equal(new[] { "Pi is 3.14...", "Next." }, result);
    }

    [Fact]
    public void TerminatorRun_StopsBeforeInlinePhonemeBlock()
    {
        // Issue #1079 / #1016: a [[ ]] block right after a run is not part
        // of the boundary and is never split.
        List<string> result = TextSplitter.SplitSentences("Hi?![[ a. b ]] ok.");
        Assert.Equal(new[] { "Hi?!", "[[ a. b ]] ok." }, result);
    }

    // ================================================================
    // Edge cases: trailing spaces
    // ================================================================
    [Fact]
    public void TrailingSpaces_Trimmed()
    {
        List<string> result = TextSplitter.SplitSentences("Hello.   World.   ");
        Assert.Equal(2, result.Count);
        Assert.Equal("Hello.", result[0]);
        Assert.Equal("World.", result[1]);
    }

    [Fact]
    public void LeadingSpaces_Trimmed()
    {
        List<string> result = TextSplitter.SplitSentences("   Hello. World.");
        Assert.Equal(2, result.Count);
        Assert.Equal("Hello.", result[0]);
        Assert.Equal("World.", result[1]);
    }

    // ================================================================
    // Fullwidth punctuation
    // ================================================================
    [Fact]
    public void FullwidthPunctuation()
    {
        // すごい！本当ですか？はい。
        List<string> result = TextSplitter.SplitSentences(
            "\u3059\u3054\u3044\uff01\u672c\u5f53\u3067\u3059\u304b\uff1f\u306f\u3044\u3002");
        Assert.Equal(3, result.Count);
        Assert.Equal("\u3059\u3054\u3044\uff01", result[0]);
        Assert.Equal("\u672c\u5f53\u3067\u3059\u304b\uff1f", result[1]);
        Assert.Equal("\u306f\u3044\u3002", result[2]);
    }

    // ================================================================
    // Newline as whitespace
    // ================================================================
    [Fact]
    public void NewlineSeparator_TreatedAsWhitespace()
    {
        List<string> result = TextSplitter.SplitSentences("Hello.\nWorld.");
        Assert.Equal(2, result.Count);
        Assert.Equal("Hello.", result[0]);
        Assert.Equal("World.", result[1]);
    }

    // ================================================================
    // Single character sentence
    // ================================================================
    [Fact]
    public void SingleCharSentences()
    {
        List<string> result = TextSplitter.SplitSentences("A. B.");
        Assert.Equal(2, result.Count);
        Assert.Equal("A.", result[0]);
        Assert.Equal("B.", result[1]);
    }

    // ================================================================
    // SSML envelope preservation (text-splitter-contract.toml)
    //
    // `<speak>...</speak>` MUST be preserved as a single unit; the inner
    // sentence terminators MUST NOT trigger a split that would corrupt the
    // XML. Mirrors the Rust implementation in
    // piper-core/src/streaming.rs::split_sentences.
    // ================================================================
    [Fact]
    public void SplitSentences_PreservesSpeakEnvelope()
    {
        // `<speak>A. B.</speak>` must be yielded as a single unit; the inner
        // periods MUST NOT trigger a split that would corrupt the XML.
        List<string> result = TextSplitter.SplitSentences("<speak>A. B.</speak>");
        Assert.Single(result);
        Assert.Equal("<speak>A. B.</speak>", result[0]);
    }

    [Fact]
    public void SplitSentences_SpeakWithAttributes()
    {
        // The opening tag may carry attributes; envelope detection must
        // still succeed (we match on the `<speak` prefix, not `<speak>`).
        List<string> result = TextSplitter.SplitSentences("<speak version=\"1.0\">A. B.</speak>");
        Assert.Single(result);
        Assert.Equal("<speak version=\"1.0\">A. B.</speak>", result[0]);
    }

    [Fact]
    public void SplitSentences_SpeakWithInnerPeriods()
    {
        // Many consecutive inner periods (acronym-style) must remain intact.
        List<string> result = TextSplitter.SplitSentences("<speak>A.B.C.</speak>");
        Assert.Single(result);
        Assert.Equal("<speak>A.B.C.</speak>", result[0]);
    }

    [Fact]
    public void SplitSentences_TextAfterSpeakCloseSplitsNormally()
    {
        // Text that follows `</speak>` is treated as plain text and split
        // normally. The envelope itself counts as 1 unit.
        List<string> result = TextSplitter.SplitSentences("<speak>A.</speak> Plain. Text.");
        Assert.Equal(3, result.Count);
        Assert.Equal("<speak>A.</speak>", result[0]);
        Assert.Equal("Plain.", result[1]);
        Assert.Equal("Text.", result[2]);
    }

    [Fact]
    public void SplitSentences_UnclosedSpeakFallsBackToNormalSplit()
    {
        // An unclosed `<speak>` tag is treated as plain text and split
        // normally on sentence terminators (degenerate input — must not
        // hang, panic, or drop content).
        List<string> result = TextSplitter.SplitSentences("<speak>A. B.");
        Assert.Equal(2, result.Count);
        Assert.Equal("<speak>A.", result[0]);
        Assert.Equal("B.", result[1]);
    }
}
