using System.Collections.Generic;
using System.Linq;
using PiperPlus.Core.Phonemize;
using Xunit;

namespace PiperPlus.Cli.Tests;

/// <summary>
/// --text input that mixes text and <c>[[ phonemes ]]</c> (Issue #1014).
/// A <c>[[ ]]</c> segment keeps every phoneme wherever it sits, and the
/// joined utterance has exactly one BOS and one EOS.
/// </summary>
public class InlinePhonemeAssemblerTests
{
    private const long Pad = 0;
    private const long Bos = 1;
    private const long Eos = 2;
    private const long Question = 3;
    private const long A = 10;
    private const long B = 11;
    private const long C = 12;
    private const long D = 13;
    private const long E = 14;

    private static Dictionary<string, int[]> Map() => new()
    {
        ["_"] = [0],
        ["^"] = [1],
        ["$"] = [2],
        ["?"] = [3],
        ["a"] = [10],
        ["b"] = [11],
        ["c"] = [12],
        ["d"] = [13],
        ["e"] = [14],

        // A text reading of "[[ ]]" shows up as these IDs.
        ["["] = [90],
        ["]"] = [91],
    };

    private static (long[] Ids, long[]? Prosody) Encode(string input, IPhonemizer phonemizer) =>
        InlinePhonemeAssembler.Encode(InlinePhonemeParser.Parse(input), phonemizer, Map());

    // EncodeText: one --text utterance or one --streaming sentence. A
    // streaming sentence used to go straight to the phonemizer, which read
    // the "[[ a b ]]" of the sentence as text.
    [Fact]
    public void EncodeText_SentenceWithInlinePhonemes_ReadsThemAsPhonemes()
    {
        (long[] ids, _) = InlinePhonemeAssembler.EncodeText(
            "[[ a b ]] de", new TokenBoundaryPhonemizer(), Map());

        Assert.Equal([Bos, A, B, D, E, Eos], ids);
    }

    [Fact]
    public void EncodeText_SentenceWithInlinePhonemes_MatchesEncode()
    {
        const string sentence = "de [[ a b ]] de?";
        var phonemizer = new PaddedPhonemizer();

        (long[] ids, long[]? prosody) = InlinePhonemeAssembler.EncodeText(sentence, phonemizer, Map());
        (long[] expectedIds, long[]? expectedProsody) = Encode(sentence, phonemizer);

        Assert.Equal(expectedIds, ids);
        Assert.Equal(expectedProsody, prosody);
    }

    [Fact]
    public void EncodeText_PlainSentence_IsEncodeDirect()
    {
        var phonemizer = new TokenBoundaryPhonemizer();

        (long[] ids, long[]? prosody) = InlinePhonemeAssembler.EncodeText("de?", phonemizer, Map());
        (long[] expectedIds, long[]? expectedProsody) = PhonemeEncoder.EncodeDirect(phonemizer, "de?", Map());

        Assert.Equal(expectedIds, ids);
        Assert.Equal(expectedProsody, prosody);
    }

    // Japanese-shaped phonemizer: "^" and "$" come as tokens, no PAD.
    [Fact]
    public void Inline_InTheMiddle_KeepsEveryPhoneme()
    {
        (long[] ids, _) = Encode("de [[ a b c ]] de", new TokenBoundaryPhonemizer());

        Assert.Equal([Bos, D, E, A, B, C, D, E, Eos], ids);
    }

    [Fact]
    public void Inline_AtTheStart_KeepsEveryPhonemeAndGetsBos()
    {
        (long[] ids, _) = Encode("[[ a b c ]] de", new TokenBoundaryPhonemizer());

        Assert.Equal([Bos, A, B, C, D, E, Eos], ids);
    }

    [Fact]
    public void Inline_AtTheEnd_KeepsEveryPhonemeAndGetsEos()
    {
        (long[] ids, _) = Encode("de [[ a b c ]]", new TokenBoundaryPhonemizer());

        Assert.Equal([Bos, D, E, A, B, C, Eos], ids);
    }

    [Fact]
    public void Inline_Alone_IsWrappedInBosAndEos()
    {
        (long[] ids, _) = Encode("[[ a b ]]", new TokenBoundaryPhonemizer());

        Assert.Equal([Bos, A, B, Eos], ids);
    }

    [Fact]
    public void Inline_SingleTokenBetweenText_IsKept()
    {
        // The old trim dropped both ends of a one-phoneme [[ ]], leaving nothing.
        (long[] ids, _) = Encode("de [[ a ]] de", new TokenBoundaryPhonemizer());

        Assert.Equal([Bos, D, E, A, D, E, Eos], ids);
    }

    [Fact]
    public void Text_QuestionEos_IsKeptWhenTextIsLast()
    {
        (long[] ids, _) = Encode("[[ a ]] de?", new TokenBoundaryPhonemizer());

        Assert.Equal([Bos, A, D, E, Question], ids);
    }

    [Fact]
    public void Prosody_StaysAlignedWithIds()
    {
        (long[] ids, long[]? prosody) = Encode("de [[ a b c ]] de", new TokenBoundaryPhonemizer());

        Assert.NotNull(prosody);
        Assert.Equal(ids.Length * 3, prosody!.Length);

        // Text phonemes carry the fake's prosody (a1 = 7); BOS/EOS and the
        // [[ ]] phonemes are zero.
        long[] a1 = Enumerable.Range(0, ids.Length).Select(i => prosody[i * 3]).ToArray();
        Assert.Equal([0, 7, 7, 0, 0, 0, 7, 7, 0], a1);
    }

    // Multilingual-shaped phonemizer: PostProcessIds adds BOS, PAD between
    // phonemes and an EOS that follows the last text it phonemized.
    [Fact]
    public void Padded_Inline_InTheMiddle_IsPaddedLikeText()
    {
        (long[] ids, _) = Encode("de [[ a b ]] de", new PaddedPhonemizer());

        Assert.Equal(
            [Bos, Pad, D, Pad, E, Pad, A, Pad, B, Pad, D, Pad, E, Pad, Eos],
            ids);
    }

    [Fact]
    public void Padded_Inline_AtTheStart_IsPaddedLikeText()
    {
        (long[] ids, _) = Encode("[[ a b ]] de", new PaddedPhonemizer());

        Assert.Equal([Bos, Pad, A, Pad, B, Pad, D, Pad, E, Pad, Eos], ids);
    }

    [Fact]
    public void Padded_Inline_Alone_IsFramedLikeText()
    {
        (long[] ids, _) = Encode("[[ a b ]]", new PaddedPhonemizer());

        Assert.Equal([Bos, Pad, A, Pad, B, Pad, Eos], ids);
    }

    [Fact]
    public void Padded_Inline_AtTheEnd_EndsWithPlainEos()
    {
        // The phonemizer remembers the "?" of the text before; a [[ ]] segment
        // has no question of its own, so the utterance ends in "$".
        (long[] ids, _) = Encode("de? [[ a b ]]", new PaddedPhonemizer());

        Assert.Equal([Bos, Pad, D, Pad, E, Pad, A, Pad, B, Pad, Eos], ids);
    }

    /// <summary>
    /// Like <c>JapanesePhonemizer</c>: one token per character, "^" first and
    /// "$" (or "?" after a trailing '?') last, and no ID post-processing.
    /// </summary>
    private sealed class TokenBoundaryPhonemizer : IPhonemizer
    {
        public List<string> Phonemize(string text) => PhonemizeWithProsody(text).Tokens;

        public (List<string> Tokens, List<ProsodyInfo?> Prosody) PhonemizeWithProsody(string text)
        {
            string trimmed = text.Trim();
            bool question = trimmed.EndsWith('?');
            var tokens = new List<string> { "^" };
            var prosody = new List<ProsodyInfo?> { null };
            foreach (char ch in trimmed.TrimEnd('?'))
            {
                if (ch != ' ')
                {
                    tokens.Add(ch.ToString());
                    prosody.Add(new ProsodyInfo(7, 8, 9));
                }
            }

            tokens.Add(question ? "?" : "$");
            prosody.Add(null);
            return (tokens, prosody);
        }

        public Dictionary<string, int[]>? GetPhonemeIdMap() => null;
    }

    /// <summary>
    /// Like <c>MultilingualPhonemizer</c>: one token per character, and
    /// PostProcessIds adds "^", "_" after it and after each phoneme, and an
    /// EOS chosen by the last phonemized text.
    /// </summary>
    private sealed class PaddedPhonemizer : IPhonemizer
    {
        private string _lastEos = "$";

        public List<string> Phonemize(string text) => PhonemizeWithProsody(text).Tokens;

        public (List<string> Tokens, List<ProsodyInfo?> Prosody) PhonemizeWithProsody(string text)
        {
            string trimmed = text.Trim();
            _lastEos = trimmed.EndsWith('?') ? "?" : "$";
            var tokens = trimmed.TrimEnd('?').Where(ch => ch != ' ').Select(ch => ch.ToString()).ToList();
            var prosody = tokens.Select(_ => (ProsodyInfo?)null).ToList();
            return (tokens, prosody);
        }

        public Dictionary<string, int[]>? GetPhonemeIdMap() => null;

        public (List<int> Ids, List<ProsodyInfo?> Prosody) PostProcessIds(
            List<int> phonemeIds,
            List<ProsodyInfo?> prosodyFeatures,
            Dictionary<string, int[]> phonemeIdMap)
        {
            var ids = new List<int> { phonemeIdMap["^"][0], phonemeIdMap["_"][0] };
            var prosody = new List<ProsodyInfo?> { null, null };
            for (int i = 0; i < phonemeIds.Count; i++)
            {
                ids.Add(phonemeIds[i]);
                prosody.Add(prosodyFeatures[i]);
                ids.Add(phonemeIdMap["_"][0]);
                prosody.Add(null);
            }

            ids.Add(phonemeIdMap[_lastEos][0]);
            prosody.Add(null);
            return (ids, prosody);
        }
    }
}
