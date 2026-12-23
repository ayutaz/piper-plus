// The sentence loop of --text --streaming (Issue #1017 / #1126).
//
// In its own file, not in Program.cs, so PiperPlus.Cli.Tests can count its
// G2P and inference calls (Program.cs cannot be source-linked: its Main would
// collide with the test host's entry point).

using System;
using System.Collections.Generic;
using PiperPlus.Core.Inference;
using PiperPlus.Core.Phonemize;
using PiperPlus.Core.Ssml;

namespace PiperPlus.Cli;

/// <summary>
/// Builds the per-sentence stream that <c>--text --streaming</c> writes to
/// stdout, on top of <see cref="SentenceStreamSynthesizer"/>.
/// </summary>
internal static class TextStreaming
{
    /// <summary>
    /// The sentences <c>--streaming</c> synthesizes (Issue #1089): those of
    /// <see cref="TextSplitter.SplitSentences"/>, none for whitespace-only
    /// input (no inference), and for an SSML input
    /// (<see cref="SsmlParser.IsSsml"/>) the whole input as one unit, as the
    /// non-streaming path synthesizes it.
    /// </summary>
    /// <param name="text">The --text input, custom dictionary already applied.</param>
    /// <returns>The sentences to synthesize, in order.</returns>
    internal static IReadOnlyList<string> SplitForStreaming(string text)
    {
        if (SsmlParser.IsSsml(text))
        {
            return [text];
        }

        return TextSplitter.SplitSentences(text);
    }

    /// <summary>
    /// Synthesize <paramref name="text"/> sentence by sentence. G2P runs for
    /// every sentence up front (in parallel, issue #383); inference runs once
    /// per sentence as the caller enumerates, and the whole input is never
    /// synthesized (issue #1017). Strategy C (the short-text silence padding)
    /// is decided once, on the whole <paramref name="text"/>, and applies to
    /// every chunk or to none (issue #1421), as in Python and the
    /// non-streaming path: a short sentence inside a long input is not padded,
    /// and a chunk does not depend on where its sentence stands.
    /// </summary>
    /// <param name="text">One input (utterance): the --text input or one JSONL line, custom dictionary already applied.</param>
    /// <param name="encode">G2P of one sentence: phoneme IDs and flat prosody. Called from several threads at once.</param>
    /// <param name="infer">Inference of one sentence's phoneme IDs and prosody.</param>
    /// <param name="sampleRate">Sample rate of the model, for the Strategy C padding.</param>
    /// <returns>One chunk per sentence, in order.</returns>
    internal static IEnumerable<SentenceAudio> SynthesizeSentences(
        string text,
        Func<string, (long[] PhonemeIds, long[]? Prosody)> encode,
        Func<long[], long[]?, short[]> infer,
        int sampleRate)
    {
        bool isShort = IsShortText(text);
        return SentenceStreamSynthesizer.Synthesize(
            SplitForStreaming(text),
            sentence =>
            {
                (long[] ids, long[]? prosody) = encode(sentence);
                return (PhonemeIds: ids, Prosody: prosody);
            },
            entry =>
            {
                short[] audio = infer(entry.PhonemeIds, entry.Prosody);
                return isShort
                    ? ShortTextProcessor.PadSilenceForShortText(audio, sampleRate)
                    : audio;
            });
    }

    /// <summary>
    /// Strategy C applies to <paramref name="text"/>: the same test the
    /// non-streaming --text path makes.
    /// </summary>
    /// <param name="text">Text of one utterance.</param>
    /// <returns><c>true</c> when the text gets the short-text silence padding.</returns>
    internal static bool IsShortText(string text)
    {
        string wrapped = ShortTextProcessor.WrapShortTextWithBreaks(text);
        return !ReferenceEquals(wrapped, text)
            && !string.Equals(wrapped, text, StringComparison.Ordinal);
    }
}
