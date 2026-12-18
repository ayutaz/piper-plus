// The sentence loop of --text --streaming (Issue #1017 / #1126).
//
// In its own file, not in Program.cs, so PiperPlus.Cli.Tests can count its
// G2P and inference calls (Program.cs cannot be source-linked: its Main would
// collide with the test host's entry point).

using System;
using System.Collections.Generic;
using PiperPlus.Core.Inference;
using PiperPlus.Core.Phonemize;

namespace PiperPlus.Cli;

/// <summary>
/// Builds the per-sentence stream that <c>--text --streaming</c> writes to
/// stdout, on top of <see cref="SentenceStreamSynthesizer"/>.
/// </summary>
internal static class TextStreaming
{
    /// <summary>
    /// The sentences <c>--streaming</c> synthesizes: those of
    /// <see cref="TextSplitter.SplitSentences"/> when there are two or more,
    /// otherwise <paramref name="text"/> itself as the one sentence (untrimmed,
    /// so its audio is that of the non-streaming path).
    /// </summary>
    /// <param name="text">The --text input, custom dictionary already applied.</param>
    /// <returns>The sentences to synthesize, in order.</returns>
    internal static IReadOnlyList<string> SplitForStreaming(string text)
    {
        List<string> sentences = TextSplitter.SplitSentences(text);
        return sentences.Count > 1 ? sentences : [text];
    }

    /// <summary>
    /// Synthesize <paramref name="text"/> sentence by sentence. G2P runs for
    /// every sentence up front (in parallel, issue #383); inference runs once
    /// per sentence as the caller enumerates, and the whole input is never
    /// synthesized (issue #1017). A short sentence gets the Strategy C silence
    /// padding.
    /// </summary>
    /// <param name="text">The --text input, custom dictionary already applied.</param>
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
        return SentenceStreamSynthesizer.Synthesize(
            SplitForStreaming(text),
            sentence =>
            {
                (long[] ids, long[]? prosody) = encode(sentence);
                return (IsShort: IsShortText(sentence), PhonemeIds: ids, Prosody: prosody);
            },
            entry =>
            {
                short[] audio = infer(entry.PhonemeIds, entry.Prosody);
                return entry.IsShort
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
