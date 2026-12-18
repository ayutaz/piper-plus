using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using PiperPlus.Core.Phonemize;

namespace PiperPlus.Core.Inference;

/// <summary>
/// The audio of one sentence of a streaming synthesis.
/// </summary>
/// <param name="Index">0-based position of the sentence in the input.</param>
/// <param name="Text">The sentence the audio was synthesized from.</param>
/// <param name="Audio">Mono int16 PCM samples of the sentence.</param>
public sealed record SentenceAudio(int Index, string Text, short[] Audio);

/// <summary>
/// Sentence-level streaming synthesis: one inference and one
/// <see cref="SentenceAudio"/> per sentence, produced as the caller enumerates.
/// </summary>
/// <remarks>
/// <para>
/// The sentences come from <see cref="TextSplitter.SplitSentences"/> (see
/// <c>docs/spec/text-splitter-contract.toml</c>); the streaming contract is
/// <c>docs/spec/streaming-api-contract.toml</c>. The whole input is never
/// synthesized as one utterance, so the first chunk only waits for the first
/// sentence's inference (issue #1017).
/// </para>
/// <para>
/// G2P (<c>encode</c>) runs for every sentence before the first inference,
/// in parallel through <see cref="SentenceParallelEncoder.EncodeAll{TResult}"/>
/// (issue #383), so <c>encode</c> must be safe to call from several threads.
/// Inference (<c>synthesize</c>) runs one sentence at a time, only when the
/// caller asks for the next chunk.
/// </para>
/// <para>
/// <see cref="PiperSession.SynthesizeStream"/> and
/// <see cref="PiperSession.SynthesizeStreamAsync"/> are the entry points for a
/// loaded model; this class takes the inference as a delegate so callers can
/// add per-sentence post-processing (or tests can count the calls).
/// </para>
/// </remarks>
public static class SentenceStreamSynthesizer
{
    /// <summary>
    /// Synthesize <paramref name="sentences"/> one at a time, yielding one
    /// <see cref="SentenceAudio"/> per sentence in input order.
    /// </summary>
    /// <typeparam name="TEncoded">What <paramref name="encode"/> produces for a sentence (phoneme IDs, a <see cref="SynthesisInput"/>, ...).</typeparam>
    /// <param name="sentences">The sentences, usually from <see cref="TextSplitter.SplitSentences"/>.</param>
    /// <param name="encode">G2P for one sentence. Called for every sentence, possibly in parallel, before the first inference.</param>
    /// <param name="synthesize">Inference for one encoded sentence. Called once per sentence, on the enumerating thread, as the caller advances.</param>
    /// <returns>A lazy sequence of one chunk per sentence. An exception from <paramref name="encode"/> or <paramref name="synthesize"/> ends it.</returns>
    /// <exception cref="ArgumentNullException">An argument is <c>null</c>.</exception>
    public static IEnumerable<SentenceAudio> Synthesize<TEncoded>(
        IReadOnlyList<string> sentences,
        Func<string, TEncoded> encode,
        Func<TEncoded, short[]> synthesize)
    {
        ArgumentNullException.ThrowIfNull(sentences);
        ArgumentNullException.ThrowIfNull(encode);
        ArgumentNullException.ThrowIfNull(synthesize);
        return SynthesizeIterator(sentences, encode, synthesize);
    }

    /// <summary>
    /// Asynchronous form of <see cref="Synthesize{TEncoded}"/>. G2P and each
    /// sentence's inference run on the thread pool, one sentence at a time, so
    /// the caller's thread is not blocked while a sentence is synthesized.
    /// </summary>
    /// <typeparam name="TEncoded">What <paramref name="encode"/> produces for a sentence.</typeparam>
    /// <param name="sentences">The sentences, usually from <see cref="TextSplitter.SplitSentences"/>.</param>
    /// <param name="encode">G2P for one sentence. Called for every sentence, possibly in parallel, before the first inference.</param>
    /// <param name="synthesize">Inference for one encoded sentence. Called once per sentence as the caller advances.</param>
    /// <param name="cancellationToken">
    /// Checked at every sentence boundary: a sentence already being synthesized
    /// finishes, then the stream throws <see cref="OperationCanceledException"/>.
    /// </param>
    /// <returns>An asynchronous sequence of one chunk per sentence.</returns>
    /// <exception cref="ArgumentNullException">An argument is <c>null</c>.</exception>
    public static IAsyncEnumerable<SentenceAudio> SynthesizeAsync<TEncoded>(
        IReadOnlyList<string> sentences,
        Func<string, TEncoded> encode,
        Func<TEncoded, short[]> synthesize,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(sentences);
        ArgumentNullException.ThrowIfNull(encode);
        ArgumentNullException.ThrowIfNull(synthesize);
        return SynthesizeAsyncIterator(sentences, encode, synthesize, cancellationToken);
    }

    private static IEnumerable<SentenceAudio> SynthesizeIterator<TEncoded>(
        IReadOnlyList<string> sentences,
        Func<string, TEncoded> encode,
        Func<TEncoded, short[]> synthesize)
    {
        if (sentences.Count == 0)
        {
            yield break;
        }

        TEncoded[] encoded = SentenceParallelEncoder.EncodeAll(sentences, encode);
        for (int i = 0; i < encoded.Length; i++)
        {
            yield return new SentenceAudio(i, sentences[i], synthesize(encoded[i]));
        }
    }

    private static async IAsyncEnumerable<SentenceAudio> SynthesizeAsyncIterator<TEncoded>(
        IReadOnlyList<string> sentences,
        Func<string, TEncoded> encode,
        Func<TEncoded, short[]> synthesize,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        if (sentences.Count == 0)
        {
            yield break;
        }

        cancellationToken.ThrowIfCancellationRequested();
        TEncoded[] encoded = await Task.Run(
            () => SentenceParallelEncoder.EncodeAll(sentences, encode), cancellationToken)
            .ConfigureAwait(false);

        for (int i = 0; i < encoded.Length; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            TEncoded sentence = encoded[i];
            short[] audio = await Task.Run(() => synthesize(sentence), cancellationToken)
                .ConfigureAwait(false);
            yield return new SentenceAudio(i, sentences[i], audio);
        }
    }
}
