// The sentence loop of plain text: --text / a JSONL "text" line, with
// --streaming (Issue #1017 / #1126) and without (Issue #1503).
//
// In its own file, not in Program.cs, so PiperPlus.Cli.Tests can count its
// G2P and inference calls (Program.cs cannot be source-linked: its Main would
// collide with the test host's entry point).

using System;
using System.Collections.Generic;
using System.Globalization;
using PiperPlus.Core.Inference;
using PiperPlus.Core.Phonemize;
using PiperPlus.Core.Ssml;

namespace PiperPlus.Cli;

/// <summary>
/// Builds the per-sentence audio of plain text on top of
/// <see cref="SentenceStreamSynthesizer"/>: the stream that
/// <c>--streaming</c> writes to stdout (<see cref="SynthesizeSentences"/>)
/// and the whole audio of the non-streaming paths
/// (<see cref="SynthesizeJoined"/>), which is the same chunks joined.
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
    /// every chunk or to none (issue #1421), as in Python: a short sentence
    /// inside a long input is not padded, and a chunk does not depend on where
    /// its sentence stands.
    /// </summary>
    /// <remarks>
    /// A chunk is, as Python's <c>_stream_phonemes_to_audio</c>:
    /// [Strategy C silence][the sentence's audio][Strategy C silence]
    /// [<paramref name="sentenceSilence"/>], the Strategy C silences only when
    /// the whole input is short.
    /// </remarks>
    /// <param name="text">One input (utterance): the --text input or one JSONL line, custom dictionary already applied.</param>
    /// <param name="encode">G2P of one sentence: phoneme IDs and flat prosody. Called from several threads at once.</param>
    /// <param name="infer">Inference of one sentence's phoneme IDs and prosody: its audio without any sentence silence.</param>
    /// <param name="sampleRate">Sample rate of the model, for the silences.</param>
    /// <param name="sentenceSilence">Seconds of silence after every sentence (<c>--sentence-silence</c>); 0 adds none.</param>
    /// <returns>One chunk per sentence, in order.</returns>
    internal static IEnumerable<SentenceAudio> SynthesizeSentences(
        string text,
        Func<string, (long[] PhonemeIds, long[]? Prosody)> encode,
        Func<long[], long[]?, short[]> infer,
        int sampleRate,
        float sentenceSilence = 0f)
    {
        int pad = IsShortText(text) ? StrategyCSamples(sampleRate) : 0;
        int silence = SentenceSilenceSamples(sentenceSilence, sampleRate);
        return SentenceStreamSynthesizer.Synthesize(
            SplitForStreaming(text),
            sentence =>
            {
                (long[] ids, long[]? prosody) = encode(sentence);
                return (PhonemeIds: ids, Prosody: prosody);
            },
            entry => Frame(infer(entry.PhonemeIds, entry.Prosody), pad, silence));
    }

    /// <summary>
    /// The whole audio of plain text for the non-streaming paths (--text and a
    /// JSONL "text" line without <c>--streaming</c>, Issue #1503): the chunks
    /// of <see cref="SynthesizeSentences"/> joined, one inference per
    /// sentence, as Python's <c>PiperVoice.synthesize</c>
    /// (<c>docs/spec/streaming-api-contract.toml</c> <c>[non_streaming]</c>).
    /// </summary>
    /// <remarks>
    /// Timing follows <c>docs/spec/phoneme-timing-contract.toml</c>
    /// <c>[concatenation]</c>: the entries <paramref name="infer"/> reports
    /// for a sentence (0-based in its own audio) are shifted by the samples
    /// already written before it (earlier chunks, their silences included)
    /// plus the sentence's leading Strategy C silence. Silence makes no entry.
    /// </remarks>
    /// <param name="text">One input: the --text input or one JSONL line, custom dictionary already applied, not SSML.</param>
    /// <param name="encode">G2P of one sentence. Called from several threads at once.</param>
    /// <param name="infer">
    /// Inference of one sentence: its audio without any sentence silence. The
    /// third argument is <c>null</c> when <paramref name="timing"/> is, else
    /// where to report the sentence's timing entries.
    /// </param>
    /// <param name="sampleRate">Sample rate of the model.</param>
    /// <param name="sentenceSilence">Seconds of silence after every sentence; 0 adds none.</param>
    /// <param name="timing">Receives the timing entries of the whole audio, or <c>null</c> for none.</param>
    /// <returns>Mono int16 PCM; empty for whitespace-only text.</returns>
    internal static short[] SynthesizeJoined(
        string text,
        Func<string, (long[] PhonemeIds, long[]? Prosody)> encode,
        Func<long[], long[]?, Action<List<TimingWriter.PhonemeTimingEntry>>?, short[]> infer,
        int sampleRate,
        float sentenceSilence,
        List<TimingWriter.PhonemeTimingEntry>? timing = null)
    {
        int pad = IsShortText(text) ? StrategyCSamples(sampleRate) : 0;
        List<TimingWriter.PhonemeTimingEntry>? unitTiming = timing is null ? null : [];
        var chunks = new List<short[]>();
        long emitted = 0;

        // Inference runs on this thread, one sentence per MoveNext, so the
        // entries in unitTiming are those of the chunk just yielded.
        foreach (SentenceAudio chunk in SynthesizeSentences(
            text,
            encode,
            (ids, prosody) =>
            {
                unitTiming?.Clear();
                return infer(ids, prosody, unitTiming is null ? null : unitTiming.AddRange);
            },
            sampleRate,
            sentenceSilence))
        {
            if (timing is not null && unitTiming!.Count > 0)
            {
                float offsetMs = (float)((double)(emitted + pad) / sampleRate * 1000.0);
                foreach (TimingWriter.PhonemeTimingEntry e in unitTiming)
                {
                    timing.Add(e with { StartMs = e.StartMs + offsetMs, EndMs = e.EndMs + offsetMs });
                }
            }

            chunks.Add(chunk.Audio);
            emitted += chunk.Audio.Length;
        }

        var result = new short[emitted];
        int offset = 0;
        foreach (short[] chunk in chunks)
        {
            chunk.CopyTo(result.AsSpan(offset));
            offset += chunk.Length;
        }

        return result;
    }

    /// <summary>
    /// <paramref name="audio"/> followed by the sentence silence: the
    /// non-text inputs (a <c>--raw-phonemes</c> line, a JSONL
    /// <c>phoneme_ids</c> line) are one utterance with one sentence silence.
    /// </summary>
    /// <param name="audio">The utterance's audio.</param>
    /// <param name="seconds">Sentence silence in seconds; 0 or less adds nothing.</param>
    /// <param name="sampleRate">Sample rate.</param>
    /// <returns>The audio with the silence appended.</returns>
    internal static short[] AppendSentenceSilence(short[] audio, float seconds, int sampleRate)
        => Frame(audio, 0, SentenceSilenceSamples(seconds, sampleRate));

    /// <summary>
    /// <c>trunc(seconds * sample_rate)</c> with the product in binary64 and
    /// the float read as its shortest decimal form (0.03f is 0.03), as
    /// Python's <c>int(sentence_silence * sample_rate)</c> and
    /// <c>SentenceSilence.PlainSamples</c> in PiperPlus.Core.
    /// </summary>
    /// <param name="seconds">Sentence silence in seconds.</param>
    /// <param name="sampleRate">Sample rate.</param>
    /// <returns>The number of zero samples; 0 when the seconds are not positive.</returns>
    internal static int SentenceSilenceSamples(float seconds, int sampleRate)
    {
        if (float.IsNaN(seconds) || seconds <= 0)
        {
            return 0;
        }

        double exact = double.Parse(
            seconds.ToString("R", CultureInfo.InvariantCulture),
            NumberStyles.Float,
            CultureInfo.InvariantCulture);
        return (int)Math.Truncate(exact * sampleRate);
    }

    /// <summary>Samples of one Strategy C silence: <c>trunc(sample_rate * 300 / 1000)</c>.</summary>
    private static int StrategyCSamples(int sampleRate)
        => (int)((long)sampleRate * ShortTextProcessor.SilencePadMs / 1000L);

    /// <summary>[<paramref name="pad"/> zeros][audio][<paramref name="pad"/> zeros][<paramref name="silence"/> zeros].</summary>
    private static short[] Frame(short[] audio, int pad, int silence)
    {
        if (pad == 0 && silence == 0)
        {
            return audio;
        }

        var framed = new short[pad + audio.Length + pad + silence];
        audio.CopyTo(framed.AsSpan(pad));
        return framed;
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
