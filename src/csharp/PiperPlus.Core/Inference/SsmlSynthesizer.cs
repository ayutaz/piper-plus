using System;
using System.Collections.Generic;
using PiperPlus.Core.Ssml;

namespace PiperPlus.Core.Inference;

/// <summary>
/// Synthesis of an SSML document segment by segment (Issue #1080): the loop
/// behind <see cref="PiperSession.SynthesizeText"/> and the CLI's SSML input.
/// </summary>
/// <remarks>
/// <para>
/// Follows Python <c>PiperVoice._synthesize_ssml_segments</c>, which the npm
/// <c>synthesizeSsml</c> also follows (<c>docs/spec/ssml-contract.toml</c>);
/// Go <c>synthesizeSSML</c> and Rust <c>segments::synthesize_ssml</c> run the
/// same loop:
/// </para>
/// <list type="number">
///   <item><see cref="SsmlParser.Parse"/> splits the document; an SSML input
///         over the size limit throws <see cref="ArgumentException"/> before
///         any segment is synthesized.</item>
///   <item>Each segment whose text is not empty or white space is
///         synthesized once, with its <see cref="SsmlSegment.Rate"/> (the
///         caller multiplies its length scale by it).</item>
///   <item>A <c>&lt;break&gt;</c> of <c>ms</c> milliseconds is
///         <c>round(sampleRate * ms / 1000)</c> zero samples, rounded half
///         to even as Python's <c>round</c>.</item>
///   <item>When any segment was synthesized or any break emitted, the
///         document ends with <c>round(sentenceSilenceSeconds * sampleRate)</c>
///         zero samples, once (not after each segment).</item>
/// </list>
/// <para>
/// The joined audio has no single duration tensor, so no phoneme timing is
/// derived from it.
/// </para>
/// </remarks>
public static class SsmlSynthesizer
{
    /// <summary>
    /// Synthesize <paramref name="ssml"/> one segment at a time and join the
    /// audio with the breaks and the final sentence silence.
    /// </summary>
    /// <param name="ssml">An SSML document (plain text is one segment).</param>
    /// <param name="sampleRate">Sample rate of the audio, for the silences.</param>
    /// <param name="sentenceSilenceSeconds">
    /// Seconds of silence after the document; <c>0</c> or less for none.
    /// </param>
    /// <param name="synthesizeSegment">
    /// Synthesizes one segment's text at the given rate (a length-scale
    /// multiplier, 1.0 for none) and returns its PCM samples, without
    /// sentence silence.
    /// </param>
    /// <returns>Mono int16 PCM audio.</returns>
    /// <exception cref="ArgumentNullException">An argument is <c>null</c>.</exception>
    /// <exception cref="ArgumentException">
    /// <paramref name="ssml"/> is SSML longer than the size limit of the
    /// SSML contract (100000 code points).
    /// </exception>
    public static short[] Synthesize(
        string ssml,
        int sampleRate,
        float sentenceSilenceSeconds,
        Func<string, float, short[]> synthesizeSegment)
    {
        ArgumentNullException.ThrowIfNull(ssml);
        ArgumentNullException.ThrowIfNull(synthesizeSegment);

        List<SsmlSegment> segments = SsmlParser.Parse(ssml);
        var audio = new List<short>();
        bool emitted = false;
        foreach (SsmlSegment segment in segments)
        {
            if (!string.IsNullOrWhiteSpace(segment.Text))
            {
                audio.AddRange(synthesizeSegment(segment.Text, segment.Rate));
                emitted = true;
            }

            if (segment.BreakMs > 0)
            {
                AppendSilence(audio, RoundSamples(sampleRate * (double)segment.BreakMs / 1000.0));
                emitted = true;
            }
        }

        if (emitted && sentenceSilenceSeconds > 0)
        {
            // The seconds arrive as a float: widen through its shortest decimal
            // form so 0.03f is 0.03 (as in Python) and not 0.0299999993, which
            // would round 661.5 samples down instead of half to even (662).
            AppendSilence(audio, RoundSamples(SentenceSilence.ToDouble(sentenceSilenceSeconds) * sampleRate));
        }

        return [.. audio];
    }

    private static int RoundSamples(double samples) =>
        (int)Math.Round(samples, MidpointRounding.ToEven);

    private static void AppendSilence(List<short> audio, int samples)
    {
        if (samples > 0)
        {
            audio.AddRange(new short[samples]);
        }
    }
}
