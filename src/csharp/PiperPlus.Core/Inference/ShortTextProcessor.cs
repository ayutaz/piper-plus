using System;
using System.Linq;

namespace PiperPlus.Core.Inference;

/// <summary>
/// Mitigations for short-text synthesis quality degradation in VITS-based TTS.
/// <para>
/// When input text is very short (few phonemes), the VITS duration predictor
/// can produce zero-length or distorted audio. This class provides three
/// complementary strategies:
/// <list type="bullet">
///   <item><b>Strategy A</b> (<see cref="PadPhonemeIds"/>/<see cref="TrimSilence"/>):
///     Pad short phoneme sequences with silence (pause ID = 0) to reach
///     <see cref="MinPhonemeIds"/>, then trim the resulting silent margins.</item>
///   <item><b>Strategy B</b> (<see cref="AdjustScales"/>):
///     Reduce noise and duration-predictor noise for short sequences to
///     stabilise the stochastic duration predictor.</item>
///   <item><b>Strategy C</b> (<see cref="WrapShortTextWithBreaks"/>):
///     Wrap very short plain text in SSML <c>&lt;break&gt;</c> tags so that
///     the phonemizer sees a longer context.</item>
/// </list>
/// </para>
/// </summary>
public static class ShortTextProcessor
{
    // ------------------------------------------------------------------
    // Constants (shared across all strategies)
    // ------------------------------------------------------------------

    /// <summary>
    /// Minimum number of phoneme IDs below which padding is applied.
    /// <para>
    /// Issue #356: Was 40 (per the original spec) but empirical measurements
    /// on the tsukuyomi 6lang model show synthesis is stable down to ~8 IDs.
    /// 40 caused Strategy A to fire on already-stable inputs (e.g. 22-ID
    /// sentences) and the pad tokens leaked as audible artifacts. 15 keeps
    /// Strategy A active for genuinely tiny inputs only.
    /// </para>
    /// </summary>
    internal const int MinPhonemeIds = 15;

    /// <summary>
    /// Minimum body length (= phoneme IDs minus BOS / EOS) for Strategy A
    /// to apply. Below this threshold, padding-to-body ratio explodes and
    /// pad-token audio dominates the actual content (e.g. 「あ。」 has
    /// body=2 and would get 11 pad tokens around 2 body tokens at MinPhonemeIds=15).
    /// Raw VITS output is preferable in that regime — degraded for tiny
    /// utterances but free from padding artifacts.
    /// </summary>
    internal const int MinBodyForStrategyA = 3;

    /// <summary>
    /// Character count threshold (excluding whitespace) for Strategy C.
    /// </summary>
    internal const int ShortTextChars = 10;

    /// <summary>
    /// Milliseconds of silence injected by Strategy C <c>&lt;break&gt;</c> tags.
    /// </summary>
    public const int SilencePadMs = 300;

    /// <summary>
    /// RMS threshold below which a window is considered silent (Strategy A trim).
    /// </summary>
    internal const float TrimThresholdRms = 0.01f;

    /// <summary>
    /// Minimum number of samples to keep after trimming (22050 Hz * 0.1 s).
    /// </summary>
    internal const int TrimMinSamples = 2205;

    /// <summary>
    /// Window size (in samples) used for RMS-based silence detection.
    /// </summary>
    internal const int TrimWindowSize = 256;

    /// <summary>
    /// Pause phoneme ID used for padding (the <c>_</c> / PAD token).
    /// </summary>
    internal const long PauseId = 0;

    /// <summary>
    /// Maximum number of EOS frames retained by the durations-based Strategy A
    /// trim. VITS predicts an inflated EOS under the padded context that emits
    /// an audible artifact otherwise (issue #356); 0 = drop the entire EOS.
    /// </summary>
    internal const int TrimEosMaxFrames = 0;

    /// <summary>
    /// Default hop length when config.json does not declare audio.hop_size.
    /// </summary>
    internal const int DefaultHopSize = 256;

    // ------------------------------------------------------------------
    // Strategy A: Silence Padding
    // ------------------------------------------------------------------

    /// <summary>
    /// Determine whether the phoneme ID sequence is short enough to need padding.
    /// <para>
    /// Strategy A is skipped both when the sequence already has enough IDs
    /// and when the body (= phoneme IDs minus BOS / EOS) is shorter than
    /// <see cref="MinBodyForStrategyA"/> — see issue #356.
    /// </para>
    /// </summary>
    /// <returns></returns>
    internal static bool NeedsPadding(long[] phonemeIds)
    {
        int bodyLength = phonemeIds.Length - 2; // exclude BOS / EOS
        if (bodyLength < MinBodyForStrategyA)
        {
            return false;
        }

        return phonemeIds.Length < MinPhonemeIds;
    }

    /// <summary>
    /// Pad a short phoneme-ID sequence with pause IDs (<c>0</c>) inserted
    /// after BOS and before EOS, distributing evenly between both positions.
    /// <para>
    /// The returned array has length &gt;= <see cref="MinPhonemeIds"/>.
    /// If the input is already long enough, a copy is returned unchanged.
    /// Prosody features are also extended with zero entries for the new
    /// padding positions.
    /// </para>
    /// </summary>
    /// <param name="phonemeIds">Original phoneme ID sequence.</param>
    /// <param name="prosodyFlat">
    /// Optional flat prosody array (length = <c>phonemeIds.Length * 3</c>).
    /// </param>
    /// <returns>
    /// Padded phoneme IDs and (optionally) padded prosody array.
    /// </returns>
    internal static (long[] PaddedIds, long[]? PaddedProsody, int FrontPad, int BackPad) PadPhonemeIds(
        long[] phonemeIds, long[]? prosodyFlat)
    {
        // Skip Strategy A for very short bodies — see NeedsPadding / issue #356.
        int bodyLengthGuard = phonemeIds.Length - 2;
        if (bodyLengthGuard < MinBodyForStrategyA)
        {
            return (phonemeIds, prosodyFlat, 0, 0);
        }

        if (phonemeIds.Length >= MinPhonemeIds)
        {
            return (phonemeIds, prosodyFlat, 0, 0);
        }

        int deficit = MinPhonemeIds - phonemeIds.Length;
        int afterBos = deficit / 2;       // pause IDs inserted after index 0 (BOS)
        int beforeEos = deficit - afterBos; // pause IDs inserted before last index (EOS)

        int newLength = phonemeIds.Length + deficit;
        var padded = new long[newLength];

        // Copy: BOS
        padded[0] = phonemeIds[0];

        // Insert pause IDs after BOS
        for (int i = 1; i <= afterBos; i++)
        {
            padded[i] = PauseId;
        }

        // Copy: body (everything between BOS and EOS)
        int bodyStart = 1;
        int bodyEnd = phonemeIds.Length - 1;
        int bodyLength = bodyEnd - bodyStart;
        Array.Copy(phonemeIds, bodyStart, padded, 1 + afterBos, bodyLength);

        // Insert pause IDs before EOS
        int eosInsertStart = 1 + afterBos + bodyLength;
        for (int i = 0; i < beforeEos; i++)
        {
            padded[eosInsertStart + i] = PauseId;
        }

        // Copy: EOS
        padded[newLength - 1] = phonemeIds[phonemeIds.Length - 1];

        // Extend prosody (pad with zeros)
        long[]? paddedProsody = null;
        if (prosodyFlat is not null && prosodyFlat.Length == phonemeIds.Length * 3)
        {
            paddedProsody = new long[newLength * 3];

            // BOS prosody
            paddedProsody[0] = prosodyFlat[0];
            paddedProsody[1] = prosodyFlat[1];
            paddedProsody[2] = prosodyFlat[2];

            // After-BOS padding: zeros (already initialised)

            // Body prosody
            int bodyProsodyOffset = (1 + afterBos) * 3;
            Array.Copy(prosodyFlat, bodyStart * 3, paddedProsody, bodyProsodyOffset, bodyLength * 3);

            // Before-EOS padding: zeros (already initialised)

            // EOS prosody
            int eosSrcOffset = (phonemeIds.Length - 1) * 3;
            int eosDstOffset = (newLength - 1) * 3;
            paddedProsody[eosDstOffset] = prosodyFlat[eosSrcOffset];
            paddedProsody[eosDstOffset + 1] = prosodyFlat[eosSrcOffset + 1];
            paddedProsody[eosDstOffset + 2] = prosodyFlat[eosSrcOffset + 2];
        }

        return (padded, paddedProsody, afterBos, beforeEos);
    }

    /// <summary>
    /// Strategy A precise post-trim using the model's duration output.
    /// Mirrors the Python reference (<c>src/python_run/piper_plus/voice.py</c>
    /// <c>_trim_padding_by_durations</c>) so all runtimes produce
    /// byte-equal output for the same inputs (issue #356).
    /// <para>
    /// Padded layout: [BOS, pad×frontPad, ...body..., pad×backPad, EOS].
    /// Trimming policy:
    /// <list type="bullet">
    /// <item>BOS + front padding: stripped completely.</item>
    /// <item>Back padding: stripped completely.</item>
    /// <item>EOS: keep only <paramref name="eosMaxFrames"/> frames
    /// (default <see cref="TrimEosMaxFrames"/> = 0, drop entire EOS).</item>
    /// </list>
    /// All frame→sample conversions use truncation (<c>(int)</c>) — required
    /// for byte-equality with the Python reference.
    /// </para>
    /// </summary>
    /// <returns>
    /// The trimmed audio, or the input unchanged when arguments are
    /// inconsistent (null durations, non-positive hop, durations shorter
    /// than 1 + frontPad + backPad + 1, etc.).
    /// </returns>
    internal static float[] TrimPaddingByDurations(
        float[] audio,
        float[]? durations,
        int frontPad,
        int backPad,
        int hopSize,
        int eosMaxFrames = TrimEosMaxFrames)
        => Slice(audio, PaddingTrimRange(audio.Length, durations, frontPad, backPad, hopSize, eosMaxFrames));

    /// <summary>
    /// Kept range of <see cref="TrimPaddingByDurations"/> for audio of
    /// <paramref name="length"/> samples (float or int16: the range depends
    /// only on the length and the durations).
    /// </summary>
    /// <returns>Half-open range <c>[Start, End)</c>; <c>(0, length)</c> when nothing is cut.</returns>
    internal static (int Start, int End) PaddingTrimRange(
        int length,
        float[]? durations,
        int frontPad,
        int backPad,
        int hopSize,
        int eosMaxFrames = TrimEosMaxFrames)
    {
        if (frontPad <= 0 && backPad <= 0)
        {
            return (0, length);
        }

        if (durations is null || hopSize <= 0)
        {
            return (0, length);
        }

        int expectedLen = 1 + frontPad + backPad + 1;
        if (durations.Length < expectedLen)
        {
            return (0, length);
        }

        // Front: BOS + front padding samples (truncated).
        float frontSum = 0f;
        for (int i = 0; i < 1 + frontPad; i++)
        {
            frontSum += durations[i];
        }

        int frontSamples = (int)(frontSum * hopSize);

        // Back: back padding samples + EOS excess (over eosMaxFrames).
        float backPadSum = 0f;
        if (backPad > 0)
        {
            // durations[-(1+backPad) : -1] in Python = [len-1-backPad, len-1)
            int start = durations.Length - 1 - backPad;
            for (int i = start; i < durations.Length - 1; i++)
            {
                backPadSum += durations[i];
            }
        }

        int backPadSamples = (int)(backPadSum * hopSize);

        float eosFrames = durations[^1];
        float eosExcess = eosFrames - eosMaxFrames;
        if (eosExcess < 0f)
        {
            eosExcess = 0f;
        }

        int backSamples = backPadSamples + (int)(eosExcess * hopSize);

        if (frontSamples < 0)
        {
            frontSamples = 0;
        }

        int end = length - backSamples;
        if (end < frontSamples)
        {
            end = frontSamples;
        }

        if (frontSamples >= length || end <= 0 || frontSamples >= end)
        {
            return (0, length);
        }

        return (frontSamples, end);
    }

    /// <summary>
    /// Tier 1 workaround for Issue #499: trims the EOS region from the tail
    /// for <em>every</em> inference path (long-text included).
    /// <para>
    /// <c>VitsModel.infer()</c> expands attention with <c>ceil(w)</c> but
    /// exposes the raw float <c>w</c> as the <c>durations</c> output. The
    /// EOS frame(s) generated under <c>ceil</c> carry decoder leakage that
    /// sounds like the final syllable was repeated — clearly audible on
    /// fine-tuned models such as <c>piper-plus-tsukuyomi-chan</c>.
    /// <see cref="TrimPaddingByDurations"/> drops the EOS region only when
    /// Strategy A short-text padding was applied; this helper applies the
    /// same drop to every other inference path so long-text outputs do not
    /// retain the audible doubled tail.
    /// </para>
    /// <para>
    /// Mirrors the Python reference
    /// (<c>src/python_run/piper_plus/voice.py::_trim_eos_region</c>) so every
    /// runtime produces byte-equal output for the same
    /// (audio, durations[-1], hopSize, eosMaxFrames) tuple. The
    /// sample-count conversion uses <c>(int)</c> truncation to match Python.
    /// </para>
    /// </summary>
    /// <returns>
    /// The trimmed audio, or the input unchanged when arguments are
    /// inconsistent (null/empty durations, non-positive hop,
    /// <c>ceil(durations[-1]) &lt;= eosMaxFrames</c>, or the trim would
    /// consume the whole buffer).
    /// </returns>
    internal static float[] TrimEosRegion(
        float[] audio,
        float[]? durations,
        int hopSize,
        int eosMaxFrames = TrimEosMaxFrames)
        => Slice(audio, EosTrimRange(audio.Length, durations, hopSize, eosMaxFrames));

    /// <summary>
    /// Kept range of <see cref="TrimEosRegion"/> for audio of
    /// <paramref name="length"/> samples.
    /// </summary>
    /// <returns>Half-open range <c>[Start, End)</c>; <c>(0, length)</c> when nothing is cut.</returns>
    internal static (int Start, int End) EosTrimRange(
        int length,
        float[]? durations,
        int hopSize,
        int eosMaxFrames = TrimEosMaxFrames)
    {
        if (hopSize <= 0 || durations is null || durations.Length == 0)
        {
            return (0, length);
        }

        float eosFrames = durations[^1];
        int eosCeil = (int)Math.Ceiling(eosFrames);
        int eosExcess = eosCeil - eosMaxFrames;
        if (eosExcess <= 0)
        {
            return (0, length);
        }

        int trimSamples = eosExcess * hopSize;
        if (trimSamples >= length)
        {
            return (0, length);
        }

        return (0, length - trimSamples);
    }

    /// <summary>
    /// Copy of <paramref name="audio"/>[start, end), or <paramref name="audio"/>
    /// itself when the range covers all of it.
    /// </summary>
    private static T[] Slice<T>(T[] audio, (int Start, int End) range)
    {
        (int start, int end) = range;
        if (start == 0 && end == audio.Length)
        {
            return audio;
        }

        return audio.AsSpan(start, end - start).ToArray();
    }

    // ------------------------------------------------------------------
    // Strategy A: Post-inference silence trimming
    // ------------------------------------------------------------------

    /// <summary>
    /// Apply the Strategy A / Issue #499 post-inference trim to raw float32
    /// model output and return the kept float samples. This is the
    /// <see cref="PiperSession.SynthesizeToFloat"/> path; the int16 paths use
    /// <see cref="NormalizeAndTrim"/>, which keeps the same range.
    /// </summary>
    /// <remarks>
    /// <list type="bullet">
    ///   <item>Padded input with durations: <see cref="TrimPaddingByDurations"/> (issue #356).</item>
    ///   <item>Padded input without durations: <see cref="TrimSilence"/> (RMS fallback).</item>
    ///   <item>Unpadded input with durations: <see cref="TrimEosRegion"/> (issue #499).</item>
    ///   <item>Otherwise the audio is returned unchanged.</item>
    /// </list>
    /// </remarks>
    internal static float[] ApplyPostTrim(
        float[] audio,
        float[]? paddedDurations,
        bool wasPadded,
        int frontPad,
        int backPad,
        int hopSize)
    {
        if (wasPadded)
        {
            return paddedDurations is not null
                ? TrimPaddingByDurations(audio, paddedDurations, frontPad, backPad, hopSize)
                : TrimSilence(audio);
        }

        if (paddedDurations is not null)
        {
            return TrimEosRegion(audio, paddedDurations, hopSize);
        }

        return audio;
    }

    /// <summary>
    /// The int16 post-processing of <see cref="PiperSession.Synthesize"/> and
    /// <see cref="PiperSession.SynthesizeWithDurations"/>, in the canonical
    /// order (Python <c>_synthesize_ids_core</c>, #1084): convert the whole
    /// model output with <see cref="PiperSession.ConvertToInt16"/> (the peak is
    /// taken from all of it), then cut the int16 with the post trim.
    /// </summary>
    /// <remarks>
    /// A peak in the part that is cut still sets the level of the kept part;
    /// the kept part is not normalised again. Shared cases:
    /// <c>tests/fixtures/short_text/post_trim_cases.json</c>.
    /// </remarks>
    /// <returns>The trimmed, peak-normalised int16 audio.</returns>
    internal static short[] NormalizeAndTrim(
        float[] audio,
        float[]? paddedDurations,
        bool wasPadded,
        int frontPad,
        int backPad,
        int hopSize)
        => NormalizeAndTrimWithStart(audio, paddedDurations, wasPadded, frontPad, backPad, hopSize).Pcm;

    /// <summary>
    /// <see cref="NormalizeAndTrim"/>, also returning how many samples the
    /// trim cut from the start of the model output: the shift the timing of
    /// this inference needs (<c>docs/spec/phoneme-timing-contract.toml</c>
    /// <c>[calculation.post_trim_offset]</c> <c>front_trim_samples</c>, Issue #1447).
    /// </summary>
    /// <returns>The trimmed int16 audio and the samples cut from its front.</returns>
    internal static (short[] Pcm, int FrontTrimSamples) NormalizeAndTrimWithStart(
        float[] audio,
        float[]? paddedDurations,
        bool wasPadded,
        int frontPad,
        int backPad,
        int hopSize)
    {
        short[] pcm = PiperSession.ConvertToInt16(audio);
        (int start, int end) = FindPostTrimRange(pcm, paddedDurations, wasPadded, frontPad, backPad, hopSize);
        return (Slice(pcm, (start, end)), start);
    }

    /// <summary>
    /// Range of peak-normalised int16 audio kept by the post trim (the
    /// branches of <see cref="ApplyPostTrim"/>; Python <c>_apply_post_trim</c>).
    /// </summary>
    /// <returns>Half-open range <c>[Start, End)</c>; <c>(0, length)</c> when nothing is cut.</returns>
    internal static (int Start, int End) FindPostTrimRange(
        ReadOnlySpan<short> pcm,
        float[]? paddedDurations,
        bool wasPadded,
        int frontPad,
        int backPad,
        int hopSize)
    {
        if (wasPadded)
        {
            return paddedDurations is not null
                ? PaddingTrimRange(pcm.Length, paddedDurations, frontPad, backPad, hopSize)
                : FindRmsTrimRange(pcm);
        }

        if (paddedDurations is not null)
        {
            return EosTrimRange(pcm.Length, paddedDurations, hopSize);
        }

        return (0, pcm.Length);
    }

    /// <summary>
    /// Trim leading and trailing silence from raw float32 model output using
    /// windowed RMS (Strategy A fallback when durations are unavailable).
    /// </summary>
    /// <remarks>
    /// The canonical implementation (Python <c>_trim_silence</c>) judges the
    /// peak-normalised int16 audio. To match it, the decision is made on
    /// <see cref="PiperSession.ConvertToInt16"/> of the input via
    /// <see cref="FindRmsTrimRange"/>, and the resulting range is cut from the
    /// float input (the <see cref="PiperSession.SynthesizeToFloat"/> path; the
    /// int16 paths cut the int16 instead, see <see cref="NormalizeAndTrim"/>).
    /// </remarks>
    /// <param name="audio">Raw float32 samples (before peak normalisation).</param>
    /// <returns>Trimmed audio. Returns the original array if no trimming is needed.</returns>
    internal static float[] TrimSilence(float[] audio)
    {
        if (audio.Length <= TrimMinSamples)
        {
            return audio;
        }

        return Slice(audio, FindRmsTrimRange(PiperSession.ConvertToInt16(audio)));
    }

    /// <summary>
    /// Compute the RMS silence-trim range of peak-normalised int16 audio
    /// (port of Python <c>_trim_silence</c>, <c>docs/spec/short-text-contract.toml</c>
    /// <c>[trim]</c>).
    /// </summary>
    /// <remarks>
    /// <list type="bullet">
    ///   <item><c>len &lt;= TrimMinSamples</c>: the whole input is kept.</item>
    ///   <item>Windows are the non-overlapping <see cref="TrimWindowSize"/>-sample
    ///     blocks starting at 0; the remainder after the last full window is not
    ///     judged.</item>
    ///   <item>A window is voiced when <c>sqrt(mean((s / 32768.0)^2))</c> is strictly
    ///     greater than <see cref="TrimThresholdRms"/>.</item>
    ///   <item>No voiced window: keep the first <see cref="TrimMinSamples"/>.</item>
    ///   <item>Otherwise keep [first voiced window start, min(last voiced window end, len)),
    ///     widened around its centre to <see cref="TrimMinSamples"/> if shorter.</item>
    /// </list>
    /// </remarks>
    /// <returns>Half-open sample range <c>[Start, End)</c> to keep.</returns>
    internal static (int Start, int End) FindRmsTrimRange(ReadOnlySpan<short> pcm)
    {
        int length = pcm.Length;
        if (length <= TrimMinSamples)
        {
            return (0, length);
        }

        int windowCount = length / TrimWindowSize;
        int firstVoiced = -1;
        int lastVoiced = -1;
        for (int w = 0; w < windowCount; w++)
        {
            if (WindowRms(pcm.Slice(w * TrimWindowSize, TrimWindowSize)) > TrimThresholdRms)
            {
                if (firstVoiced < 0)
                {
                    firstVoiced = w;
                }

                lastVoiced = w;
            }
        }

        if (firstVoiced < 0)
        {
            return (0, TrimMinSamples);
        }

        int start = firstVoiced * TrimWindowSize;
        int end = Math.Min((lastVoiced + 1) * TrimWindowSize, length);

        if (end - start < TrimMinSamples)
        {
            int center = (start + end) / 2;
            start = Math.Max(0, center - (TrimMinSamples / 2));
            end = Math.Min(length, start + TrimMinSamples);
            start = Math.Max(0, end - TrimMinSamples);
        }

        return (start, end);
    }

    /// <summary>
    /// RMS of one int16 window, with samples scaled to [-1, 1) by 32768.
    /// </summary>
    private static double WindowRms(ReadOnlySpan<short> window)
    {
        double sumSq = 0.0;
        foreach (short s in window)
        {
            double x = s / 32768.0;
            sumSq += x * x;
        }

        return Math.Sqrt(sumSq / window.Length);
    }

    // ------------------------------------------------------------------
    // Strategy B: Dynamic Scales Adjustment
    // ------------------------------------------------------------------

    /// <summary>
    /// Adjust noise and duration-predictor noise scales for short phoneme
    /// sequences. Returns modified copies of the scale values; the originals
    /// are not mutated.
    /// </summary>
    /// <param name="phonemeIdCount">Number of phoneme IDs in the sequence.</param>
    /// <param name="noiseScale">Original noise scale.</param>
    /// <param name="noiseW">Original noise-W scale.</param>
    /// <returns>Adjusted (noiseScale, noiseW) values.</returns>
    internal static (float NoiseScale, float NoiseW) AdjustScales(
        int phonemeIdCount, float noiseScale, float noiseW)
    {
        if (phonemeIdCount >= MinPhonemeIds)
        {
            return (noiseScale, noiseW);
        }

        float ratio = Math.Clamp((float)phonemeIdCount / MinPhonemeIds, 0f, 1f);
        float adjustedNoiseScale = noiseScale * Math.Max(0.5f, ratio);
        float adjustedNoiseW = noiseW * Math.Max(0.4f, ratio);

        return (adjustedNoiseScale, adjustedNoiseW);
    }

    // ------------------------------------------------------------------
    // Strategy C: SSML <break> auto-injection
    // ------------------------------------------------------------------

    /// <summary>
    /// If the text is plain (not SSML) and very short (Unicode code point count
    /// excluding whitespace &lt;= <see cref="ShortTextChars"/>), wrap it
    /// in <c>&lt;speak&gt;</c> with <c>&lt;break&gt;</c> tags.
    /// <para>
    /// The result can be fed into the normal SSML processing pipeline
    /// (once the C# SSML parser is available), or can be consumed by
    /// the phonemizer directly — the <c>&lt;break&gt;</c> elements
    /// signal pause insertion at the text level.
    /// </para>
    /// </summary>
    /// <param name="text">Input text.</param>
    /// <returns>
    /// The original text (unchanged) if it is already SSML or exceeds the
    /// character threshold; otherwise an SSML-wrapped version.
    /// </returns>
    public static string WrapShortTextWithBreaks(string text)
    {
        // An empty text is short (0 code points), like whitespace-only text
        // and Python / Rust (Issue #1084 item 6); only null is passed through.
        if (text is null)
        {
            return text!;
        }

        // Already SSML?
        if (StartsWithSpeakTag(text))
        {
            return text;
        }

        if (CountNonWhitespaceCodePoints(text) > ShortTextChars)
        {
            return text;
        }

        return $"<speak><break time=\"{SilencePadMs}ms\"/>{System.Security.SecurityElement.Escape(text)}<break time=\"{SilencePadMs}ms\"/></speak>";
    }

    /// <summary>
    /// Check whether the given text qualifies as "short text" for Strategy C
    /// (not SSML, non-whitespace character count &lt;= <see cref="ShortTextChars"/>).
    /// </summary>
    /// <returns></returns>
    internal static bool IsShortPlainText(string text)
    {
        // Empty and whitespace-only text is short (Issue #1084 item 6).
        if (text is null)
        {
            return false;
        }

        if (StartsWithSpeakTag(text))
        {
            return false;
        }

        return CountNonWhitespaceCodePoints(text) <= ShortTextChars;
    }

    /// <summary>
    /// SSML check for Strategy C: the SSML detection of
    /// <see cref="PiperPlus.Core.Ssml.SsmlParser.IsSsml"/> (<c>[detection]</c>
    /// in the SSML contract). Case-sensitive; the leading characters and the
    /// one after <c>&lt;speak</c> may be any Unicode White_Space (U+3000
    /// included), so <c>"&lt;speak\t&gt;"</c> is SSML while <c>"&lt;SPEAK&gt;"</c>,
    /// <c>"&lt;speaker&gt;"</c> and a bare <c>"&lt;speak"</c> are plain text
    /// (Issues #1092, #1080). This is stricter than the sentence splitter's
    /// envelope check (<see cref="PiperPlus.Core.Ssml.SsmlParser.IsSsmlEnvelope"/>).
    /// </summary>
    private static bool StartsWithSpeakTag(string text)
        => PiperPlus.Core.Ssml.SsmlParser.IsSsml(text);

    /// <summary>
    /// Count non-whitespace Unicode code points (<see cref="System.Text.Rune"/>),
    /// not UTF-16 code units, so a surrogate pair such as U+20BB7 or an emoji
    /// counts as one character like in Python / Rust / Go (Issue #1092).
    /// A lone surrogate is enumerated as U+FFFD and counts as one.
    /// </summary>
    private static int CountNonWhitespaceCodePoints(string text)
        => text.EnumerateRunes().Count(rune => !System.Text.Rune.IsWhiteSpace(rune));

    // ------------------------------------------------------------------
    // Strategy C: Audio-level silence padding for short text
    // ------------------------------------------------------------------

    /// <summary>
    /// Prepend and append silence samples to synthesized audio when the
    /// original input text was short (Strategy C, audio-level path).
    /// <para>
    /// This is the audio-level counterpart to <see cref="WrapShortTextWithBreaks"/>:
    /// both inject <see cref="SilencePadMs"/> of silence before and after the
    /// content. This method operates on the synthesized PCM audio directly,
    /// while <see cref="WrapShortTextWithBreaks"/> emits SSML for pipelines
    /// that include an SSML parser.
    /// </para>
    /// </summary>
    /// <param name="audio">Synthesized int16 PCM audio.</param>
    /// <param name="sampleRate">Audio sample rate (e.g. 22050).</param>
    /// <returns>
    /// Audio with silence prepended and appended. If <paramref name="audio"/>
    /// is empty, returns it unchanged.
    /// </returns>
    public static short[] PadSilenceForShortText(short[] audio, int sampleRate)
    {
        if (audio.Length == 0)
        {
            return audio;
        }

        // Cast one operand to long before the multiply so CodeQL's
        // cs/loss-of-precision rule does not flag the int*int -> float cast.
        // The expression is mathematically identical for all realistic sample
        // rates; the long-cast just narrows the range CodeQL must consider.
        int silenceSamples = (int)((long)sampleRate * SilencePadMs / 1000L);
        var padded = new short[silenceSamples + audio.Length + silenceSamples];
        audio.CopyTo(padded.AsSpan(silenceSamples));

        // Leading and trailing silence are zero-initialized.
        return padded;
    }
}
