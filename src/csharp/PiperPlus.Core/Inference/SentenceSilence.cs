using System.Globalization;

namespace PiperPlus.Core.Inference;

/// <summary>
/// Sample counts of the sentence silence (<c>[synthesis]</c> in
/// <c>docs/spec/ssml-contract.toml</c>, Issue #1080). The seconds are a
/// float (the CLI flag, <see cref="PiperSession.SentenceSilenceSeconds"/>);
/// they are read as their shortest decimal form in binary64, so 0.03f is
/// 0.03 as in Python and not 0.0299999993.
/// </summary>
internal static class SentenceSilence
{
    /// <summary>
    /// The float's shortest round-trip decimal form, read as a double.
    /// </summary>
    /// <param name="seconds">Seconds as a float.</param>
    /// <returns>The same decimal value as a double.</returns>
    internal static double ToDouble(float seconds) =>
        double.Parse(
            seconds.ToString("R", CultureInfo.InvariantCulture),
            NumberStyles.Float,
            CultureInfo.InvariantCulture);

    /// <summary>
    /// Silence after plain text: <c>trunc(sentence_silence * sample_rate)</c>
    /// with the product in binary64, as Python's
    /// <c>PiperVoice.synthesize_stream_raw</c> (<c>int(...)</c>). Not an
    /// integer <c>ms * sr / 1000</c>: 1.001 s at 16000 Hz is 16015, not 16016.
    /// </summary>
    /// <param name="seconds">Sentence silence in seconds.</param>
    /// <param name="sampleRate">Sample rate.</param>
    /// <returns>The number of zero samples; 0 when the seconds are not positive.</returns>
    internal static int PlainSamples(float seconds, int sampleRate) =>
        seconds > 0 ? (int)Math.Truncate(ToDouble(seconds) * sampleRate) : 0;
}
