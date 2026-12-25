using System;
using System.Globalization;

namespace PiperPlus.Core.Inference;

/// <summary>
/// Acceptance range of the three synthesis scales (Issue #1084,
/// <c>docs/spec/inference-input-contract.toml</c> <c>[scales]</c>):
/// <c>noise_scale</c> and <c>noise_w</c> in <c>[0, 5]</c> (0 is the
/// deterministic run), <c>length_scale</c> in <c>(0, 5]</c> (0 gives
/// silence). NaN and the infinities are rejected.
/// </summary>
/// <remarks>
/// The lower bounds and whether they include 0 are kept here, one line
/// each, so the range can change in one place. Only the values a caller
/// passes are checked; the values Strategy B lowers for short inputs
/// (<see cref="ShortTextProcessor.AdjustScales"/>) are internal and are not.
/// </remarks>
internal static class ScaleRange
{
    internal const string ErrorPrefix = "piper-plus: scales: ";

    internal const float Max = 5.0f;

    internal const float NoiseScaleMin = 0.0f;
    internal const bool NoiseScaleMinInclusive = true;

    internal const float LengthScaleMin = 0.0f;
    internal const bool LengthScaleMinInclusive = false;

    internal const float NoiseWMin = 0.0f;
    internal const bool NoiseWMinInclusive = true;

    /// <summary>
    /// Throws when any scale is outside its range, checking
    /// <c>noise_scale</c>, <c>length_scale</c>, then <c>noise_w</c>.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">
    /// A scale is out of range, NaN or infinite. The message starts with
    /// <c>piper-plus: scales: &lt;code&gt; (&lt;name&gt;=&lt;value&gt;, expected &lt;range&gt;)</c>.
    /// </exception>
    internal static void Validate(float noiseScale, float lengthScale, float noiseW)
    {
        Check(noiseScale, NoiseScaleMin, NoiseScaleMinInclusive,
            "noise_scale", "noise-scale-out-of-range", nameof(SynthesisInput.NoiseScale));
        Check(lengthScale, LengthScaleMin, LengthScaleMinInclusive,
            "length_scale", "length-scale-out-of-range", nameof(SynthesisInput.LengthScale));
        Check(noiseW, NoiseWMin, NoiseWMinInclusive,
            "noise_w", "noise-w-out-of-range", nameof(SynthesisInput.NoiseW));
    }

    private static void Check(
        float value, float min, bool minInclusive, string name, string code, string paramName)
    {
        // Written so that NaN (false for every comparison) is out of range.
        bool aboveMin = minInclusive ? value >= min : value > min;
        if (aboveMin && value <= Max)
        {
            return;
        }

        string range = $"{(minInclusive ? '[' : '(')}{Format(min)}, {Format(Max)}]";
        throw new ArgumentOutOfRangeException(
            paramName,
            $"{ErrorPrefix}{code} ({name}={Format(value)}, expected {range})");
    }

    private static string Format(float value) => value.ToString(CultureInfo.InvariantCulture);
}
