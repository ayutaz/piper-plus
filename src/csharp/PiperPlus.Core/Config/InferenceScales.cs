namespace PiperPlus.Core.Config;

/// <summary>
/// Resolves the <c>scales</c> input (<c>[noise_scale, length_scale, noise_w]</c>)
/// the model receives: a value the caller gave explicitly wins, then the
/// config.json <c>inference</c> section, then the fallback 0.4 / 1.0 / 0.5
/// (<c>docs/spec/inference-input-contract.toml</c>, Issue #1071).
/// </summary>
/// <remarks>
/// Every C# entry point (the CLI, <c>PiperSession</c> synthesis, sentence
/// streaming) resolves through <see cref="Resolve"/>; nothing else applies the
/// fallback. The config's <c>noise_w</c> falls back to the legacy key
/// <c>noise_scale_w</c>.
/// </remarks>
public static class InferenceScales
{
    /// <summary>Fallback <c>noise_scale</c> when neither the caller nor the config gives one.</summary>
    public const float DefaultNoiseScale = 0.4f;

    /// <summary>Fallback <c>length_scale</c> when neither the caller nor the config gives one.</summary>
    public const float DefaultLengthScale = 1.0f;

    /// <summary>Fallback <c>noise_w</c> when neither the caller nor the config gives one.</summary>
    public const float DefaultNoiseW = 0.5f;

    /// <summary>
    /// Resolve the three scales: explicit &gt; <paramref name="config"/> &gt; fallback,
    /// each one on its own.
    /// </summary>
    /// <param name="noiseScale">The caller's noise scale, or <c>null</c> when not given.</param>
    /// <param name="lengthScale">The caller's length scale, or <c>null</c> when not given.</param>
    /// <param name="noiseW">The caller's noise W, or <c>null</c> when not given.</param>
    /// <param name="config">The config.json <c>inference</c> section, or <c>null</c> when the config has none.</param>
    /// <returns>The values to pass to the model's <c>scales</c> input.</returns>
    public static (float NoiseScale, float LengthScale, float NoiseW) Resolve(
        float? noiseScale,
        float? lengthScale,
        float? noiseW,
        InferenceConfig? config)
    {
        return (
            noiseScale ?? config?.ConfiguredNoiseScale ?? DefaultNoiseScale,
            lengthScale ?? config?.ConfiguredLengthScale ?? DefaultLengthScale,
            noiseW ?? config?.ConfiguredNoiseW ?? config?.ConfiguredNoiseScaleW ?? DefaultNoiseW);
    }
}
