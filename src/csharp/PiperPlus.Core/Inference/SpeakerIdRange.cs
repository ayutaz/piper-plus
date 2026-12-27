using System.Globalization;

namespace PiperPlus.Core.Inference;

/// <summary>
/// The speaker id range (<c>docs/spec/inference-input-contract.toml</c>
/// <c>[speaker_id]</c>, B-2 D5), checked before the session runs at every
/// entry: a negative id is <c>out-of-range</c> (onnxruntime's Gather would
/// count it from the end of the speaker table and give the last speaker's
/// voice), and so is an id &gt;= config.json's <c>num_speakers</c> when that
/// is &gt; 1, whether or not the graph declares <c>sid</c>. A config with
/// <c>num_speakers</c> 1, or without it, sets no upper bound.
/// </summary>
internal static class SpeakerIdRange
{
    /// <summary>The prefix of the error.</summary>
    internal const string ErrorPrefix = "piper-plus: speaker_id: ";

    /// <summary>
    /// The error line for <paramref name="speakerId"/>, or <c>null</c> when it
    /// is in range.
    /// </summary>
    /// <param name="speakerId">The id the caller gave.</param>
    /// <param name="numSpeakers">config.json's <c>num_speakers</c> (0 when absent).</param>
    /// <returns><c>piper-plus: speaker_id: out-of-range (got N; ...)</c>, or <c>null</c>.</returns>
    internal static string? Error(long speakerId, int numSpeakers)
    {
        if (speakerId < 0)
        {
            return string.Create(
                CultureInfo.InvariantCulture,
                $"{ErrorPrefix}out-of-range (got {speakerId}; must be >= 0)");
        }

        if (numSpeakers > 1 && speakerId >= numSpeakers)
        {
            return string.Create(
                CultureInfo.InvariantCulture,
                $"{ErrorPrefix}out-of-range (got {speakerId}; the model has {numSpeakers} speakers, so the id must be from 0 to {numSpeakers - 1})");
        }

        return null;
    }

    /// <summary>Throws <see cref="Error"/> when there is one.</summary>
    /// <param name="speakerId">The id the caller gave.</param>
    /// <param name="numSpeakers">config.json's <c>num_speakers</c> (0 when absent).</param>
    /// <exception cref="ArgumentOutOfRangeException">The id is out of range; the message is the error line.</exception>
    internal static void Validate(long speakerId, int numSpeakers)
    {
        if (Error(speakerId, numSpeakers) is { } error)
        {
            // No parameter name: the message is the whole contract line
            // (no " (Parameter '...')" appended).
            throw new ArgumentOutOfRangeException(error, innerException: null);
        }
    }
}
