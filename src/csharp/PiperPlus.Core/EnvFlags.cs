namespace PiperPlus.Core;

/// <summary>
/// Shared truthiness contract for boolean <c>PIPER_PLUS_*</c> environment
/// variables (<c>PIPER_PLUS_DISABLE_WARMUP</c>, <c>PIPER_PLUS_DISABLE_CACHE</c>,
/// <c>PIPER_PLUS_DISABLE_MODEL_NOTICE</c>). Mirrors the Python
/// <c>ort_utils.py</c> / <c>download.py</c> rule: <c>"1"</c>, <c>"true"</c> or
/// <c>"yes"</c>, case-insensitive, surrounding whitespace ignored.
/// </summary>
internal static class EnvFlags
{
    /// <summary>
    /// Returns <c>true</c> when <paramref name="value"/> is one of <c>"1"</c>,
    /// <c>"true"</c> or <c>"yes"</c> after trimming (case-insensitive).
    /// </summary>
    internal static bool IsTruthy(string? value)
    {
        if (string.IsNullOrEmpty(value))
        {
            return false;
        }

        var normalized = value.Trim().ToLowerInvariant();
        return normalized is "1" or "true" or "yes";
    }

    /// <summary>
    /// Returns <c>true</c> when the named environment variable is truthy
    /// according to <see cref="IsTruthy(string?)"/>.
    /// </summary>
    internal static bool IsTruthyEnv(string name)
        => IsTruthy(Environment.GetEnvironmentVariable(name));

    /// <summary>
    /// Parses a numeric <c>PIPER_PLUS_*</c> environment variable value per
    /// <c>[env_vars.parsing]</c> of docs/spec/ort-session-contract.toml
    /// (issue #1081): surrounding whitespace is trimmed, then the value must
    /// be a base-10 integer with an optional leading <c>+</c> or <c>-</c> that
    /// fits in a signed 64-bit integer. <c>"2.5"</c>, <c>"2abc"</c>,
    /// <c>"0x2"</c> and <c>"1 2"</c> are not integers.
    /// </summary>
    /// <param name="value">Raw environment variable value (may be <c>null</c>).</param>
    /// <param name="result">The parsed integer when the method returns <c>true</c>.</param>
    /// <returns><c>true</c> when <paramref name="value"/> is an integer.</returns>
    internal static bool TryParseInteger(string? value, out long result)
    {
        if (value is null)
        {
            result = 0;
            return false;
        }

        return long.TryParse(
            value.Trim(),
            System.Globalization.NumberStyles.AllowLeadingSign,
            System.Globalization.CultureInfo.InvariantCulture,
            out result);
    }
}
