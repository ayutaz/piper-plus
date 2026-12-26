using System.Globalization;
using System.Text.Json;

namespace PiperPlus.Cli;

/// <summary>
/// Reads the JSONL <c>speaker_id</c> / <c>language_id</c> fields
/// (<c>docs/spec/onnx-io-signature.toml</c> <c>[runtime_feed.jsonl_ids]</c>).
/// <para>
/// The value must be a JSON integer &gt;= 0. A string (<c>"1"</c>), a number
/// with a fraction or an exponent (<c>1.5</c>, <c>1.0</c>, <c>1e0</c>), a
/// boolean, an array or an object is <c>wrong-dtype</c>; a negative integer
/// (or one too large for an id) is <c>out-of-range</c>. <c>null</c> or a
/// missing key means "not given".
/// </para>
/// </summary>
internal static class JsonlIdParser
{
    /// <summary>
    /// The id the field holds, or <c>null</c> when it is missing or
    /// <c>null</c>.
    /// </summary>
    /// <param name="value">The raw field.</param>
    /// <param name="field"><c>speaker_id</c> or <c>language_id</c>; names the error.</param>
    /// <returns>The id, or <c>null</c>.</returns>
    /// <exception cref="FormatException">
    /// The value breaks the rule; the message starts with
    /// <c>piper-plus: &lt;field&gt;: wrong-dtype</c> or
    /// <c>piper-plus: &lt;field&gt;: out-of-range</c>.
    /// </exception>
    internal static int? Read(JsonElement? value, string field)
    {
        if (value is not { } element || element.ValueKind == JsonValueKind.Null)
        {
            return null;
        }

        string raw = element.GetRawText();
        if (element.ValueKind != JsonValueKind.Number
            || raw.IndexOfAny(['.', 'e', 'E']) >= 0)
        {
            throw new FormatException(
                $"piper-plus: {field}: wrong-dtype (got {raw}, expected a JSON integer >= 0)");
        }

        if (!element.TryGetInt64(out long id) || id < 0 || id > int.MaxValue)
        {
            throw new FormatException(
                $"piper-plus: {field}: out-of-range (got {raw}, expected an integer from 0 to "
                + int.MaxValue.ToString(CultureInfo.InvariantCulture) + ")");
        }

        return (int)id;
    }
}
