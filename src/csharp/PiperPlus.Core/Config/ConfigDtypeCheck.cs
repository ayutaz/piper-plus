// The JSON types of the config.json values the runtimes synthesize with
// (docs/spec/inference-input-contract.toml [config_file.wrong_dtype]); the
// same rule as the training-side reference
// (src/python/piper_train/ort_utils.py check_config_dtypes).

using System.Globalization;
using System.Numerics;
using System.Text;
using System.Text.Json;

namespace PiperPlus.Core.Config;

/// <summary>
/// Checks config.json, read as a <see cref="JsonDocument"/>, before it is
/// deserialized: the keys some runtime synthesizes with, in the contract's
/// order, the first wrong one reported.
/// </summary>
/// <remarks>
/// <list type="bullet">
///   <item><description><c>audio</c> an object; <c>audio.sample_rate</c> an integer &gt;= 1; <c>audio.hop_size</c> an integer (0 and below fall back to 256).</description></item>
///   <item><description><c>inference</c> an object; <c>noise_scale</c> / <c>length_scale</c> / <c>noise_w</c> / <c>noise_scale_w</c> numbers (an integer is a number).</description></item>
///   <item><description><c>num_speakers</c> / <c>num_languages</c> / <c>num_symbols</c> integers &gt;= 0.</description></item>
///   <item><description><c>speaker_id_map</c> / <c>language_id_map</c> objects of integers &gt;= 0.</description></item>
///   <item><description><c>phoneme_id_map</c> an object of arrays of integers &gt;= 0; <c>phoneme_map</c> an object of arrays of strings.</description></item>
/// </list>
/// Every integer is at most 2^31 - 1. A boolean is never a number, and a
/// number written with a fraction or an exponent (<c>2.0</c>) is not an
/// integer. A checked key whose value is null is the absent key; a null map
/// value or array element is wrong-dtype. Keys match exactly; any other key
/// (<c>espeak</c>, <c>prosody_*</c>, <c>piper_version</c>, ...) is not looked at.
/// </remarks>
internal static class ConfigDtypeCheck
{
    /// <summary>The largest integer a checked key may hold (2^31 - 1).</summary>
    internal const long IntMax = int.MaxValue;

    private static readonly string[] S_scaleKeys = ["noise_scale", "length_scale", "noise_w", "noise_scale_w"];

    /// <summary>
    /// The first wrong value of <paramref name="root"/> (a JSON object), as
    /// <c>wrong-dtype (&lt;keypath&gt; is &lt;type&gt;, expected &lt;type&gt;)</c>
    /// or <c>out-of-range (&lt;keypath&gt; is &lt;value&gt;, expected &lt;range&gt;)</c>,
    /// or <c>null</c> when every checked value has its type.
    /// </summary>
    /// <param name="root">The config's top-level object.</param>
    /// <returns>The error, without the <c>piper-plus: config: </c> prefix, or <c>null</c>.</returns>
    internal static string? FirstError(JsonElement root)
    {
        if (ObjectOrAbsent(root, "audio", "audio", out JsonElement audio) is { } audioError)
        {
            return audioError;
        }

        if (audio.ValueKind == JsonValueKind.Object)
        {
            string? error = IntegerOrAbsent(audio, "sample_rate", "audio.sample_rate", 1)
                ?? IntegerOrAbsent(audio, "hop_size", "audio.hop_size", null);
            if (error is not null)
            {
                return error;
            }
        }

        if (ObjectOrAbsent(root, "inference", "inference", out JsonElement inference) is { } inferenceError)
        {
            return inferenceError;
        }

        if (inference.ValueKind == JsonValueKind.Object)
        {
            foreach (string key in S_scaleKeys)
            {
                if (inference.TryGetProperty(key, out JsonElement value)
                    && value.ValueKind is not (JsonValueKind.Null or JsonValueKind.Number))
                {
                    return WrongDtype("inference." + key, value, "number");
                }
            }
        }

        foreach (string key in new[] { "num_speakers", "num_languages", "num_symbols" })
        {
            if (IntegerOrAbsent(root, key, key, 0) is { } error)
            {
                return error;
            }
        }

        foreach (string key in new[] { "speaker_id_map", "language_id_map" })
        {
            if (ObjectOrAbsent(root, key, key, out JsonElement map) is { } mapError)
            {
                return mapError;
            }

            if (map.ValueKind != JsonValueKind.Object)
            {
                continue;
            }

            foreach (JsonProperty entry in map.EnumerateObject())
            {
                if (Integer(entry.Value, MapKeyPath(key, entry.Name), 0) is { } error)
                {
                    return error;
                }
            }
        }

        foreach ((string key, JsonValueKind element) in new[]
        {
            ("phoneme_id_map", JsonValueKind.Number),
            ("phoneme_map", JsonValueKind.String),
        })
        {
            if (ObjectOrAbsent(root, key, key, out JsonElement table) is { } tableError)
            {
                return tableError;
            }

            if (table.ValueKind != JsonValueKind.Object)
            {
                continue;
            }

            foreach (JsonProperty entry in table.EnumerateObject())
            {
                string path = MapKeyPath(key, entry.Name);
                if (entry.Value.ValueKind != JsonValueKind.Array)
                {
                    return WrongDtype(path, entry.Value, "array");
                }

                int i = 0;
                foreach (JsonElement value in entry.Value.EnumerateArray())
                {
                    string itemPath = path + "[" + i.ToString(CultureInfo.InvariantCulture) + "]";
                    string? error = element == JsonValueKind.Number
                        ? Integer(value, itemPath, 0)
                        : StringValue(value, itemPath);
                    if (error is not null)
                    {
                        return error;
                    }

                    i++;
                }
            }
        }

        return null;
    }

    /// <summary>
    /// The JSON type name the wrong-dtype line gives a value: <c>null</c> /
    /// <c>boolean</c> / <c>integer</c> (a number written without a fraction
    /// or an exponent) / <c>number</c> / <c>string</c> / <c>array</c> /
    /// <c>object</c>.
    /// </summary>
    /// <param name="value">The value.</param>
    /// <returns>The type name.</returns>
    internal static string JsonTypeName(JsonElement value) => value.ValueKind switch
    {
        JsonValueKind.Null => "null",
        JsonValueKind.True or JsonValueKind.False => "boolean",
        JsonValueKind.Number => IsIntegerText(value) ? "integer" : "number",
        JsonValueKind.String => "string",
        JsonValueKind.Array => "array",
        _ => "object",
    };

    /// <summary>
    /// <c>parent["key"]</c>: the map key as a JSON string, escaping only
    /// <c>"</c>, <c>\</c> and U+0000 to U+001F (<c>\b \f \n \r \t</c>, others
    /// <c>\u00xx</c> in lowercase hex); every other character as is.
    /// </summary>
    /// <param name="parent">The map's keypath.</param>
    /// <param name="key">The map key.</param>
    /// <returns>The keypath of the entry.</returns>
    internal static string MapKeyPath(string parent, string key)
    {
        var builder = new StringBuilder(parent.Length + key.Length + 4);
        builder.Append(parent).Append("[\"");
        foreach (char ch in key)
        {
            switch (ch)
            {
                case '"':
                    builder.Append("\\\"");
                    break;
                case '\\':
                    builder.Append("\\\\");
                    break;
                case '\b':
                    builder.Append("\\b");
                    break;
                case '\f':
                    builder.Append("\\f");
                    break;
                case '\n':
                    builder.Append("\\n");
                    break;
                case '\r':
                    builder.Append("\\r");
                    break;
                case '\t':
                    builder.Append("\\t");
                    break;
                case < ' ':
                    builder.Append("\\u").Append(((int)ch).ToString("x4", CultureInfo.InvariantCulture));
                    break;
                default:
                    builder.Append(ch);
                    break;
            }
        }

        return builder.Append("\"]").ToString();
    }

    /// <summary>Whether a JSON number is written without a fraction or an exponent.</summary>
    private static bool IsIntegerText(JsonElement number) =>
        number.GetRawText().AsSpan().IndexOfAny('.', 'e', 'E') < 0;

    /// <summary>
    /// An error when <paramref name="parent"/>'s <paramref name="key"/> is
    /// neither absent, null nor an object; <paramref name="value"/> is the
    /// object, or the default when absent or null.
    /// </summary>
    private static string? ObjectOrAbsent(JsonElement parent, string key, string path, out JsonElement value)
    {
        if (!parent.TryGetProperty(key, out value) || value.ValueKind == JsonValueKind.Null)
        {
            value = default;
            return null;
        }

        return value.ValueKind == JsonValueKind.Object ? null : WrongDtype(path, value, "object");
    }

    /// <summary>An error when <paramref name="parent"/>'s <paramref name="key"/> is there, not null and not an integer in range.</summary>
    private static string? IntegerOrAbsent(JsonElement parent, string key, string path, long? minimum) =>
        parent.TryGetProperty(key, out JsonElement value) && value.ValueKind != JsonValueKind.Null
            ? Integer(value, path, minimum)
            : null;

    /// <summary>
    /// An error unless <paramref name="value"/> is an integer in
    /// [<paramref name="minimum"/>, <see cref="IntMax"/>] (no lower bound for
    /// <c>null</c>).
    /// </summary>
    private static string? Integer(JsonElement value, string path, long? minimum)
    {
        if (value.ValueKind != JsonValueKind.Number || !IsIntegerText(value))
        {
            return WrongDtype(path, value, "integer");
        }

        // The written digits, with no limit on their count, read the same in every culture.
        BigInteger number = BigInteger.Parse(value.GetRawText(), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture);
        if (number <= IntMax && (minimum is not { } min || number >= min))
        {
            return null;
        }

        string expected = minimum is { } lower
            ? lower.ToString(CultureInfo.InvariantCulture) + " to " + IntMax.ToString(CultureInfo.InvariantCulture)
            : "at most " + IntMax.ToString(CultureInfo.InvariantCulture);
        return "out-of-range (" + path + " is " + number.ToString(CultureInfo.InvariantCulture)
            + ", expected " + expected + ")";
    }

    /// <summary>An error unless <paramref name="value"/> is a string.</summary>
    private static string? StringValue(JsonElement value, string path) =>
        value.ValueKind == JsonValueKind.String ? null : WrongDtype(path, value, "string");

    private static string WrongDtype(string path, JsonElement value, string expected) =>
        "wrong-dtype (" + path + " is " + JsonTypeName(value) + ", expected " + expected + ")";
}
