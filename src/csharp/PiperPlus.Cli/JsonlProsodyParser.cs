using System.Text.Json;

namespace PiperPlus.Cli;

/// <summary>
/// Decodes the JSONL <c>prosody_features</c> field (Issue #1086,
/// <c>docs/spec/inference-input-contract.toml</c> <c>[prosody_features.jsonl]</c>).
/// <para>
/// Each element is an object <c>{"a1":..,"a2":..,"a3":..}</c> (unknown keys
/// ignored), an array <c>[a1, a2, a3]</c> of exactly three integers, or
/// <c>null</c> (= <c>[0, 0, 0]</c>); the forms may be mixed within one line.
/// The element count must equal the <c>phoneme_ids</c> count. A missing field
/// or <c>null</c> means "no prosody".
/// </para>
/// </summary>
internal static class JsonlProsodyParser
{
    internal const string ErrorPrefix = "piper-plus: prosody_features: ";

    private static readonly string[] S_keys = ["a1", "a2", "a3"];

    /// <summary>
    /// Decodes the field of a <c>phoneme_ids</c> line into a flat
    /// <c>[T * 3]</c> array, or <c>null</c> when the line carries no prosody.
    /// </summary>
    /// <exception cref="FormatException">
    /// The field breaks the contract; the message starts with
    /// <see cref="ErrorPrefix"/> and names the error code.
    /// </exception>
    internal static long[]? FromUtterance(JsonlUtterance utterance)
    {
        if (utterance.ProsodyFeatures is not { } field || field.ValueKind == JsonValueKind.Null)
        {
            return null;
        }

        if (field.ValueKind != JsonValueKind.Array)
        {
            throw Error("not-a-list", $"expected an array or null, got {field.ValueKind}");
        }

        int phonemeCount = utterance.PhonemeIds is { ValueKind: JsonValueKind.Array } ids ? ids.GetArrayLength() : 0;
        int count = field.GetArrayLength();
        if (count != phonemeCount)
        {
            throw Error("wrong-shape-time-dim", $"{count} elements for {phonemeCount} phoneme_ids");
        }

        var flat = new long[count * 3];
        int i = 0;
        foreach (JsonElement element in field.EnumerateArray())
        {
            switch (element.ValueKind)
            {
                case JsonValueKind.Null:
                    break;
                case JsonValueKind.Object:
                    for (int k = 0; k < 3; k++)
                    {
                        if (!element.TryGetProperty(S_keys[k], out JsonElement value))
                        {
                            throw Error("invalid-element", $"element {i} lacks \"{S_keys[k]}\"");
                        }

                        flat[(i * 3) + k] = Integer(value, i);
                    }

                    break;
                case JsonValueKind.Array:
                    int length = element.GetArrayLength();
                    if (length != 3)
                    {
                        throw Error("wrong-shape-feature-dim", $"element {i} has {length} values, expected 3");
                    }

                    int j = 0;
                    foreach (JsonElement value in element.EnumerateArray())
                    {
                        flat[(i * 3) + j++] = Integer(value, i);
                    }

                    break;
                default:
                    throw Error(
                        "invalid-element",
                        $"element {i} is {element.ValueKind}, expected an object, [a1, a2, a3] or null");
            }

            i++;
        }

        return flat;
    }

    private static long Integer(JsonElement value, int index)
    {
        if (value.ValueKind == JsonValueKind.Number && value.TryGetInt64(out long n))
        {
            return n;
        }

        // A JSON integer outside int64 is out-of-range (B-2, case prosody-2p63);
        // a fraction, an exponent or another type stays invalid-element.
        string raw = value.GetRawText();
        return value.ValueKind == JsonValueKind.Number && raw.IndexOfAny(['.', 'e', 'E']) < 0
            ? throw Error("out-of-range", $"element {index} has {raw}, outside int64")
            : throw Error("invalid-element", $"element {index} has a non-integer value {raw}");
    }

    private static FormatException Error(string code, string details) =>
        new($"{ErrorPrefix}{code} ({details})");
}
