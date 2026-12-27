using System.Globalization;
using System.Text;
using System.Text.Json;

namespace PiperPlus.Cli;

/// <summary>
/// Reads the JSONL input lines and checks the fields the CLI feeds, so that
/// an invalid line stops the CLI before any synthesis with one
/// <c>piper-plus: &lt;field&gt;: &lt;code&gt; (...)</c> line
/// (<c>docs/spec/inference-input-contract.toml</c> <c>[jsonl]</c> and
/// <c>[phoneme_ids.jsonl]</c>, <c>docs/spec/onnx-io-signature.toml</c>
/// <c>[runtime_feed.jsonl_speaker_embedding]</c>; shared cases
/// <c>tests/fixtures/onnx_io_kinds/invalid_input_cases.json</c>).
/// <para>
/// The errors are <see cref="FormatException"/>s whose message is the line
/// without the <c>[JSONL line N]</c> suffix (<see cref="LineSuffix"/>), which
/// the caller appends.
/// </para>
/// </summary>
internal static class JsonlInput
{
    private static readonly UTF8Encoding S_strictUtf8 = new(encoderShouldEmitUTF8Identifier: false, throwOnInvalidBytes: true);

    /// <summary>
    /// The suffix of an error found on a JSONL line: <c> [JSONL line N]</c>,
    /// N the physical stdin line counted from 1 with blank lines included
    /// (<c>[jsonl]</c> <c>line_suffix</c> / <c>line_number</c>).
    /// </summary>
    /// <param name="line">The physical line.</param>
    /// <returns>The suffix, with its leading space.</returns>
    internal static string LineSuffix(int line) =>
        string.Create(CultureInfo.InvariantCulture, $" [JSONL line {line}]");

    /// <summary>
    /// The lines of <paramref name="stdin"/> with their physical numbers,
    /// each decoded as UTF-8 (a leading byte order mark dropped, a trailing
    /// <c>\r</c> dropped). A line that is not UTF-8 comes with
    /// <c>Text</c> <c>null</c> and its error, so that the caller stops at
    /// that line and not at an earlier one that shares its buffer.
    /// </summary>
    /// <param name="stdin">The CLI's stdin.</param>
    /// <returns>(physical line, text or <c>null</c>, the invalid-utf8 error or <c>null</c>).</returns>
    internal static IEnumerable<(int Line, string? Text, string? Error)> ReadLines(Stream stdin)
    {
        var buffer = new MemoryStream();
        int number = 0;
        int b;
        bool first = true;
        while (true)
        {
            b = stdin.ReadByte();
            if (b == '\n' || (b < 0 && buffer.Length > 0))
            {
                number++;
                yield return Decode(buffer, number, first);
                first = false;
                buffer.SetLength(0);
            }

            if (b < 0)
            {
                yield break;
            }

            if (b != '\n')
            {
                buffer.WriteByte((byte)b);
            }
        }
    }

    /// <summary>
    /// Parses one JSONL line into a <see cref="JsonlUtterance"/>.
    /// </summary>
    /// <param name="line">The text of the line.</param>
    /// <returns>The line's fields.</returns>
    /// <exception cref="FormatException">
    /// <c>piper-plus: jsonl: invalid-json</c> (not JSON),
    /// <c>piper-plus: jsonl: wrong-dtype</c> (the top level is not an
    /// object), or <c>piper-plus: &lt;field&gt;: wrong-dtype</c> (a string
    /// field such as <c>text</c> of another JSON type).
    /// </exception>
    internal static JsonlUtterance Parse(string line)
    {
        JsonValueKind kind;
        try
        {
            using JsonDocument doc = JsonDocument.Parse(line, new JsonDocumentOptions
            {
                CommentHandling = JsonCommentHandling.Skip,
                AllowTrailingCommas = true,
            });
            kind = doc.RootElement.ValueKind;
        }
        catch (JsonException ex)
        {
            throw new FormatException($"piper-plus: jsonl: invalid-json ({OneLine(ex.Message)})");
        }

        if (kind != JsonValueKind.Object)
        {
            throw new FormatException(
                $"piper-plus: jsonl: wrong-dtype (the line is {JsonTypeName(kind)}, expected an object)");
        }

        try
        {
            return JsonSerializer.Deserialize(line, CliJsonContext.Default.JsonlUtterance)!;
        }
        catch (JsonException ex)
        {
            // A field kept as a .NET string (text, speaker, output_file) of
            // another JSON type: the field is named by the path ("$.text").
            string field = "jsonl";
            if (ex.Path is { Length: > 2 } path && path.StartsWith("$.", StringComparison.Ordinal))
            {
                string rest = path[2..];
                int end = rest.IndexOfAny(['.', '[']);
                field = end >= 0 ? rest[..end] : rest;
            }

            throw new FormatException($"piper-plus: {field}: wrong-dtype ({OneLine(ex.Message)})");
        }
    }

    /// <summary>
    /// A line's <c>phoneme_ids</c> (<c>[phoneme_ids.jsonl]</c>): an array of
    /// JSON integers, each in <c>[0, <paramref name="upperBound"/>)</c>.
    /// </summary>
    /// <param name="value">The raw field.</param>
    /// <param name="upperBound">
    /// The bound the ids must stay below
    /// (<see cref="Core.Config.PiperConfig.PhonemeIdUpperBound"/>), or <c>null</c> for none.
    /// </param>
    /// <returns>The ids.</returns>
    /// <exception cref="FormatException">
    /// <c>missing</c> (no key, <c>null</c>), <c>wrong-dtype</c> (not an array,
    /// an element that is not a JSON integer), <c>out-of-range</c> (outside
    /// int64, negative, at or above the bound) or <c>empty</c> (<c>[]</c>).
    /// </exception>
    internal static long[] PhonemeIds(JsonElement? value, long? upperBound)
    {
        const string prefix = "piper-plus: phoneme_ids: ";
        if (value is not { } field || field.ValueKind == JsonValueKind.Null)
        {
            throw new FormatException($"{prefix}missing (the line has neither phoneme_ids nor text)");
        }

        if (field.ValueKind != JsonValueKind.Array)
        {
            throw new FormatException(
                $"{prefix}wrong-dtype (got {JsonTypeName(field.ValueKind)}, expected an array of JSON integers)");
        }

        var ids = new long[field.GetArrayLength()];
        int i = 0;
        foreach (JsonElement element in field.EnumerateArray())
        {
            string raw = element.GetRawText();
            if (element.ValueKind != JsonValueKind.Number || raw.IndexOfAny(['.', 'e', 'E']) >= 0)
            {
                throw new FormatException(
                    string.Create(CultureInfo.InvariantCulture, $"{prefix}wrong-dtype (element {i} is {raw}, expected a JSON integer)"));
            }

            if (!element.TryGetInt64(out long id))
            {
                throw new FormatException(
                    string.Create(CultureInfo.InvariantCulture, $"{prefix}out-of-range (element {i} is {raw}, outside int64)"));
            }

            if (id < 0 || (upperBound is long bound && id >= bound))
            {
                string range = upperBound is long b ? $"from 0 to {b - 1}" : ">= 0";
                throw new FormatException(
                    string.Create(CultureInfo.InvariantCulture, $"{prefix}out-of-range (element {i} is {id}, expected an id {range})"));
            }

            ids[i++] = id;
        }

        if (ids.Length == 0)
        {
            throw new FormatException($"{prefix}empty (the line's phoneme_ids is [])");
        }

        return ids;
    }

    /// <summary>
    /// A line's <c>speaker_embedding</c>
    /// (<c>[runtime_feed.jsonl_speaker_embedding]</c>): a flat array of finite
    /// JSON numbers (not booleans), each finite as a float32. The width is
    /// not checked here: the session checks it against the graph, and an
    /// empty array is <c>wrong-dim</c> there.
    /// </summary>
    /// <param name="value">The raw field.</param>
    /// <returns>The values, or <c>null</c> when the key is missing or <c>null</c>.</returns>
    /// <exception cref="FormatException"><c>piper-plus: speaker_embedding: wrong-dtype (...)</c>.</exception>
    internal static float[]? SpeakerEmbedding(JsonElement? value)
    {
        const string prefix = "piper-plus: speaker_embedding: wrong-dtype";
        if (value is not { } field || field.ValueKind == JsonValueKind.Null)
        {
            return null;
        }

        if (field.ValueKind != JsonValueKind.Array)
        {
            throw new FormatException(
                $"{prefix} (got {JsonTypeName(field.ValueKind)}, expected an array of finite numbers)");
        }

        var values = new float[field.GetArrayLength()];
        int i = 0;
        foreach (JsonElement element in field.EnumerateArray())
        {
            if (element.ValueKind != JsonValueKind.Number)
            {
                throw new FormatException(
                    string.Create(CultureInfo.InvariantCulture, $"{prefix} (element {i} is {JsonTypeName(element.ValueKind)}, expected a finite number)"));
            }

            // 1e400 is no double, 1e39 no float32: neither is finite here.
            if (!element.TryGetDouble(out double d) || !float.IsFinite((float)d))
            {
                throw new FormatException(
                    string.Create(CultureInfo.InvariantCulture, $"{prefix} (element {i} is {element.GetRawText()}, not a finite float32)"));
            }

            values[i++] = (float)d;
        }

        return values;
    }

    private static (int Line, string? Text, string? Error) Decode(MemoryStream buffer, int number, bool first)
    {
        ReadOnlySpan<byte> bytes = buffer.GetBuffer().AsSpan(0, (int)buffer.Length);
        if (first && bytes.StartsWith((ReadOnlySpan<byte>)[0xEF, 0xBB, 0xBF]))
        {
            bytes = bytes[3..];
        }

        if (bytes.Length > 0 && bytes[^1] == '\r')
        {
            bytes = bytes[..^1];
        }

        try
        {
            return (number, S_strictUtf8.GetString(bytes), null);
        }
        catch (DecoderFallbackException ex)
        {
            return (number, null, $"piper-plus: jsonl: invalid-utf8 ({OneLine(ex.Message)})");
        }
    }

    private static string JsonTypeName(JsonValueKind kind) => kind switch
    {
        JsonValueKind.Object => "an object",
        JsonValueKind.Array => "an array",
        JsonValueKind.String => "a string",
        JsonValueKind.Number => "a number",
        JsonValueKind.True or JsonValueKind.False => "a boolean",
        JsonValueKind.Null => "null",
        _ => kind.ToString(),
    };

    private static string OneLine(string message) => message.ReplaceLineEndings(" ");
}
