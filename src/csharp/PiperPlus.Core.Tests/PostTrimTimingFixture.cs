// Shared by PiperPlus.Core.Tests and PiperPlus.Cli.Tests (source-linked):
// the cases of tests/fixtures/phoneme_timing/post_trim_offset_cases.json
// (docs/spec/phoneme-timing-contract.toml [calculation.post_trim_offset],
// Issue #1447) and a model that returns a case's audio length and durations.

using System.Text;
using System.Text.Json;

namespace PiperPlus.Core.Tests;

/// <summary>One expected timing entry of a case.</summary>
/// <param name="PhonemeId">The phoneme id of the entry.</param>
/// <param name="StartMs">Start in ms of the delivered audio.</param>
/// <param name="EndMs">End in ms of the delivered audio.</param>
/// <param name="DurationMs">End minus start.</param>
internal sealed record PostTrimTimingEntry(long PhonemeId, double StartMs, double EndMs, double DurationMs);

/// <summary>One case of the fixture.</summary>
internal sealed record PostTrimTimingCase(
    string Name,
    long[] PhonemeIds,
    float[] Durations,
    int SampleRate,
    int HopLength,
    long UnitOffsetSamples,
    long[] PhonemeIdsFed,
    bool WasPadded,
    int ModelAudioSamples,
    int FrontTrimSamples,
    int UnitAudioSamples,
    IReadOnlyList<PostTrimTimingEntry> Entries)
{
    /// <summary>The offset of the unit in ms (earlier audio and the Strategy C pad).</summary>
    internal double UnitOffsetMs => (double)UnitOffsetSamples / SampleRate * 1000.0;
}

/// <summary>Reads the fixture and builds the model of a case.</summary>
internal static class PostTrimTimingFixture
{
    internal const string RelativePath = "tests/fixtures/phoneme_timing/post_trim_offset_cases.json";

    private const int FloatElemType = 1;
    private const int Int64ElemType = 7;

    private static readonly Lazy<(double Tolerance, IReadOnlyList<PostTrimTimingCase> Cases)> S_fixture = new(Load);

    /// <summary>The fixture's tolerance in ms.</summary>
    internal static double ToleranceMs => S_fixture.Value.Tolerance;

    /// <summary>Every case, in file order.</summary>
    internal static IReadOnlyList<PostTrimTimingCase> Cases => S_fixture.Value.Cases;

    /// <summary>The case named <paramref name="name"/>.</summary>
    internal static PostTrimTimingCase Case(string name) => Cases.Single(c => c.Name == name);

    /// <summary>The name a config built by <see cref="ConfigJson"/> gives an id.</summary>
    internal static string PhonemeName(long id) => id switch
    {
        0 => "_",
        1 => "^",
        2 => "$",
        _ => "p" + id.ToString(System.Globalization.CultureInfo.InvariantCulture),
    };

    /// <summary>
    /// A config for <paramref name="c"/>: its sample rate and hop, and a
    /// <c>phoneme_id_map</c> naming every id 0..max of the case
    /// (<see cref="PhonemeName"/>).
    /// </summary>
    internal static string ConfigJson(PostTrimTimingCase c)
    {
        long max = c.PhonemeIdsFed.Max();
        var map = new StringBuilder();
        for (long id = 0; id <= max; id++)
        {
            if (id > 0)
            {
                map.Append(", ");
            }

            map.Append('"').Append(PhonemeName(id)).Append("\": [").Append(id).Append(']');
        }

        return "{\"audio\": {\"sample_rate\": " + c.SampleRate + ", \"hop_size\": " + c.HopLength + "}, "
            + "\"phoneme_type\": \"multilingual\", \"num_symbols\": " + (max + 1) + ", \"num_speakers\": 1, "
            + "\"phoneme_id_map\": {" + map + "}}";
    }

    /// <summary>
    /// An ONNX model with the inputs <c>input</c> (int64 <c>[1, n]</c>),
    /// <c>input_lengths</c> (int64 <c>[1]</c>) and <c>scales</c> (float
    /// <c>[3]</c>) that returns, whatever it is fed, <c>output</c> = float
    /// <c>[1, 1, model_audio_samples]</c> and <c>durations</c> = the case's
    /// durations (float <c>[1, len]</c>): the model the fixture describes.
    /// </summary>
    internal static byte[] ModelBytes(PostTrimTimingCase c)
    {
        var audio = new float[c.ModelAudioSamples];
        for (int i = 0; i < audio.Length; i++)
        {
            audio[i] = 0.25f * MathF.Sin(i * 0.05f);
        }

        byte[] graph = Concat(
            Msg(1, Node("audio_const", "output")),
            Msg(1, Node("durations_const", "durations")),
            Str(2, "post_trim_timing"),
            Msg(5, FloatTensor("audio_const", [1, 1, audio.Length], audio)),
            Msg(5, FloatTensor("durations_const", [1, c.Durations.Length], c.Durations)),
            Msg(11, ValueInfo("input", Int64ElemType, 1L, "n")),
            Msg(11, ValueInfo("input_lengths", Int64ElemType, 1L)),
            Msg(11, ValueInfo("scales", FloatElemType, 3L)),
            Msg(12, ValueInfo("output", FloatElemType, 1L, 1L, (long)audio.Length)),
            Msg(12, ValueInfo("durations", FloatElemType, 1L, (long)c.Durations.Length)));
        byte[] opset = Concat(Str(1, string.Empty), Varint(2, 13));
        return Concat(Varint(1, 7), Msg(8, opset), Msg(7, graph));
    }

    private static (double Tolerance, IReadOnlyList<PostTrimTimingCase> Cases) Load()
    {
        string path = Path.Join([RepoRoot(), .. RelativePath.Split('/')]);
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(path));
        JsonElement root = doc.RootElement;
        var cases = new List<PostTrimTimingCase>();
        foreach (JsonElement c in root.GetProperty("cases").EnumerateArray())
        {
            JsonElement inputs = c.GetProperty("inputs");
            JsonElement expected = c.GetProperty("expected");
            cases.Add(new PostTrimTimingCase(
                c.GetProperty("name").GetString()!,
                Longs(inputs.GetProperty("phoneme_ids")),
                [.. inputs.GetProperty("durations").EnumerateArray().Select(v => (float)v.GetDouble())],
                inputs.GetProperty("sample_rate").GetInt32(),
                inputs.GetProperty("hop_length").GetInt32(),
                inputs.GetProperty("unit_offset_samples").GetInt64(),
                Longs(expected.GetProperty("phoneme_ids_fed")),
                expected.GetProperty("was_padded").GetBoolean(),
                expected.GetProperty("model_audio_samples").GetInt32(),
                expected.GetProperty("front_trim_samples").GetInt32(),
                expected.GetProperty("unit_audio_samples").GetInt32(),
                [.. expected.GetProperty("entries").EnumerateArray().Select(e => new PostTrimTimingEntry(
                    e.GetProperty("phoneme_id").GetInt64(),
                    e.GetProperty("start_ms").GetDouble(),
                    e.GetProperty("end_ms").GetDouble(),
                    e.GetProperty("duration_ms").GetDouble()))]));
        }

        return (root.GetProperty("tolerance_ms").GetDouble(), cases);
    }

    private static string RepoRoot()
    {
        DirectoryInfo? d = new(AppContext.BaseDirectory);
        while (d is not null && !File.Exists(Path.Join([d.FullName, .. RelativePath.Split('/')])))
        {
            d = d.Parent;
        }

        return d?.FullName ?? throw new InvalidOperationException(RelativePath + " not found above " + AppContext.BaseDirectory);
    }

    private static long[] Longs(JsonElement array) => [.. array.EnumerateArray().Select(v => v.GetInt64())];

    private static byte[] Node(string input, string output)
        => Concat(Str(1, input), Str(2, output), Str(3, output + "_identity"), Str(4, "Identity"));

    private static byte[] FloatTensor(string name, long[] dims, float[] values)
    {
        var raw = new byte[values.Length * sizeof(float)];
        for (int i = 0; i < values.Length; i++)
        {
            BitConverter.TryWriteBytes(raw.AsSpan(i * sizeof(float)), values[i]);
        }

        if (!BitConverter.IsLittleEndian)
        {
            throw new PlatformNotSupportedException("ONNX raw_data is little-endian");
        }

        return Concat([.. dims.Select(d => Varint(1, d)), Varint(2, FloatElemType), Str(8, name), Msg(9, raw)]);
    }

    /// <summary>A ValueInfoProto; a dim is a <see cref="long"/> or a symbolic <see cref="string"/>.</summary>
    private static byte[] ValueInfo(string name, int elemType, params object[] dims)
    {
        byte[] shape = Concat([.. dims.Select(d => d is string s ? Msg(1, Str(2, s)) : Msg(1, Varint(1, (long)d)))]);
        byte[] tensor = Concat(Varint(1, elemType), Msg(2, shape));
        return Concat(Str(1, name), Msg(2, Msg(1, tensor)));
    }

    private static byte[] Varint(int field, long value) => Concat(Key(field, 0), Raw((ulong)value));

    private static byte[] Str(int field, string value) => Msg(field, Encoding.UTF8.GetBytes(value));

    private static byte[] Msg(int field, byte[] body) => Concat(Key(field, 2), Raw((ulong)body.Length), body);

    private static byte[] Key(int field, int wireType) => Raw((ulong)((field << 3) | wireType));

    private static byte[] Raw(ulong value)
    {
        var bytes = new List<byte>();
        do
        {
            byte b = (byte)(value & 0x7F);
            value >>= 7;
            bytes.Add(value == 0 ? b : (byte)(b | 0x80));
        }
        while (value != 0);
        return [.. bytes];
    }

    private static byte[] Concat(params byte[][] parts) => [.. parts.SelectMany(p => p)];
}
