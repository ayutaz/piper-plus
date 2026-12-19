using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using PiperPlus.Core.Phonemize;
using Xunit;

namespace PiperPlus.Cli.Tests;

/// <summary>
/// The shared <c>[[ phonemes ]]</c> contract (Issue #1087).
/// <para>
/// Reads <c>tests/fixtures/phoneme_input/inline_cases.json</c>, which the C#,
/// C++, Go and Python runtimes all read: the segments of
/// <see cref="InlinePhonemeParser"/>, the token IDs of
/// <see cref="RawPhonemeParser"/>, and the utterance IDs of
/// <see cref="InlinePhonemeAssembler"/> with stub G2Ps shaped like the
/// Japanese (OpenJTalk) and multilingual phonemizers, and the IDs of one
/// <c>--raw-phonemes</c> line (Issues #1015, #1088).
/// </para>
/// </summary>
public sealed class InlinePhonemeContractTests
{
    private static readonly Lazy<JsonDocument> S_fixture = new(LoadFixture);

    private static JsonElement Root => S_fixture.Value.RootElement;

    public static TheoryData<string> ParseCaseNames() => Names("parse_cases");

    public static TheoryData<string> TokenCaseNames() => Names("token_cases");

    public static TheoryData<string> AssemblyCaseNames() => Names("assembly_cases");

    public static TheoryData<string> RawCaseNames() => Names("raw_cases");

    [Theory]
    [MemberData(nameof(ParseCaseNames))]
    public void Parse_MatchesFixture(string name)
    {
        JsonElement c = Case("parse_cases", name);
        var expected = c.GetProperty("segments").EnumerateArray()
            .Select(s => new TextOrPhonemes(
                s.GetProperty("phonemes").GetBoolean(),
                s.GetProperty("text").GetString()!))
            .ToList();

        Assert.Equal(expected, InlinePhonemeParser.Parse(c.GetProperty("input").GetString()));
    }

    [Theory]
    [MemberData(nameof(TokenCaseNames))]
    public void RawTokens_MatchFixture(string name)
    {
        JsonElement c = Case("token_cases", name);
        Dictionary<string, int[]> map = Map(c.GetProperty("map").GetString()!);

        Assert.Equal(
            Ids(c.GetProperty("ids")),
            RawPhonemeParser.Parse(c.GetProperty("phonemes").GetString(), map));
    }

    [Theory]
    [MemberData(nameof(AssemblyCaseNames))]
    public void Assembly_MatchesFixture(string name)
    {
        JsonElement c = Case("assembly_cases", name);
        string layout = c.GetProperty("layout").GetString()!;
        Dictionary<string, int[]> map = LayoutMap(layout);
        IPhonemizer phonemizer = Phonemizer(layout);

        (long[] ids, _) = InlinePhonemeAssembler.EncodeText(
            c.GetProperty("input").GetString()!, phonemizer, map);

        Assert.Equal(Ids(c.GetProperty("ids")), ids);
    }

    /// <summary>
    /// The IDs the CLI synthesizes for one <c>--raw-phonemes</c> line: framed
    /// in the model's layout, not the bare token IDs (Issue #1015).
    /// </summary>
    [Theory]
    [MemberData(nameof(RawCaseNames))]
    public void RawLine_MatchesFixture(string name)
    {
        JsonElement c = Case("raw_cases", name);
        string layout = c.GetProperty("layout").GetString()!;
        Dictionary<string, int[]> map = LayoutMap(layout);

        Assert.Equal(
            Ids(c.GetProperty("ids")),
            InlinePhonemeAssembler.EncodeRawLine(
                c.GetProperty("phonemes").GetString()!, map, trainingLayout: layout == "multilingual"));
    }

    /// <summary>
    /// A <c>--raw-phonemes</c> line reads like an input that is only
    /// <c>[[ line ]]</c> (the fixture's <c>rules.raw</c>).
    /// </summary>
    [Theory]
    [MemberData(nameof(RawCaseNames))]
    public void RawLine_IsTheSameAsBracketsAlone(string name)
    {
        JsonElement c = Case("raw_cases", name);
        string layout = c.GetProperty("layout").GetString()!;

        (long[] ids, _) = InlinePhonemeAssembler.EncodeText(
            "[[ " + c.GetProperty("phonemes").GetString() + " ]]", Phonemizer(layout), LayoutMap(layout));

        Assert.Equal(Ids(c.GetProperty("ids")), ids);
    }

    /// <summary>
    /// A <c>^</c> / <c>$</c> / <c>?</c> written in <c>[[ ]]</c> with text
    /// around it, multilingual layout. The IDs are what <c>PiperVoice</c>
    /// gives for the same input with the fixture's stub G2P: only a
    /// <c>^</c> that starts the utterance and a <c>$</c> that ends it are
    /// dropped (the frame adds its own), and a <c>[[ ]]</c> at the end ends
    /// with the plain <c>$</c>.
    /// </summary>
    [Theory]
    [InlineData("ka? [[ o ? ]]", new long[] { 1, 0, 13, 0, 10, 0, 12, 0, 3, 0, 2 })]
    [InlineData("ka? [[ o $ ]]", new long[] { 1, 0, 13, 0, 10, 0, 12, 0, 2 })]
    [InlineData("ka [[ ^ o ]]", new long[] { 1, 0, 13, 0, 10, 0, 1, 0, 12, 0, 2 })]
    [InlineData("[[ ^ o ]] ka", new long[] { 1, 0, 12, 0, 13, 0, 10, 0, 2 })]
    [InlineData("[[ o $ ]] ka", new long[] { 1, 0, 12, 0, 2, 0, 13, 0, 10, 0, 2 })]
    [InlineData("[[ ^ o ]] [[ i $ ]]", new long[] { 1, 0, 12, 0, 11, 0, 2 })]
    [InlineData(" [[ ^ o $ ]] ", new long[] { 1, 0, 12, 0, 2 })]
    public void Multilingual_WrittenBosEos_MatchPiperVoice(string input, long[] expected)
    {
        (long[] ids, _) = InlinePhonemeAssembler.EncodeText(
            input, Phonemizer("multilingual"), LayoutMap("multilingual"));

        Assert.Equal(expected, ids);
    }

    public static TheoryData<string> RawBlankLineNames() => Names("raw_blank_lines");

    public static TheoryData<string> RawNonBlankLineNames() => Names("raw_non_blank_lines");

    /// <summary>
    /// An empty or white-space-only <c>--raw-phonemes</c> line is no
    /// utterance: the CLI skips it (<c>rules.raw</c>).
    /// </summary>
    [Theory]
    [MemberData(nameof(RawBlankLineNames))]
    public void RawBlankLine_IsSkipped(string name) =>
        Assert.True(InlinePhonemeAssembler.IsBlankRawLine(
            Case("raw_blank_lines", name).GetProperty("line").GetString()));

    /// <summary>A line with a character that is not white space is an utterance.</summary>
    [Theory]
    [MemberData(nameof(RawNonBlankLineNames))]
    public void RawNonBlankLine_IsAnUtterance(string name) =>
        Assert.False(InlinePhonemeAssembler.IsBlankRawLine(
            Case("raw_non_blank_lines", name).GetProperty("line").GetString()));

    private static Dictionary<string, int[]> LayoutMap(string layout) => Map(
        Root.GetProperty("layouts").GetProperty(layout).GetProperty("map").GetString()!);

    private static IPhonemizer Phonemizer(string layout) => layout switch
    {
        "openjtalk" => new OpenJTalkShapedPhonemizer(TextPhonemes(layout)),
        "multilingual" => new MultilingualShapedPhonemizer(TextPhonemes(layout)),
        _ => throw new InvalidOperationException("unknown layout " + layout),
    };

    private static TheoryData<string> Names(string section)
    {
        var data = new TheoryData<string>();
        foreach (JsonElement c in Root.GetProperty(section).EnumerateArray())
        {
            data.Add(c.GetProperty("name").GetString()!);
        }

        return data;
    }

    private static JsonElement Case(string section, string name) =>
        Root.GetProperty(section).EnumerateArray()
            .Single(c => c.GetProperty("name").GetString() == name);

    private static long[] Ids(JsonElement array) =>
        array.EnumerateArray().Select(e => e.GetInt64()).ToArray();

    private static Dictionary<string, int[]> Map(string mapName) =>
        Root.GetProperty("phoneme_id_maps").GetProperty(mapName).EnumerateObject()
            .ToDictionary(
                p => p.Name,
                p => p.Value.EnumerateArray().Select(e => e.GetInt32()).ToArray());

    private static Dictionary<string, (List<string> Tokens, string Eos)> TextPhonemes(string layout) =>
        Root.GetProperty("text_phonemes").GetProperty(layout).EnumerateObject()
            .ToDictionary(
                p => p.Name,
                p => (
                    p.Value.GetProperty("tokens").EnumerateArray().Select(e => e.GetString()!).ToList(),
                    p.Value.GetProperty("eos").GetString()!));

    private static JsonDocument LoadFixture()
    {
        DirectoryInfo? d = new(AppContext.BaseDirectory);
        for (int i = 0; i < 8 && d is not null; i++)
        {
            string path = Path.Join(d.FullName, "tests", "fixtures", "phoneme_input", "inline_cases.json");
            if (File.Exists(path))
            {
                return JsonDocument.Parse(File.ReadAllText(path));
            }

            d = d.Parent;
        }

        throw new FileNotFoundException(
            "Could not locate tests/fixtures/phoneme_input/inline_cases.json from " + AppContext.BaseDirectory);
    }

    /// <summary>
    /// Like <c>JapanesePhonemizer</c>: "^" first and the EOS last as tokens,
    /// and no ID post-processing. A whitespace-only text has no phonemes.
    /// </summary>
    private sealed class OpenJTalkShapedPhonemizer(
        Dictionary<string, (List<string> Tokens, string Eos)> textPhonemes) : IPhonemizer
    {
        public List<string> Phonemize(string text) => PhonemizeWithProsody(text).Tokens;

        public (List<string> Tokens, List<ProsodyInfo?> Prosody) PhonemizeWithProsody(string text)
        {
            string key = text.Trim();
            var tokens = new List<string> { "^" };
            if (key.Length > 0)
            {
                (List<string> body, string eos) = textPhonemes[key];
                tokens.AddRange(body);
                tokens.Add(eos);
            }
            else
            {
                tokens.Add("$");
            }

            return (tokens, tokens.Select(_ => (ProsodyInfo?)null).ToList());
        }

        public Dictionary<string, int[]>? GetPhonemeIdMap() => null;
    }

    /// <summary>
    /// Like <c>MultilingualPhonemizer</c>: the phonemes alone, and
    /// PostProcessIds adds "^", "_" after it and after each non-PAD phoneme,
    /// and the EOS of the last phonemized text.
    /// </summary>
    private sealed class MultilingualShapedPhonemizer(
        Dictionary<string, (List<string> Tokens, string Eos)> textPhonemes) : IPhonemizer
    {
        private string _lastEos = "$";

        public List<string> Phonemize(string text) => PhonemizeWithProsody(text).Tokens;

        public (List<string> Tokens, List<ProsodyInfo?> Prosody) PhonemizeWithProsody(string text)
        {
            string key = text.Trim();
            List<string> tokens = [];
            _lastEos = "$";
            if (key.Length > 0)
            {
                (List<string> body, string eos) = textPhonemes[key];
                tokens = [.. body];
                _lastEos = eos;
            }

            return (tokens, tokens.Select(_ => (ProsodyInfo?)null).ToList());
        }

        public Dictionary<string, int[]>? GetPhonemeIdMap() => null;

        public (List<int> Ids, List<ProsodyInfo?> Prosody) PostProcessIds(
            List<int> phonemeIds,
            List<ProsodyInfo?> prosodyFeatures,
            Dictionary<string, int[]> phonemeIdMap)
        {
            int pad = phonemeIdMap["_"][0];
            var ids = new List<int> { phonemeIdMap["^"][0], pad };
            var prosody = new List<ProsodyInfo?> { null, null };
            for (int i = 0; i < phonemeIds.Count; i++)
            {
                ids.Add(phonemeIds[i]);
                prosody.Add(prosodyFeatures[i]);
                if (phonemeIds[i] != pad)
                {
                    ids.Add(pad);
                    prosody.Add(null);
                }
            }

            ids.Add(phonemeIdMap[_lastEos][0]);
            prosody.Add(null);
            return (ids, prosody);
        }
    }
}
