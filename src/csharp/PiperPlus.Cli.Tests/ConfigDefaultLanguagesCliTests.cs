using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using PiperPlus.Core.Config;
using PiperPlus.Core.Phonemize;
using Xunit;

namespace PiperPlus.Cli.Tests;

/// <summary>
/// The languages --text mode reads a config without a <c>language_id_map</c>
/// (absent or <c>{}</c>) over (#1442), for the <c>default_languages</c> cases
/// of <c>tests/fixtures/config/config_interpretation_cases.json</c>, whose
/// expected values come from the Python runtime
/// (<c>PiperVoice._multilingual_languages</c> / <c>_latin_language</c>).
/// <list type="bullet">
///   <item>No <c>--language</c>: <c>ja en zh es fr pt</c> for
///         <c>multilingual</c> (or no <c>phoneme_type</c>), <c>ja en</c> for
///         <c>bilingual</c>; the config's <c>language</c> block (en_GB,
///         pt-PT, ...) changes nothing.</item>
///   <item><c>--language sv</c>: <c>multilingual</c> adds <c>sv</c> and reads
///         Latin text with the Swedish rules; <c>bilingual</c> stays
///         <c>ja en</c> with Latin text in English.</item>
/// </list>
/// </summary>
public sealed class ConfigDefaultLanguagesCliTests : IDisposable
{
    private const string Model = "test/models/multilingual-test-medium.onnx";
    private const string FixturePath = "tests/fixtures/config/config_interpretation_cases.json";

    private static readonly Lazy<JsonDocument> S_fixture = new(
        () => JsonDocument.Parse(File.ReadAllText(CliRunner.RepoPath(FixturePath))));

    private readonly string _dir = Path.Join(Path.GetTempPath(), "piper-default-langs-" + Guid.NewGuid().ToString("N"));

    public ConfigDefaultLanguagesCliTests() => Directory.CreateDirectory(_dir);

    private static JsonElement Section => S_fixture.Value.RootElement.GetProperty("default_languages");

    private static string SwedishText => Section.GetProperty("swedish_text").GetProperty("text").GetString()!;

    private static List<string> SwedishPhonemes =>
        Section.GetProperty("swedish_text").GetProperty("phonemes").EnumerateArray().Select(p => p.GetString()!).ToList();

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    /// <summary>Every case name of the section.</summary>
    /// <returns>The case names.</returns>
    public static TheoryData<string> Cases()
    {
        var data = new TheoryData<string>();
        foreach (JsonElement c in S_fixture.Value.RootElement.GetProperty("default_languages").GetProperty("cases").EnumerateArray())
        {
            data.Add(c.GetProperty("name").GetString()!);
        }

        return data;
    }

    /// <summary>
    /// The phonemizer the CLI builds for the case's code (the default
    /// language when the case has none) reads <see cref="SwedishText"/> with
    /// the rules of the case's <c>latin_language</c> (English when it has
    /// none): the fixture's Swedish phonemes for <c>sv</c>, the English G2P's
    /// otherwise.
    /// </summary>
    /// <param name="name">The fixture case.</param>
    [Theory]
    [MemberData(nameof(Cases))]
    public void Phonemizer_ReadsLatinTextInTheCaseLanguage(string name)
    {
        JsonElement c = Case(name);
        PiperConfig config = PiperConfig.LoadFromFile(WriteCaseConfig(c));
        string language = CaseLanguage(c) ?? Program.DefaultTextLanguage(config);

#pragma warning disable IL2026 // the CLI suppresses the same warning at its call sites
        IPhonemizer phonemizer = Program.ResolveTextModePhonemizer(language, config);
#pragma warning restore IL2026
        List<string> phonemes = phonemizer.Phonemize(SwedishText);

        Assert.IsType<MultilingualPhonemizer>(phonemizer);
        Assert.Equal(ExpectedPhonemes(c), phonemes);
    }

    /// <summary>
    /// The language set the CLI reads the config over is the case's
    /// <c>expected_languages</c>, with the code given (or none) as in the case.
    /// </summary>
    /// <param name="name">The fixture case.</param>
    [Theory]
    [MemberData(nameof(Cases))]
    public void LanguageSet_MatchesFixture(string name)
    {
        JsonElement c = Case(name);
        PiperConfig config = PiperConfig.LoadFromFile(WriteCaseConfig(c));
        string? code = CaseLanguage(c);

        Program.NoMapLanguages? languages = Program.NoMapLanguageSet(config, code ?? Program.DefaultTextLanguage(config));

        Assert.NotNull(languages);
        Assert.Equal(
            c.GetProperty("expected_languages").EnumerateArray().Select(l => l.GetString()!).ToList(),
            languages.Value.Languages.Order(StringComparer.Ordinal).ToList());
        Assert.Equal(
            c.TryGetProperty("latin_language", out JsonElement latin) ? latin.GetString() : "en",
            languages.Value.LatinLanguage);
    }

    /// <summary>
    /// End to end through <c>--test-mode --text</c> (and <c>--language</c>
    /// when the case has a code): the IDs inference would get are the
    /// Swedish phonemes in the training layout exactly when the case reads
    /// Latin text as Swedish, and the English G2P's phonemes otherwise. The config is the test model's with its
    /// language keys replaced by the case's and the Swedish phonemes added to
    /// its <c>phoneme_id_map</c>.
    /// </summary>
    /// <param name="name">The fixture case.</param>
    [Theory]
    [MemberData(nameof(Cases))]
    public void TestMode_IdsFollowTheCaseLanguage(string name)
    {
        JsonElement c = Case(name);
        string configPath = WriteCaseConfig(c);
        Dictionary<string, int[]> map = PiperConfig.LoadFromFile(configPath).PhonemeIdMap!;
        int pad = map["_"][0];
        var expected = new List<long> { map["^"][0], pad };
        foreach (string phoneme in ExpectedPhonemes(c))
        {
            expected.Add(map[phoneme][0]);
            expected.Add(pad);
        }

        expected.Add(map["$"][0]);
        string? code = CaseLanguage(c);
        string[] language = code is null ? [] : ["--language", code];

        (int exit, string stderr) = CliRunner.Run(
            [],
            ["--test-mode", "--config", configPath, "--text", SwedishText, "--quiet", .. language]);

        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        Match m = Regex.Match(stderr, @"\[test-mode\] phoneme_ids\(\d+\): \[([^\]]*)\]");
        Assert.True(m.Success, stderr);
        List<long> ids = m.Groups[1].Value.Split(", ", StringSplitOptions.RemoveEmptyEntries).Select(long.Parse).ToList();
        Assert.Equal(expected, ids);
        if (!ReadsSwedish(c))
        {
            Assert.NotEqual(SwedishPhonemes, ExpectedPhonemes(c));
        }
    }

    private static JsonElement Case(string name) =>
        Section.GetProperty("cases").EnumerateArray().Single(c => c.GetProperty("name").GetString() == name);

    private static string? CaseLanguage(JsonElement c) =>
        c.TryGetProperty("language", out JsonElement code) ? code.GetString() : null;

    /// <summary>
    /// The phonemes of <see cref="SwedishText"/> under the case's Latin
    /// language: the fixture's Swedish ones, else the English G2P's.
    /// </summary>
    private static List<string> ExpectedPhonemes(JsonElement c)
    {
        if (ReadsSwedish(c))
        {
            return SwedishPhonemes;
        }

        Assert.Equal("en", c.TryGetProperty("latin_language", out JsonElement latin) ? latin.GetString() : "en");
        return new EnglishPhonemizer(new BundledEnglishG2PEngine()).Phonemize(SwedishText)
            .Where(p => p is not ("^" or "$"))
            .ToList();
    }

    private static bool ReadsSwedish(JsonElement c) =>
        c.TryGetProperty("latin_language", out JsonElement latin) && latin.GetString() == "sv";

    /// <summary>
    /// The test model's config less its language keys (<c>language</c>,
    /// <c>language_id_map</c>, <c>num_languages</c>, <c>phoneme_type</c>),
    /// with the case's <c>config</c> keys written in and the Swedish phonemes
    /// given IDs after the map's last one.
    /// </summary>
    private string WriteCaseConfig(JsonElement c)
    {
        JsonObject config = JsonNode.Parse(File.ReadAllText(CliRunner.RepoPath(Model) + ".json"))!.AsObject();
        foreach (string key in new[] { "language", "language_id_map", "num_languages", "phoneme_type" })
        {
            config.Remove(key);
        }

        foreach (JsonProperty p in c.GetProperty("config").EnumerateObject())
        {
            config[p.Name] = JsonNode.Parse(p.Value.GetRawText());
        }

        JsonObject idMap = config["phoneme_id_map"]!.AsObject();
        int next = idMap.Select(kv => kv.Value!.AsArray().Max(v => v!.GetValue<int>())).Max() + 1;
        foreach (string phoneme in SwedishPhonemes.Where(p => !idMap.ContainsKey(p)))
        {
            idMap[phoneme] = new JsonArray(next++);
        }

        config["num_symbols"] = next;
        string path = Path.Join(_dir, c.GetProperty("name").GetString() + ".json");
        File.WriteAllText(path, config.ToJsonString());
        return path;
    }
}
