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
///         pt-PT, ...) changes nothing. Latin text is read as English.</item>
///   <item>An explicit code keeps the default set and reads Latin text with
///         that code's rules: <c>sv</c> adds <c>sv</c>, <c>pt-PT</c> reads
///         <c>pt</c> as European Portuguese. <c>bilingual</c> stays
///         <c>ja en</c> with Latin text in English.</item>
/// </list>
/// A case whose <c>latin_language</c> has an entry in <c>latin_texts</c>
/// reads that entry's text, given the case's code, as its phonemes; a case
/// whose code has an entry but whose <c>latin_language</c> differs does not.
/// English is compared with the CLI's English G2P (the fixture does not pin
/// it); the code <c>ja</c> has no <c>latin_language</c> and only its set is
/// checked.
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

    private static JsonElement LatinTexts => Section.GetProperty("latin_texts");

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    /// <summary>Every case name of the section.</summary>
    /// <returns>The case names.</returns>
    public static TheoryData<string> Cases() => CaseNames(_ => true);

    /// <summary>The cases whose Latin reading is pinned (all but the code <c>ja</c>).</summary>
    /// <returns>The case names.</returns>
    public static TheoryData<string> ReadingCases() => CaseNames(c => LatinLanguage(c) is not null);

    /// <summary>
    /// <c>swedish_text</c> is the <c>sv</c> entry of <c>latin_texts</c>, and
    /// every case but the code <c>ja</c> has a reading to check.
    /// </summary>
    [Fact]
    public void Fixture_SwedishTextIsTheSvLatinText()
    {
        Assert.Equal(LatinTexts.GetProperty("sv").GetRawText(), Section.GetProperty("swedish_text").GetRawText());
        Assert.Equal(Cases().Count - 1, ReadingCases().Count);
    }

    /// <summary>
    /// The phonemizer the CLI builds for the case's code (the default
    /// language when the case has none) reads the case's text with the rules
    /// of its <c>latin_language</c>.
    /// </summary>
    /// <param name="name">The fixture case.</param>
    [Theory]
    [MemberData(nameof(ReadingCases))]
    public void Phonemizer_ReadsLatinTextInTheCaseLanguage(string name)
    {
        JsonElement c = Case(name);
        PiperConfig config = PiperConfig.LoadFromFile(WriteCaseConfig(c));
        string language = CaseLanguage(c) ?? Program.DefaultTextLanguage(config);

#pragma warning disable IL2026 // the CLI suppresses the same warning at its call sites
        IPhonemizer phonemizer = Program.ResolveTextModePhonemizer(language, config);
#pragma warning restore IL2026
        List<string> phonemes = phonemizer.Phonemize(CaseText(c));

        Assert.IsType<MultilingualPhonemizer>(phonemizer);
        Assert.Equal(ExpectedPhonemes(c), phonemes);
        if (OtherReading(c) is { } other)
        {
            Assert.NotEqual(other, phonemes);
        }
    }

    /// <summary>
    /// The language set the CLI reads the config over is the case's
    /// <c>expected_languages</c> (<c>pt-PT</c> where European Portuguese
    /// reads <c>pt</c>), with the code given (or none) as in the case, and
    /// its Latin language the case's <c>latin_language</c>.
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
        if (LatinLanguage(c) is { } latin)
        {
            Assert.Equal(latin, languages.Value.LatinLanguage);
        }
    }

    /// <summary>
    /// End to end through <c>--test-mode --text</c> (and <c>--language</c>
    /// when the case has a code): the IDs inference would get are the case's
    /// phonemes in the training layout, and not the other reading of a code
    /// the case does not read Latin text with. The config is the test model's
    /// with its language keys replaced by the case's and the fixture's
    /// phonemes added to its <c>phoneme_id_map</c>.
    /// </summary>
    /// <param name="name">The fixture case.</param>
    [Theory]
    [MemberData(nameof(ReadingCases))]
    public void TestMode_IdsFollowTheCaseLanguage(string name)
    {
        JsonElement c = Case(name);
        string configPath = WriteCaseConfig(c);
        Dictionary<string, int[]> map = PiperConfig.LoadFromFile(configPath).PhonemeIdMap!;
        string? code = CaseLanguage(c);
        string[] language = code is null ? [] : ["--language", code];

        (int exit, string stderr) = CliRunner.Run(
            [],
            ["--test-mode", "--config", configPath, "--text", CaseText(c), "--quiet", .. language]);

        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        Match m = Regex.Match(stderr, @"\[test-mode\] phoneme_ids\(\d+\): \[([^\]]*)\]");
        Assert.True(m.Success, stderr);
        List<long> ids = m.Groups[1].Value.Split(", ", StringSplitOptions.RemoveEmptyEntries).Select(long.Parse).ToList();
        Assert.Equal(TrainingLayoutIds(map, ExpectedPhonemes(c)), ids);
        if (OtherReading(c) is { } other)
        {
            Assert.NotEqual(TrainingLayoutIds(map, other), ids);
        }
    }

    /// <summary>
    /// The code keeps the default set (<c>ja</c> is in both): through
    /// <c>--test-mode --text</c>, Japanese text given the case's code gets the
    /// IDs it gets without a code, not those of a phonemizer of the code's
    /// language alone.
    /// </summary>
    /// <param name="name">The fixture case.</param>
    [Theory]
    [MemberData(nameof(CodeCases))]
    public void TestMode_CodeKeepsTheDefaultSet(string name)
    {
        JsonElement c = Case(name);
        string configPath = WriteCaseConfig(c);
        Assert.Contains("ja", c.GetProperty("expected_languages").EnumerateArray().Select(l => l.GetString()));

        List<long> withCode = TestModeIds(configPath, JapaneseText, "--language", CaseLanguage(c)!);
        List<long> withoutCode = TestModeIds(configPath, JapaneseText);

        Assert.True(withoutCode.Count > 3, $"no phonemes for {JapaneseText}");
        Assert.Equal(withoutCode, withCode);
    }

    /// <summary>The cases that give a code.</summary>
    /// <returns>The case names.</returns>
    public static TheoryData<string> CodeCases() => CaseNames(c => CaseLanguage(c) is not null);

    private const string JapaneseText = "東京へ行きます";

    private static List<long> TestModeIds(string configPath, string text, params string[] extra)
    {
        (int exit, string stderr) = CliRunner.Run(
            [],
            ["--test-mode", "--config", configPath, "--text", text, "--quiet", .. extra]);
        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        Match m = Regex.Match(stderr, @"\[test-mode\] phoneme_ids\(\d+\): \[([^\]]*)\]");
        Assert.True(m.Success, stderr);
        return m.Groups[1].Value.Split(", ", StringSplitOptions.RemoveEmptyEntries).Select(long.Parse).ToList();
    }

    private static TheoryData<string> CaseNames(Func<JsonElement, bool> keep)
    {
        var data = new TheoryData<string>();
        foreach (JsonElement c in Section.GetProperty("cases").EnumerateArray().Where(keep))
        {
            data.Add(c.GetProperty("name").GetString()!);
        }

        return data;
    }

    private static JsonElement Case(string name) =>
        Section.GetProperty("cases").EnumerateArray().Single(c => c.GetProperty("name").GetString() == name);

    private static string? CaseLanguage(JsonElement c) =>
        c.TryGetProperty("language", out JsonElement code) ? code.GetString() : null;

    /// <summary>
    /// The case's <c>latin_language</c>; English for a case without a code;
    /// <c>null</c> for the code <c>ja</c>, whose reading is not pinned.
    /// </summary>
    private static string? LatinLanguage(JsonElement c)
    {
        if (c.TryGetProperty("latin_language", out JsonElement latin))
        {
            return latin.GetString();
        }

        return CaseLanguage(c) is null ? "en" : null;
    }

    private static JsonElement? LatinText(string? language) =>
        language is not null && LatinTexts.TryGetProperty(language, out JsonElement entry) ? entry : null;

    private static List<string> PhonemesOf(JsonElement entry) =>
        entry.GetProperty("phonemes").EnumerateArray().Select(p => p.GetString()!).ToList();

    /// <summary>
    /// The text the case reads: the <c>latin_texts</c> entry of its code
    /// (so a code the case does not read Latin text with is tried), else that
    /// of its <c>latin_language</c>, else the Swedish text.
    /// </summary>
    private static string CaseText(JsonElement c) =>
        (LatinText(CaseLanguage(c)) ?? LatinText(LatinLanguage(c)) ?? LatinTexts.GetProperty("sv"))
            .GetProperty("text").GetString()!;

    /// <summary>
    /// The phonemes of <see cref="CaseText"/> under the case's Latin
    /// language: the fixture's for a language of <c>latin_texts</c>, else the
    /// English G2P's.
    /// </summary>
    private static List<string> ExpectedPhonemes(JsonElement c)
    {
        string latin = LatinLanguage(c)!;
        if (LatinText(latin) is { } entry)
        {
            Assert.Equal(entry.GetProperty("text").GetString(), CaseText(c));
            return PhonemesOf(entry);
        }

        Assert.Equal("en", latin);
        return new EnglishPhonemizer(new BundledEnglishG2PEngine()).Phonemize(CaseText(c))
            .Where(p => p is not ("^" or "$"))
            .ToList();
    }

    /// <summary>
    /// The <c>latin_texts</c> phonemes of the case's code when the case reads
    /// Latin text with another language (bilingual), else <c>null</c>.
    /// </summary>
    private static List<string>? OtherReading(JsonElement c) =>
        LatinText(CaseLanguage(c)) is { } entry && CaseLanguage(c) != LatinLanguage(c) ? PhonemesOf(entry) : null;

    private static List<long> TrainingLayoutIds(Dictionary<string, int[]> map, List<string> phonemes)
    {
        int pad = map["_"][0];
        var ids = new List<long> { map["^"][0], pad };
        foreach (string phoneme in phonemes)
        {
            ids.Add(map[phoneme][0]);
            ids.Add(pad);
        }

        ids.Add(map["$"][0]);
        return ids;
    }

    /// <summary>
    /// The test model's config less its language keys (<c>language</c>,
    /// <c>language_id_map</c>, <c>num_languages</c>, <c>phoneme_type</c>),
    /// with the case's <c>config</c> keys written in and the phonemes of
    /// <c>latin_texts</c> given IDs after the map's last one.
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
        IEnumerable<string> phonemes = LatinTexts.EnumerateObject().SelectMany(e => PhonemesOf(e.Value)).Distinct();
        foreach (string phoneme in phonemes.Where(p => !idMap.ContainsKey(p)))
        {
            idMap[phoneme] = new JsonArray(next++);
        }

        config["num_symbols"] = next;
        string path = Path.Join(_dir, c.GetProperty("name").GetString() + ".json");
        File.WriteAllText(path, config.ToJsonString());
        return path;
    }
}
