using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.ML.OnnxRuntime;
using PiperPlus.Core.Config;
using PiperPlus.Core.Inference;
using PiperPlus.Core.Phonemize;

namespace PiperPlus.Core.Tests;

/// <summary>
/// Phoneme aliases (<c>docs/spec/phoneme-alias-contract.toml</c>, #1440): a
/// model trained with them has extra <c>phoneme_id_map</c> keys pointing at
/// existing ids and a <c>phoneme_id_aliases</c> table (alias key to canonical
/// key). Every expectation comes from the shared fixture
/// <c>tests/fixtures/phoneme_aliases/cases.json</c>, generated from the
/// training side.
/// </summary>
/// <remarks>
/// The config under test is the checked-in 6-language test model's config
/// with the fixture's <c>phoneme_id_map</c>, <c>phoneme_id_aliases</c> and
/// <c>num_symbols</c>, written to a temporary directory and read with
/// <see cref="PiperConfig.LoadFromFile"/>; the model is
/// <c>test/models/multilingual-test-medium.onnx</c> (173 symbols, as the
/// fixture's table).
/// </remarks>
public sealed class PhonemeAliasContractTests : IDisposable
{
    private const string FixturePath = "tests/fixtures/phoneme_aliases/cases.json";
    private const string ModelPath = "test/models/multilingual-test-medium.onnx";
    private const string ConfigErrorPrefix = "piper-plus: config: phoneme_id_aliases: ";

    private static readonly Lazy<JsonDocument> S_fixture = new(
        () => JsonDocument.Parse(File.ReadAllText(RepoFile(FixturePath))));

    private readonly string _dir = Path.Join(Path.GetTempPath(), "piper-alias-contract-" + Guid.NewGuid().ToString("N"));

    public PhonemeAliasContractTests() => Directory.CreateDirectory(_dir);

    private static JsonElement Fixture => S_fixture.Value.RootElement;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    public static TheoryData<string> TokenCases()
    {
        var data = new TheoryData<string>();
        foreach (JsonElement c in Fixture.GetProperty("token_cases").EnumerateArray())
        {
            data.Add(c.GetProperty("name").GetString()!);
        }

        return data;
    }

    public static TheoryData<string> TextCases()
    {
        var data = new TheoryData<string>();
        foreach (JsonElement c in Fixture.GetProperty("text_cases").EnumerateArray())
        {
            data.Add(c.GetProperty("language").GetString()!);
        }

        return data;
    }

    public static TheoryData<string> PhonemeSilenceAliases()
    {
        var data = new TheoryData<string>();
        foreach (JsonElement key in Fixture.GetProperty("phoneme_silence_aliases").EnumerateArray())
        {
            data.Add(key.GetString()!);
        }

        return data;
    }

    /// <summary>
    /// Configs the contract's <c>[config]</c> <c>invalid</c> refuses: a value
    /// that is not an object of string to string, a key missing from
    /// <c>phoneme_id_map</c> (the alias or its canonical key), an alias
    /// with other ids than its canonical key, and a canonical key that is
    /// itself an alias (pointing at itself, or a chain; the ids match, so
    /// only that check refuses them).
    /// </summary>
    /// <returns>The case name and the raw <c>phoneme_id_aliases</c> JSON.</returns>
    public static TheoryData<string, string> InvalidAliasConfigs() => new()
    {
        { "not_an_object", "[\",\", \"_\"]" },
        { "string_value", "\"_\"" },
        { "value_not_a_string", "{\",\": 0}" },
        { "alias_not_in_map", "{\"\\u0294\": \"_\"}" },
        { "canonical_not_in_map", "{\",\": \"\\u0294\"}" },
        { "ids_differ", "{\",\": \"#\"}" },
        { "alias_points_at_itself", "{\"#\": \"#\"}" },
        { "alias_chain", "{\",\": \".\", \".\": \"_\"}" },
    };

    /// <summary>The loaded config holds the fixture's alias table.</summary>
    [Fact]
    public void Config_ReadsPhonemeIdAliases()
    {
        PiperConfig config = PiperConfig.LoadFromFile(WriteConfig());

        Assert.NotNull(config.PhonemeIdAliases);
        Assert.Equal(
            FixtureAliases().OrderBy(kv => kv.Key, StringComparer.Ordinal),
            config.PhonemeIdAliases!.OrderBy(kv => kv.Key, StringComparer.Ordinal));
    }

    /// <summary>A config without <c>phoneme_id_aliases</c> (every published model) has none.</summary>
    [Fact]
    public void Config_WithoutAliases_HasNone()
    {
        PiperConfig config = PiperConfig.LoadFromFile(RepoFile(ModelPath + ".json"));

        Assert.True(config.PhonemeIdAliases is null || config.PhonemeIdAliases.Count == 0);
    }

    [Theory]
    [MemberData(nameof(InvalidAliasConfigs))]
    public void Config_InvalidAliases_IsLoadError(string name, string aliasesJson)
    {
        string path = WriteConfig(root => root["phoneme_id_aliases"] = JsonNode.Parse(aliasesJson));

        InvalidOperationException ex = Assert.Throws<InvalidOperationException>(() => PiperConfig.LoadFromFile(path));

        Assert.True(
            ex.Message.StartsWith(ConfigErrorPrefix, StringComparison.Ordinal),
            $"{name}: {ex.Message}");
        Assert.DoesNotContain('\n', ex.Message);
    }

    /// <summary>The CLI prints the load error as its one contract line and exits 1.</summary>
    /// <param name="name">The case name (an <see cref="InvalidAliasConfigs"/> entry).</param>
    /// <param name="aliasesJson">The raw <c>phoneme_id_aliases</c> JSON.</param>
    [Theory]
    [Trait("Category", "CLI")]
    [InlineData("ids_differ", "{\",\": \"#\"}")]
    [InlineData("alias_points_at_itself", "{\"#\": \"#\"}")]
    [InlineData("alias_chain", "{\",\": \".\", \".\": \"_\"}")]
    public async Task Cli_InvalidAliases_IsOneConfigLine(string name, string aliasesJson)
    {
        string config = WriteConfig(root => root["phoneme_id_aliases"] = JsonNode.Parse(aliasesJson));

        (int exitCode, string _, string stderr) = await CliIntegrationTests.RunCliAsync(
            "--model", RepoFile(ModelPath), "--config", config, "--text", "Hello.", "--language", "en",
            "--output-file", Path.Join(_dir, "out.wav"));

        Assert.True(exitCode == 1, $"{name}: exit {exitCode}: {stderr}");
        Assert.True(
            stderr.Split('\n').Any(line => line.TrimEnd('\r').StartsWith(ConfigErrorPrefix, StringComparison.Ordinal)),
            $"{name}: {stderr}");
    }

    /// <summary>
    /// Tokens to ids through <see cref="PhonemeEncoder.EncodeDirect"/> with
    /// the loaded config's map and the multilingual layout
    /// (<see cref="MultilingualPhonemizer.PostProcessIds"/>).
    /// </summary>
    [Theory]
    [MemberData(nameof(TokenCases))]
    public void TokenCase_EncodesAsFixture(string name)
    {
        JsonElement c = Fixture.GetProperty("token_cases").EnumerateArray()
            .Single(e => e.GetProperty("name").GetString() == name);
        string[] tokens = c.GetProperty("tokens").EnumerateArray().Select(t => t.GetString()!).ToArray();
        PiperConfig config = PiperConfig.LoadFromFile(WriteConfig());

        (long[] ids, _) = PhonemeEncoder.EncodeDirect(new TokenPhonemizer(tokens), "x", config.PhonemeIdMap);

        Assert.Equal(Ids(c.GetProperty("phoneme_ids")), ids);
    }

    /// <summary>
    /// Language and text to ids through the CLI's G2P (<c>--test-mode</c>
    /// prints the ids it would synthesize).
    /// </summary>
    [Theory]
    [MemberData(nameof(TextCases))]
    [Trait("Category", "CLI")]
    public async Task TextCase_CliEncodesAsFixture(string language)
    {
        JsonElement c = TextCase(language);

        long[] ids = await TestModeIdsAsync(WriteConfig(), c.GetProperty("text").GetString()!, language);

        Assert.Equal(Ids(c.GetProperty("phoneme_ids")), ids);
    }

    /// <summary>Each colliding id is named by its canonical key, not an alias key.</summary>
    [Fact]
    public void ReverseMap_NamesCanonicalKeys()
    {
        PiperConfig config = PiperConfig.LoadFromFile(WriteConfig());

        Dictionary<long, string> reverse = TimingWriter.BuildReverseIdMap(config.PhonemeIdMap, config.PhonemeIdAliases);

        foreach ((long id, string expected) in ReverseMapCollisions())
        {
            Assert.Equal(expected, reverse[id]);
        }
    }

    /// <summary>
    /// Through <see cref="PiperSession.SynthesizeWithDurations"/> and
    /// <see cref="TimingWriter.CalculateTimingFromConfig"/>:
    /// the timing entries of the colliding ids (PAD, BOS and EOS have no
    /// entry) carry the canonical names.
    /// </summary>
    [Fact]
    public void Timing_ThroughSession_NamesCanonicalKeys()
    {
        PiperConfig config = PiperConfig.LoadFromFile(WriteConfig());
        long[] named = ReverseMapCollisions().Keys.Where(id => id is not (0 or 1 or 2)).ToArray();
        var ids = new List<long> { 1, 0 };
        foreach (long id in named)
        {
            ids.Add(id);
            ids.Add(0);
        }

        ids.Add(2);
        using var model = new PiperModel(new InferenceSession(RepoFile(ModelPath)), config);
        long[] input = ids.ToArray();
        SynthesisResult result = new PiperSession(model).SynthesizeWithDurations(
            new SynthesisInput(input, NoiseScale: 0f, NoiseW: 0f));
        Assert.NotNull(result.Durations);

        // The durations are those of the ids fed (Strategy A pads included,
        // Issue #1447), so the result goes to the timing as it is.
        List<TimingWriter.PhonemeTimingEntry> entries = TimingWriter.CalculateTimingFromConfig(
            result, config, model.SampleRate, model.HopSize);

        Assert.Equal(named.Select(id => ReverseMapCollisions()[id]), entries.Select(e => e.Phoneme));
    }

    /// <summary>
    /// The CLI's <c>--output-timing</c> names no entry by an alias key, and
    /// names the colliding ids the fr text reaches (the word boundary and
    /// <c>ɥ</c>) by their canonical keys.
    /// </summary>
    [Fact]
    [Trait("Category", "CLI")]
    public async Task Cli_OutputTiming_NamesCanonicalKeys()
    {
        JsonElement c = TextCase("fr");
        string timing = Path.Join(_dir, "timing.json");

        (int exitCode, string _, string stderr) = await CliIntegrationTests.RunCliAsync(
            "--model", RepoFile(ModelPath), "--config", WriteConfig(), "--text", c.GetProperty("text").GetString()!,
            "--language", "fr", "--output-file", Path.Join(_dir, "out.wav"), "--output-timing", timing,
            "--noise-scale", "0", "--noise-w", "0");
        Assert.True(exitCode == 0, stderr);

        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(timing));
        string[] names = Entries(doc.RootElement).Select(e => e.GetProperty("phoneme").GetString()!).ToArray();
        Dictionary<string, string> aliases = FixtureAliases();
        Assert.DoesNotContain(names, aliases.ContainsKey);
        HashSet<long> textIds = Ids(c.GetProperty("phoneme_ids")).ToHashSet();
        foreach ((long id, string expected) in ReverseMapCollisions())
        {
            if (id is not (0 or 1 or 2) && textIds.Contains(id))
            {
                Assert.Contains(expected, names);
            }
        }
    }

    /// <summary>
    /// A <c>--phoneme-silence</c> key listed in <c>phoneme_id_aliases</c> is
    /// refused with the contract line, both by the check and by the split.
    /// </summary>
    [Theory]
    [MemberData(nameof(PhonemeSilenceAliases))]
    public void PhonemeSilence_AliasKey_IsRefused(string key)
    {
        PiperConfig config = PiperConfig.LoadFromFile(WriteConfig());
        string expected = $"piper-plus: phoneme-silence: '{key}' is an alias of '{FixtureAliases()[key]}' in this model";
        var silence = new Dictionary<string, float>(StringComparer.Ordinal) { [key] = 0.1f };

        ArgumentException check = Assert.Throws<ArgumentException>(
            () => PhonemeSilenceProcessor.ThrowIfAliasKey(silence, config.PhonemeIdAliases));
        ArgumentException split = Assert.Throws<ArgumentException>(
            () => PhonemeSilenceProcessor.SplitAtPhonemeSilenceFromConfig(
                [1, 0, 10, 0, 2], null, silence, config, 22050));

        Assert.Equal(expected, check.Message);
        Assert.Equal(expected, split.Message);
    }

    /// <summary>A canonical key (<c>_</c>, <c>#</c>) is still a valid silence key.</summary>
    [Fact]
    public void PhonemeSilence_CanonicalKey_IsAccepted()
    {
        PiperConfig config = PiperConfig.LoadFromFile(WriteConfig());
        var silence = new Dictionary<string, float>(StringComparer.Ordinal) { ["#"] = 0.1f, ["_"] = 0.05f };

        PhonemeSilenceProcessor.ThrowIfAliasKey(silence, config.PhonemeIdAliases);
        List<PhonemeSilenceProcessor.Phrase> phrases = PhonemeSilenceProcessor.SplitAtPhonemeSilenceFromConfig(
            [1, 0, 10, 0, 7, 0, 2], null, silence, config, 22050);

        Assert.NotEmpty(phrases);
    }

    /// <summary>
    /// The CLI refuses an alias key before synthesis with the contract line
    /// (<c>!</c>: <c>,</c> and the space cannot be written in the flag's
    /// comma-separated value).
    /// </summary>
    [Fact]
    [Trait("Category", "CLI")]
    public async Task Cli_PhonemeSilenceAliasKey_IsRefused()
    {
        string output = Path.Join(_dir, "out.wav");

        (int exitCode, string _, string stderr) = await CliIntegrationTests.RunCliAsync(
            "--model", RepoFile(ModelPath), "--config", WriteConfig(), "--text", "Hello, world.", "--language", "en",
            "--phoneme-silence", "!:0.2", "--output-file", output);

        Assert.Equal(1, exitCode);
        Assert.Contains(
            stderr.Split('\n'),
            line => line.TrimEnd('\r') == $"piper-plus: phoneme-silence: '!' is an alias of '{FixtureAliases()["!"]}' in this model");
        Assert.False(File.Exists(output));
    }

    private static string RepoFile(string relative) => Path.Join(TextSanitizerContractTests.RepoRoot(), relative);

    private static long[] Ids(JsonElement array) => array.EnumerateArray().Select(e => e.GetInt64()).ToArray();

    private static JsonElement TextCase(string language) => Fixture.GetProperty("text_cases").EnumerateArray()
        .Single(e => e.GetProperty("language").GetString() == language);

    private static Dictionary<string, string> FixtureAliases()
    {
        var aliases = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (JsonProperty p in Fixture.GetProperty("phoneme_id_aliases").EnumerateObject())
        {
            aliases[p.Name] = p.Value.GetString()!;
        }

        return aliases;
    }

    private static Dictionary<long, string> ReverseMapCollisions()
    {
        var collisions = new Dictionary<long, string>();
        foreach (JsonProperty p in Fixture.GetProperty("reverse_map_collisions").EnumerateObject())
        {
            collisions[long.Parse(p.Name, CultureInfo.InvariantCulture)] = p.Value.GetString()!;
        }

        return collisions;
    }

    private static IEnumerable<JsonElement> Entries(JsonElement root) => root.ValueKind == JsonValueKind.Array
        ? root.EnumerateArray()
        : root.GetProperty("phonemes").EnumerateArray();

    /// <summary>
    /// The test model's config with the fixture's table, aliases and
    /// <c>num_symbols</c>, then <paramref name="mutate"/>.
    /// </summary>
    private string WriteConfig(Action<JsonObject>? mutate = null)
    {
        JsonObject root = JsonNode.Parse(File.ReadAllText(RepoFile(ModelPath + ".json")))!.AsObject();
        root["phoneme_id_map"] = JsonNode.Parse(Fixture.GetProperty("phoneme_id_map").GetRawText());
        root["phoneme_id_aliases"] = JsonNode.Parse(Fixture.GetProperty("phoneme_id_aliases").GetRawText());
        root["num_symbols"] = Fixture.GetProperty("num_symbols").GetInt32();
        mutate?.Invoke(root);
        string path = Path.Join(_dir, "alias-" + Guid.NewGuid().ToString("N") + ".onnx.json");
        File.WriteAllText(path, root.ToJsonString(), new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
        return path;
    }

    private static async Task<long[]> TestModeIdsAsync(string config, string text, string language)
    {
        (int exitCode, string _, string stderr) = await CliIntegrationTests.RunCliAsync(
            "--test-mode", "--config", config, "--text", text, "--language", language);
        Assert.True(exitCode == 0, stderr);

        // [test-mode] phoneme_ids(N): [a, b, ...]
        string? line = stderr.Split('\n')
            .FirstOrDefault(l => l.Contains("[test-mode] phoneme_ids", StringComparison.Ordinal));
        Assert.True(line is not null, stderr);
        string list = line![(line.IndexOf('[', line.IndexOf(':')) + 1)..line.LastIndexOf(']')];
        return list.Length == 0
            ? []
            : list.Split(',').Select(s => long.Parse(s.Trim(), CultureInfo.InvariantCulture)).ToArray();
    }

    /// <summary>
    /// Returns fixed tokens and lays the ids out as the multilingual
    /// phonemizer does (BOS, PAD, (id, PAD)..., EOS; no PAD after PAD).
    /// </summary>
    private sealed class TokenPhonemizer : IPhonemizer
    {
        private readonly string[] _tokens;
        private readonly MultilingualPhonemizer _layout;

        public TokenPhonemizer(string[] tokens)
        {
            _tokens = tokens;
            _layout = new MultilingualPhonemizer(new Dictionary<string, IPhonemizer>(StringComparer.Ordinal) { ["en"] = this });
        }

        public List<string> Phonemize(string text) => [.. _tokens];

        public (List<string> Tokens, List<ProsodyInfo?> Prosody) PhonemizeWithProsody(string text) =>
            ([.. _tokens], [.. _tokens.Select(_ => (ProsodyInfo?)null)]);

        public Dictionary<string, int[]>? GetPhonemeIdMap() => null;

        public (List<int> Ids, List<ProsodyInfo?> Prosody) PostProcessIds(
            List<int> phonemeIds,
            List<ProsodyInfo?> prosodyFeatures,
            Dictionary<string, int[]> phonemeIdMap) =>
            _layout.PostProcessIds(phonemeIds, prosodyFeatures, phonemeIdMap);
    }
}
