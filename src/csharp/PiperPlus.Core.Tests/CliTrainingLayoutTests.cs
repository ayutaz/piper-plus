using System.IO;
using System.Linq;
using System.Text.Json;

namespace PiperPlus.Core.Tests;

/// <summary>
/// The phoneme IDs the C# CLI gives a 6-language model for a text are the IDs
/// the model was trained on (Issue #1070).
/// <para>
/// The training side writes <c>BOS, PAD, (id, PAD)..., EOS</c> with no extra
/// PAD after an ID that is itself PAD (the Japanese pause <c>_</c>):
/// <c>_post_process_ids</c> in
/// <c>src/python/piper_train/tools/prepare_multilingual_dataset.py</c>. The
/// expected IDs are read from the cross-runtime golden
/// <c>tests/fixtures/g2p/encode_training_layout.json</c>, which
/// <c>src/python/tests/test_encode_training_layout_fixture.py</c> checks
/// against that function.
/// </para>
/// <para>
/// The model decides the layout and <c>--language</c> only picks the G2P,
/// as in the C++ runtime (<c>src/cpp/tests/test_phoneme_ids_layout.cpp</c>):
/// omitted, a single language (<c>ja</c> included) and all six languages
/// give the same IDs.
/// </para>
/// <para>
/// Regression focus: with <c>--language</c> omitted or <c>ja</c> the CLI
/// used <c>JapanesePhonemizer</c>, which writes no PAD; and
/// <c>MultilingualPhonemizer</c> (<c>--language ja-en-zh-es-fr-pt</c>) put a
/// PAD after the pause too.
/// </para>
/// </summary>
public sealed class CliTrainingLayoutTests
{
    /// <summary>The language codes of the 6-language config, in ID order.</summary>
    private const string AllLanguages = "ja-en-zh-es-fr-pt";

    private static string RepoFile(params string[] parts) =>
        Path.Join([TextSanitizerContractTests.RepoRoot(), .. parts]);

    private static string ConfigPath => RepoFile("test", "models", "multilingual-test-medium.onnx.json");

    private static readonly Lazy<Dictionary<string, (string Language, string Text, long[] Ids)>> S_cases =
        new(LoadCases);

    private static Dictionary<string, (string Language, string Text, long[] Ids)> LoadCases()
    {
        string path = RepoFile("tests", "fixtures", "g2p", "encode_training_layout.json");
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(path));
        Assert.Equal(
            "test/models/multilingual-test-medium.onnx.json",
            doc.RootElement.GetProperty("phoneme_id_map").GetString());

        var cases = new Dictionary<string, (string, string, long[])>(StringComparer.Ordinal);
        foreach (JsonElement c in doc.RootElement.GetProperty("cases").EnumerateArray())
        {
            // The cases without a text check the encoder alone.
            if (c.GetProperty("text").ValueKind != JsonValueKind.String)
            {
                continue;
            }

            cases[c.GetProperty("name").GetString()!] = (
                c.GetProperty("language").GetString()!,
                c.GetProperty("text").GetString()!,
                c.GetProperty("expected_ids").EnumerateArray().Select(e => e.GetInt64()).ToArray());
        }

        return cases;
    }

    /// <summary>
    /// The cases whose text is in a script the language detector reads as the
    /// case's language, so the multilingual phonemizer reads it in that
    /// language without being told.
    /// </summary>
    public static TheoryData<string> DetectedCases() => Names(c => c.Language is "ja" or "zh");

    /// <summary>Every case with a text, read with its own <c>--language</c>.</summary>
    public static TheoryData<string> SingleLanguageCases() => Names(_ => true);

    private static TheoryData<string> Names(Func<(string Language, string Text, long[] Ids), bool> keep)
    {
        var data = new TheoryData<string>();
        foreach ((string name, var c) in S_cases.Value)
        {
            if (keep(c))
            {
                data.Add(name);
            }
        }

        return data;
    }

    private static async Task<long[]> TestModeIdsAsync(string text, params string[] extra)
    {
        (int exitCode, string _, string stderr) = await CliIntegrationTests.RunCliAsync(
            ["--test-mode", "--config", ConfigPath, "--text", text, .. extra]);
        Assert.True(exitCode == 0, stderr);

        // [test-mode] phoneme_ids(N): [a, b, ...]
        string? line = stderr.Split('\n')
            .FirstOrDefault(l => l.Contains("[test-mode] phoneme_ids", StringComparison.Ordinal));
        Assert.True(line is not null, stderr);
        string list = line![(line.IndexOf('[', line.IndexOf(':')) + 1)..line.LastIndexOf(']')];
        return list.Length == 0
            ? []
            : list.Split(',').Select(s => long.Parse(s.Trim(), System.Globalization.CultureInfo.InvariantCulture)).ToArray();
    }

    [Theory]
    [MemberData(nameof(DetectedCases))]
    [Trait("Category", "CLI")]
    public async Task LanguageOmitted_MatchesTraining(string name)
    {
        var c = S_cases.Value[name];
        Assert.Equal(c.Ids, await TestModeIdsAsync(c.Text));
    }

    [Theory]
    [MemberData(nameof(DetectedCases))]
    [Trait("Category", "CLI")]
    public async Task AllLanguages_MatchesTraining(string name)
    {
        var c = S_cases.Value[name];
        Assert.Equal(c.Ids, await TestModeIdsAsync(c.Text, "--language", AllLanguages));
    }

    [Theory]
    [MemberData(nameof(SingleLanguageCases))]
    [Trait("Category", "CLI")]
    public async Task SingleLanguage_MatchesTraining(string name)
    {
        var c = S_cases.Value[name];
        Assert.Equal(c.Ids, await TestModeIdsAsync(c.Text, "--language", c.Language));
    }
}
