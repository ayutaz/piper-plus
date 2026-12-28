using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using PiperPlus.Core.Config;
using PiperPlus.Core.Phonemize;
using Xunit;

namespace PiperPlus.Cli.Tests;

/// <summary>
/// The language codes <c>--language</c> takes (Issue #1399, #1019).
/// <list type="bullet">
///   <item><c>pt</c> / <c>pt-BR</c> / <c>pt-br</c> read the text in Brazilian
///         Portuguese, <c>pt-PT</c> / <c>pt-pt</c> in European Portuguese
///         (<c>[language_codes]</c> of <c>docs/spec/pt-dialect-contract.toml</c>);
///         all five take the language ID of <c>pt</c>.</item>
///   <item>A code the model's <c>language_id_map</c> does not have is an error,
///         and the CLI exits non-zero.</item>
///   <item>A model without a <c>language_id_map</c> warns once and goes on.</item>
/// </list>
/// The expected phonemes are read from the shared fixture
/// <c>tests/fixtures/g2p/pt_dialect_parity.json</c>, through the phonemizer
/// the CLI resolves for the code.
/// </summary>
public sealed class LanguageCodeTests
{
    private const string Model = "test/models/multilingual-test-medium.onnx";

    private static readonly string[] S_brCodes = ["pt", "pt-BR", "pt-br"];
    private static readonly string[] S_euCodes = ["pt-PT", "pt-pt"];

    private static readonly Lazy<List<(string Phenomenon, string Word, string[] Br, string[] Eu)>> S_examples =
        new(LoadExamples);

    private static PiperConfig SixLanguageConfig() =>
        PiperConfig.LoadFromFile(CliRunner.RepoPath(Model + ".json"));

    public static TheoryData<string, string> CodesAndWords()
    {
        var data = new TheoryData<string, string>();
        foreach (string code in S_brCodes.Concat(S_euCodes))
        {
            foreach ((string _, string word, string[] _, string[] _) in S_examples.Value)
            {
                data.Add(code, word);
            }
        }

        return data;
    }

    [Fact]
    public void Fixture_HasExamples()
    {
        Assert.NotEmpty(S_examples.Value);
    }

    /// <summary>
    /// The phonemizer the CLI uses for <c>--language &lt;code&gt;</c> with a
    /// six-language model reads each fixture word as the fixture's BR or EU.
    /// </summary>
    [Theory]
    [MemberData(nameof(CodesAndWords))]
    public void TextModePhonemizer_PortugueseCode_MatchesFixtureDialect(string code, string word)
    {
        (string phenomenon, string _, string[] br, string[] eu) = S_examples.Value.Single(e => e.Word == word);
        string[] expected = S_euCodes.Contains(code) ? eu : br;

#pragma warning disable IL2026 // the CLI suppresses the same warning at its call sites
        IPhonemizer phonemizer = Program.ResolveTextModePhonemizer(code, SixLanguageConfig());
#pragma warning restore IL2026
        List<string> got = phonemizer.Phonemize(word);

        Assert.True(
            PiperPhonemeConverter.MapSequence([.. expected]).SequenceEqual(got),
            $"--language {code} on {phenomenon} / {word}: got [{string.Join(", ", got)}]");
    }

    /// <summary>
    /// A combined code keeps the dialect of its Portuguese part; Portuguese
    /// is the only Latin-script language in these codes, so the word is read
    /// by it.
    /// </summary>
    [Theory]
    [InlineData("ja-pt-PT", true)]
    [InlineData("ja-pt-pt", true)]
    [InlineData("pt-PT-ja", true)]
    [InlineData("ja-pt-BR", false)]
    [InlineData("ja-pt-br", false)]
    [InlineData("ja-pt", false)]
    public void TextModePhonemizer_CombinedCode_KeepsDialect(string code, bool european)
    {
        foreach ((string phenomenon, string word, string[] br, string[] eu) in S_examples.Value)
        {
#pragma warning disable IL2026 // the CLI suppresses the same warning at its call sites
            IPhonemizer phonemizer = Program.ResolveTextModePhonemizer(code, SixLanguageConfig());
#pragma warning restore IL2026
            List<string> got = phonemizer.Phonemize(word);

            Assert.True(
                PiperPhonemeConverter.MapSequence([.. european ? eu : br]).SequenceEqual(got),
                $"--language {code} on {phenomenon} / {word}: got [{string.Join(", ", got)}]");
        }
    }

    [Theory]
    [InlineData("pt")]
    [InlineData("pt-BR")]
    [InlineData("pt-br")]
    [InlineData("pt-PT")]
    [InlineData("pt-pt")]
    public void ResolveCliLanguage_PortugueseCode_TakesPtLanguageId(string code)
    {
        Program.CliLanguage resolved = Program.ResolveCliLanguage(SixLanguageConfig(), code, explicitLanguage: true);

        Assert.Null(resolved.Error);
        Assert.Null(resolved.Warning);
        Assert.Equal(5, resolved.LanguageId);
    }

    [Theory]
    [InlineData("ko")]
    [InlineData("sv")]
    [InlineData("xx")]
    [InlineData("PT-pt")]
    [InlineData("pt-Pt")]
    [InlineData("ja-ko")]
    [InlineData("ja-pt-PT-ko")]
    [InlineData("ko-pt-PT")]
    [InlineData("ja-pt-PT-sv")]
    [InlineData("pt-PT-xx")]
    [InlineData("ja-pt-br-ko")]
    [InlineData("ja-PT-pt")]
    [InlineData("ja-pt-Pt")]
    public void ResolveCliLanguage_CodeNotInMap_IsError(string code)
    {
        Program.CliLanguage resolved = Program.ResolveCliLanguage(SixLanguageConfig(), code, explicitLanguage: true);

        Assert.NotNull(resolved.Error);
        Assert.Contains($"'{code}'", resolved.Error, StringComparison.Ordinal);
        Assert.Contains("ja, en, zh, es, fr, pt", resolved.Error, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("ja", 0)]
    [InlineData("en", 1)]
    [InlineData("ja-en-zh-es-fr-pt", 0)]
    [InlineData("en-ja", 1)]
    [InlineData("ja-pt-PT", 0)]
    [InlineData("pt-PT-ja", 5)]
    [InlineData("ja-pt-pt", 0)]
    [InlineData("ja-pt-BR", 0)]
    [InlineData("ja-pt-br-en", 0)]
    [InlineData("pt-br-ja", 5)]
    [InlineData("en-pt-PT-zh", 1)]
    public void ResolveCliLanguage_CodeInMap_TakesItsId(string code, int id)
    {
        Program.CliLanguage resolved = Program.ResolveCliLanguage(SixLanguageConfig(), code, explicitLanguage: true);

        Assert.Null(resolved.Error);
        Assert.Null(resolved.Warning);
        Assert.Equal(id, resolved.LanguageId);
    }

    [Fact]
    public void ResolveCliLanguage_NoMap_ExplicitLanguage_Warns()
    {
        Program.CliLanguage resolved = Program.ResolveCliLanguage(new PiperConfig(), "pt-PT", explicitLanguage: true);

        Assert.Null(resolved.Error);
        Assert.NotNull(resolved.Warning);
        Assert.Contains("pt-PT", resolved.Warning, StringComparison.Ordinal);
        Assert.Equal(0, resolved.LanguageId);
    }

    [Fact]
    public void ResolveCliLanguage_NoMap_DefaultLanguage_DoesNotWarn()
    {
        Program.CliLanguage resolved = Program.ResolveCliLanguage(new PiperConfig(), "ja", explicitLanguage: false);

        Assert.Null(resolved.Error);
        Assert.Null(resolved.Warning);
    }

    [Fact]
    public void ResolveCliLanguage_NoConfig_DoesNotWarn()
    {
        Program.CliLanguage resolved = Program.ResolveCliLanguage(null, "pt-PT", explicitLanguage: true);

        Assert.Null(resolved.Error);
        Assert.Null(resolved.Warning);
    }

    [Theory]
    [InlineData(null)]
    [InlineData(0)]
    [InlineData(5)]
    public void JsonlLanguageId_InMap_IsAccepted(int? id)
    {
        Program.JsonlLanguage resolved = Program.ResolveJsonlLanguageId(SixLanguageConfig(), id);

        Assert.Null(resolved.Error);
        Assert.Null(resolved.Warning);
        Assert.Equal(id, resolved.LanguageId);
    }

    [Theory]
    [InlineData(6)]
    [InlineData(-1)]
    public void JsonlLanguageId_NotInMap_IsError(int id)
    {
        Program.JsonlLanguage resolved = Program.ResolveJsonlLanguageId(SixLanguageConfig(), id);

        Assert.NotNull(resolved.Error);
        Assert.Null(resolved.LanguageId);
        Assert.Contains(id.ToString(System.Globalization.CultureInfo.InvariantCulture), resolved.Error, StringComparison.Ordinal);
    }

    /// <summary>
    /// No <c>language_id_map</c> and <c>num_languages</c> at most 1 (or
    /// none): the model takes no language ID, so the line's ID warns and the
    /// CLI default is fed (<c>[language_resolution]</c> <c>no_map</c>).
    /// </summary>
    [Theory]
    [InlineData(null, 0)]
    [InlineData(null, 1)]
    [InlineData(1, 1)]
    [InlineData(1, 4)]
    [InlineData(0, 0)]
    public void JsonlLanguageId_NoMap_SingleLanguage_WarnsAndIsNotPassed(int? numLanguages, int id)
    {
        Program.JsonlLanguage resolved = Program.ResolveJsonlLanguageId(new PiperConfig { NumLanguages = numLanguages }, id);

        Assert.Null(resolved.Error);
        Assert.Null(resolved.LanguageId);
        Assert.NotNull(resolved.Warning);
        Assert.Contains("language_id_map", resolved.Warning, StringComparison.Ordinal);
    }

    /// <summary>
    /// No <c>language_id_map</c> but <c>num_languages</c> N above 1: an ID in
    /// [0, N) is fed as it is.
    /// </summary>
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void JsonlLanguageId_NoMap_SeveralLanguages_InRange_IsPassed(int id)
    {
        Program.JsonlLanguage resolved = Program.ResolveJsonlLanguageId(new PiperConfig { NumLanguages = 2 }, id);

        Assert.Null(resolved.Error);
        Assert.Null(resolved.Warning);
        Assert.Equal(id, resolved.LanguageId);
    }

    /// <summary>
    /// No <c>language_id_map</c> but <c>num_languages</c> N above 1: an ID
    /// outside [0, N) is the same error as an ID a map does not have, and
    /// the message names the range.
    /// </summary>
    [Theory]
    [InlineData(2)]
    [InlineData(4)]
    public void JsonlLanguageId_NoMap_SeveralLanguages_OutOfRange_IsError(int id)
    {
        Program.JsonlLanguage resolved = Program.ResolveJsonlLanguageId(new PiperConfig { NumLanguages = 2 }, id);

        Assert.Null(resolved.LanguageId);
        Assert.Null(resolved.Warning);
        Assert.NotNull(resolved.Error);
        Assert.Contains($"language_id {id.ToString(System.Globalization.CultureInfo.InvariantCulture)}", resolved.Error, StringComparison.Ordinal);
        Assert.Contains("[0, 2)", resolved.Error, StringComparison.Ordinal);
    }

    [Fact]
    public void JsonlLanguageId_NoIdOrNoConfig_IsNotChecked()
    {
        Assert.Equal(new Program.JsonlLanguage(null, null, null), Program.ResolveJsonlLanguageId(new PiperConfig(), null));
        Assert.Equal(new Program.JsonlLanguage(3, null, null), Program.ResolveJsonlLanguageId(null, 3));
    }

    // ------------------------------------------------------------------
    // The CLI itself
    // ------------------------------------------------------------------

    /// <summary>
    /// <c>--test-mode</c> prints the IDs of the fixture's tokens for each of
    /// the five codes: BR for <c>pt</c> / <c>pt-BR</c> / <c>pt-br</c>, EU for
    /// <c>pt-PT</c> / <c>pt-pt</c>.
    /// </summary>
    [Theory]
    [InlineData("pt")]
    [InlineData("pt-BR")]
    [InlineData("pt-br")]
    [InlineData("pt-PT")]
    [InlineData("pt-pt")]
    public void Cli_TestMode_PortugueseCode_PrintsFixtureIds(string code)
    {
        string configPath = CliRunner.RepoPath(Model + ".json");
        PiperConfig config = PiperConfig.LoadFromFile(configPath);
        (string _, string word, string[] br, string[] eu) = S_examples.Value.First(e => !e.Br.SequenceEqual(e.Eu));
        string[] tokens = S_euCodes.Contains(code) ? eu : br;

        var ids = new List<long> { config.PhonemeIdMap["^"][0], 0 };
        foreach (string token in PiperPhonemeConverter.MapSequence([.. tokens]))
        {
            ids.Add(config.PhonemeIdMap[token][0]);
            ids.Add(0);
        }

        ids.Add(config.PhonemeIdMap["$"][0]);

        (int exit, string stderr) = CliRunner.Run(
            [], "--test-mode", "--config", configPath, "--text", word, "--language", code);

        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        Assert.Contains(
            $"phoneme_ids({ids.Count}): [{string.Join(", ", ids)}]",
            stderr,
            StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("ko")]
    [InlineData("PT-pt")]
    [InlineData("ja-ko")]
    [InlineData("ja-pt-PT-ko")]
    [InlineData("ja-PT-pt")]
    public void Cli_TestMode_CodeNotInMap_ExitsNonZero(string code)
    {
        string configPath = CliRunner.RepoPath(Model + ".json");

        (int exit, string stderr) = CliRunner.Run(
            [], "--test-mode", "--config", configPath, "--text", "Olá", "--language", code);

        Assert.True(exit != 0, $"CLI exited 0: {stderr}");
        Assert.Contains($"'{code}'", stderr, StringComparison.Ordinal);
        Assert.Contains("ja, en, zh, es, fr, pt", stderr, StringComparison.Ordinal);
        Assert.DoesNotContain("phoneme_ids", stderr, StringComparison.Ordinal);
    }

    /// <summary>Inference stops before it synthesizes anything.</summary>
    [Fact]
    public void Cli_Synthesis_CodeNotInMap_ExitsNonZero()
    {
        string model = CliRunner.RepoPath(Model);
        string outFile = Path.Join(Path.GetTempPath(), "piper-langcode-" + Guid.NewGuid().ToString("N") + ".wav");
        try
        {
            (int exit, string stderr) = CliRunner.Run(
                [],
                "--model", model, "--config", model + ".json", "--text", "Olá",
                "--language", "ko", "--output-file", outFile, "--no-warmup", "--quiet");

            Assert.True(exit != 0, $"CLI exited 0: {stderr}");
            Assert.Contains("'ko'", stderr, StringComparison.Ordinal);
            Assert.False(File.Exists(outFile), "a WAV was written for a code the model does not have");
        }
        finally
        {
            File.Delete(outFile);
        }
    }

    [Fact]
    public void Cli_Synthesis_EuropeanPortuguese_WritesWav()
    {
        string model = CliRunner.RepoPath(Model);
        string outFile = Path.Join(Path.GetTempPath(), "piper-langcode-" + Guid.NewGuid().ToString("N") + ".wav");
        try
        {
            (int exit, string stderr) = CliRunner.Run(
                [],
                "--model", model, "--config", model + ".json", "--text", "estilo",
                "--language", "pt-PT", "--output-file", outFile, "--no-warmup", "--quiet");

            Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
            Assert.True(File.Exists(outFile), $"no WAV: {stderr}");
        }
        finally
        {
            File.Delete(outFile);
        }
    }

    [Fact]
    public void Cli_Jsonl_LanguageIdNotInMap_ExitsNonZero()
    {
        string model = CliRunner.RepoPath(Model);
        string outDir = Path.Join(Path.GetTempPath(), "piper-langcode-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(outDir);
        try
        {
            (int exit, string stderr) = CliRunner.Run(
                ["{\"text\": \"Olá\", \"language_id\": 9}"],
                "--model", model, "--config", model + ".json", "--json-input",
                "--output-dir", outDir, "--no-warmup", "--quiet");

            Assert.True(exit != 0, $"CLI exited 0: {stderr}");
            Assert.Contains("language_id 9", stderr, StringComparison.Ordinal);
            Assert.Empty(Directory.GetFiles(outDir));
        }
        finally
        {
            Directory.Delete(outDir, recursive: true);
        }
    }

    /// <summary>
    /// <c>--test-mode</c> rejects the JSONL <c>language_id</c> synthesis
    /// rejects: an integer the model's <c>language_id_map</c> does not have,
    /// after the type and range check of <c>JsonlIdParser</c> (#1471) passed.
    /// </summary>
    [Fact]
    public void Cli_TestMode_Jsonl_LanguageIdNotInMap_ExitsNonZero()
    {
        string model = CliRunner.RepoPath(Model);

        (int exit, string stderr) = CliRunner.Run(
            ["{\"phoneme_ids\": [1, 10, 2], \"language_id\": 9}"],
            "--model", model, "--config", model + ".json", "--json-input", "--test-mode");

        Assert.True(exit != 0, $"CLI exited 0: {stderr}");
        Assert.Contains("language_id 9", stderr, StringComparison.Ordinal);
    }

    /// <summary>
    /// A model without a <c>language_id_map</c>: an explicit
    /// <c>--language</c> warns once and the text is still read in it.
    /// </summary>
    [Fact]
    public void Cli_TestMode_NoLanguageIdMap_WarnsOnceAndGoesOn()
    {
        string configPath = NoLanguageMapConfig();
        try
        {
            (int exit, string stderr) = CliRunner.Run(
                [], "--test-mode", "--config", configPath, "--text", "estilo", "--language", "pt-PT");

            Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
            Assert.Contains("phoneme_ids", stderr, StringComparison.Ordinal);
            Assert.Equal(1, CountOccurrences(stderr, "language_id_map"));
        }
        finally
        {
            File.Delete(configPath);
        }
    }

    /// <summary>
    /// <c>--quiet</c> keeps the warning of a model without a
    /// <c>language_id_map</c> quiet; the text is still read.
    /// </summary>
    [Theory]
    [InlineData("--quiet")]
    [InlineData("-q")]
    public void Cli_TestMode_NoLanguageIdMap_Quiet_DoesNotWarn(string quiet)
    {
        string configPath = NoLanguageMapConfig();
        try
        {
            (int exit, string stderr) = CliRunner.Run(
                [], "--test-mode", "--config", configPath, "--text", "estilo", "--language", "pt-PT", quiet);

            Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
            Assert.Equal(0, CountOccurrences(stderr, "language_id_map"));
            Assert.DoesNotContain("[WRN]", stderr, StringComparison.Ordinal);
        }
        finally
        {
            File.Delete(configPath);
        }
    }

    /// <summary>
    /// <c>--quiet</c> still prints the error of a code the model does not
    /// have: one <c>piper-plus: language_id: unknown-language-code</c> line,
    /// exit 1.
    /// </summary>
    [Theory]
    [InlineData("ko")]
    [InlineData("ja-pt-PT-ko")]
    public void Cli_TestMode_CodeNotInMap_Quiet_StillPrintsError(string code)
    {
        string configPath = CliRunner.RepoPath(Model + ".json");

        (int exit, string stderr) = CliRunner.Run(
            [], "--test-mode", "--config", configPath, "--text", "Olá", "--language", code, "--quiet");

        Assert.True(exit == 1, $"CLI exited {exit}: {stderr}");

        // The whole stderr is the one contract line (B-2 D9).
        string error = Assert.Single(stderr.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries));
        Assert.StartsWith("piper-plus: language_id: unknown-language-code (", error, StringComparison.Ordinal);
        Assert.Contains($"'{code}'", error, StringComparison.Ordinal);
    }

    /// <summary>
    /// <c>--language ""</c> is no <c>--language</c>: a six-language model
    /// reads the text in its default languages, with no error.
    /// </summary>
    [Fact]
    public void Cli_TestMode_EmptyLanguage_IsLikeNoLanguage()
    {
        string configPath = CliRunner.RepoPath(Model + ".json");

        (int exitNone, string stderrNone) = CliRunner.Run(
            [], "--test-mode", "--config", configPath, "--text", "こんにちは hello");
        (int exitEmpty, string stderrEmpty) = CliRunner.Run(
            [], "--test-mode", "--config", configPath, "--text", "こんにちは hello", "--language", string.Empty);

        Assert.True(exitNone == 0, $"CLI exited {exitNone}: {stderrNone}");
        Assert.True(exitEmpty == 0, $"CLI exited {exitEmpty} for --language \"\": {stderrEmpty}");
        Assert.DoesNotContain("[ERR]", stderrEmpty, StringComparison.Ordinal);
        Assert.DoesNotContain("[WRN]", stderrEmpty, StringComparison.Ordinal);
        Assert.Contains("phoneme_ids", stderrEmpty, StringComparison.Ordinal);
        Assert.Equal(stderrNone, stderrEmpty);
    }

    /// <summary>A model without a <c>language_id_map</c> does not warn for <c>--language ""</c>.</summary>
    [Fact]
    public void Cli_TestMode_NoLanguageIdMap_EmptyLanguage_DoesNotWarn()
    {
        string configPath = NoLanguageMapConfig();
        try
        {
            (int exit, string stderr) = CliRunner.Run(
                [], "--test-mode", "--config", configPath, "--text", "こんにちは", "--language", string.Empty);

            Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
            Assert.Contains("phoneme_ids", stderr, StringComparison.Ordinal);
            Assert.Equal(0, CountOccurrences(stderr, "language_id_map"));
            Assert.DoesNotContain("[WRN]", stderr, StringComparison.Ordinal);
        }
        finally
        {
            File.Delete(configPath);
        }
    }

    [Theory]
    [InlineData(null, null)]
    [InlineData("", null)]
    [InlineData("pt-PT", "pt-PT")]
    [InlineData("ja-en", "ja-en")]
    public void ExplicitLanguage_EmptyIsNone(string? given, string? expected)
    {
        Assert.Equal(expected, Program.ExplicitLanguage(given));
    }

    [Fact]
    public void Cli_TestMode_NoLanguageIdMap_NoLanguage_DoesNotWarn()
    {
        string configPath = NoLanguageMapConfig();
        try
        {
            (int exit, string stderr) = CliRunner.Run(
                [], "--test-mode", "--config", configPath, "--text", "こんにちは");

            Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
            Assert.Equal(0, CountOccurrences(stderr, "language_id_map"));
        }
        finally
        {
            File.Delete(configPath);
        }
    }

    private static int CountOccurrences(string text, string needle)
    {
        int count = 0;
        for (int i = text.IndexOf(needle, StringComparison.Ordinal); i >= 0; i = text.IndexOf(needle, i + needle.Length, StringComparison.Ordinal))
        {
            count++;
        }

        return count;
    }

    /// <summary>The six-language config without its <c>language_id_map</c>.</summary>
    private static string NoLanguageMapConfig()
    {
        JsonNode root = JsonNode.Parse(File.ReadAllText(CliRunner.RepoPath(Model + ".json")))!;
        root.AsObject().Remove("language_id_map");
        root.AsObject().Remove("num_languages");
        string path = Path.Join(Path.GetTempPath(), "piper-langcode-" + Guid.NewGuid().ToString("N") + ".json");
        File.WriteAllText(path, root.ToJsonString());
        return path;
    }

    private static List<(string Phenomenon, string Word, string[] Br, string[] Eu)> LoadExamples()
    {
        string path = CliRunner.RepoPath("tests/fixtures/g2p/pt_dialect_parity.json");
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(path));
        var examples = new List<(string, string, string[], string[])>();
        foreach (JsonElement testCase in doc.RootElement.GetProperty("test_cases").EnumerateArray())
        {
            string phenomenon = testCase.GetProperty("phenomenon").GetString()!;
            foreach (JsonElement ex in testCase.GetProperty("examples").EnumerateArray())
            {
                examples.Add((
                    phenomenon,
                    ex.GetProperty("word").GetString()!,
                    ex.GetProperty("br").EnumerateArray().Select(t => t.GetString()!).ToArray(),
                    ex.GetProperty("eu").EnumerateArray().Select(t => t.GetString()!).ToArray()));
            }
        }

        return examples;
    }
}
