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

    /// <summary>
    /// A JSONL line's <c>"language"</c> is read like <c>--language</c> of one
    /// language (<c>[language_resolution]</c> <c>jsonl_language_code</c>):
    /// a key of the map gives its id (the five Portuguese codes that of
    /// <c>pt</c>); <c>language_id</c> wins when the line has both.
    /// </summary>
    [Theory]
    [InlineData("ja", null, 0)]
    [InlineData("en", null, 1)]
    [InlineData("pt-PT", null, 5)]
    [InlineData("pt-br", null, 5)]
    [InlineData("ja", 3, 3)]
    [InlineData("xx", 2, 2)]
    public void JsonlLanguage_CodeInMap_TakesItsId(string code, int? id, int expected)
    {
        Program.JsonlLanguage resolved = Program.ResolveJsonlLanguage(SixLanguageConfig(), id, code);

        Assert.Equal(new Program.JsonlLanguage(expected, null, null), resolved);
    }

    /// <summary>
    /// A code the map lacks, or a combination (it names no single id, even
    /// when each part is a key), is <c>unknown-language-code</c>.
    /// </summary>
    [Theory]
    [InlineData("xx")]
    [InlineData("ko")]
    [InlineData("ja-en")]
    [InlineData("PT-pt")]
    public void JsonlLanguage_CodeNotInMap_IsError(string code)
    {
        Program.JsonlLanguage resolved = Program.ResolveJsonlLanguage(SixLanguageConfig(), null, code);

        Assert.Null(resolved.LanguageId);
        Assert.Null(resolved.Warning);
        Assert.StartsWith("piper-plus: language_id: unknown-language-code (", resolved.Error, StringComparison.Ordinal);
        Assert.Contains($"'{code}'", resolved.Error, StringComparison.Ordinal);
    }

    /// <summary>
    /// Without a map (an empty one included) a code warns and the CLI default
    /// is fed, whatever the code; <c>""</c> and no code are no language.
    /// </summary>
    [Theory]
    [InlineData("en", false)]
    [InlineData("xx", false)]
    [InlineData("en", true)]
    public void JsonlLanguage_NoMap_Warns(string code, bool emptyMap)
    {
        var config = new PiperConfig { LanguageIdMap = emptyMap ? [] : null, NumLanguages = 2 };

        Program.JsonlLanguage resolved = Program.ResolveJsonlLanguage(config, null, code);

        Assert.Null(resolved.Error);
        Assert.Null(resolved.LanguageId);
        Assert.Contains("language_id_map", resolved.Warning, StringComparison.Ordinal);
        Assert.Contains($"'{code}'", resolved.Warning, StringComparison.Ordinal);
        Assert.Equal(new Program.JsonlLanguage(null, null, null), Program.ResolveJsonlLanguage(config, null, string.Empty));
        Assert.Equal(new Program.JsonlLanguage(null, null, null), Program.ResolveJsonlLanguage(SixLanguageConfig(), null, null));
    }

    /// <summary>
    /// A <c>"text"</c> line goes through a G2P, so without a map its code is
    /// read as <c>--language</c> is (<c>no_map_unknown_text_code</c>): a code
    /// no G2P reads is the one error line, one a G2P reads warns. A
    /// <c>phoneme_ids</c> line warns for any code. Whether a G2P reads the
    /// code is judged from the code alone, so a map-less openjtalk model
    /// stops on <c>xx</c> too (it reads Japanese only for a code a G2P reads).
    /// </summary>
    [Theory]
    [InlineData("xx", true, null, true)]
    [InlineData("ja-xx", true, null, true)]
    [InlineData("en", true, null, false)]
    [InlineData("ja-en", true, null, false)]
    [InlineData("xx", false, null, false)]
    [InlineData("xx", true, "openjtalk", true)]
    [InlineData("en", true, "openjtalk", false)]
    public void JsonlLanguage_NoMap_TextLine_UnreadableCodeIsError(string code, bool textLine, string? phonemeType, bool error)
    {
        var config = new PiperConfig { PhonemeType = phonemeType };

        Program.JsonlLanguage resolved = Program.ResolveJsonlLanguage(config, null, code, textLine);

        Assert.Null(resolved.LanguageId);
        if (error)
        {
            Assert.Null(resolved.Warning);
            Assert.StartsWith("piper-plus: language_id: unknown-language-code (", resolved.Error, StringComparison.Ordinal);
            Assert.Contains($"'{code}'", resolved.Error, StringComparison.Ordinal);
        }
        else
        {
            Assert.Null(resolved.Error);
            Assert.Contains("language_id_map", resolved.Warning, StringComparison.Ordinal);
        }
    }

    /// <summary>
    /// The languages of a map are its values, not [0, num_languages): a
    /// sparse map rejects the id it skips, and a stale num_languages is not read.
    /// </summary>
    [Theory]
    [InlineData(0, 3, true)]
    [InlineData(1, 3, false)]
    [InlineData(2, 3, true)]
    [InlineData(2, 1, true)]
    [InlineData(2, null, true)]
    public void JsonlLanguageId_SparseMap_IsTheMapsValues(int id, int? numLanguages, bool fed)
    {
        var config = new PiperConfig { LanguageIdMap = new() { ["ja"] = 0, ["en"] = 2 }, NumLanguages = numLanguages };

        Program.JsonlLanguage resolved = Program.ResolveJsonlLanguageId(config, id);

        Assert.Equal(fed ? id : null, resolved.LanguageId);
        Assert.Equal(fed, resolved.Error is null);
    }

    /// <summary>
    /// <c>no_map_unknown_text_code</c>: without a map (or without a config), a
    /// code no G2P of the CLI reads is the one error line; a code a G2P
    /// reads, or any code on a model with a map, is not.
    /// </summary>
    [Theory]
    [InlineData("xx", true)]
    [InlineData("ja-xx", true)]
    [InlineData("PT-pt", true)]
    [InlineData("1", true)]
    [InlineData("ja", false)]
    [InlineData("ja-en-zh-ko-es-fr-pt-PT-sv", false)]
    [InlineData("pt-br", false)]
    public void NoMapUnknownTextCode(string code, bool error)
    {
        string? line = Program.NoMapUnknownTextCodeError(new PiperConfig(), code);

        Assert.Equal(error, line is not null);
        Assert.Equal(line, Program.NoMapUnknownTextCodeError(null, code));
        Assert.Null(Program.NoMapUnknownTextCodeError(SixLanguageConfig(), code));

        // Judged from the code alone, whatever the phoneme_type: a map-less
        // openjtalk model stops on a code no G2P reads too.
        Assert.Equal(line, Program.NoMapUnknownTextCodeError(new PiperConfig { PhonemeType = "openjtalk" }, code));
        if (error)
        {
            Assert.StartsWith("piper-plus: language_id: unknown-language-code (", line, StringComparison.Ordinal);
            Assert.Contains($"'{code}'", line, StringComparison.Ordinal);
        }
    }

    /// <summary>
    /// The no-map warning of <c>--language</c> on a <c>phoneme_type</c>
    /// <c>"openjtalk"</c> model says the text is read in Japanese, not that
    /// the language picks the phonemizer (<c>[language_resolution]</c>
    /// <c>no_map_openjtalk</c>); on any other model it says the language
    /// only picks the phonemizer, as before.
    /// </summary>
    [Theory]
    [InlineData("openjtalk", "en")]
    [InlineData("openjtalk", "pt-PT")]
    [InlineData(null, "en")]
    [InlineData("multilingual", "en")]
    public void ResolveCliLanguage_NoMap_WarningSaysWhatReadsTheText(string? phonemeType, string code)
    {
        Program.CliLanguage resolved = Program.ResolveCliLanguage(
            new PiperConfig { PhonemeType = phonemeType }, code, explicitLanguage: true);

        Assert.Null(resolved.Error);
        Assert.Equal(0, resolved.LanguageId);
        Assert.Contains($"'{code}'", resolved.Warning, StringComparison.Ordinal);
        Assert.Contains("language_id_map", resolved.Warning, StringComparison.Ordinal);
        if (phonemeType == "openjtalk")
        {
            Assert.Contains("an openjtalk model reads the text in Japanese", resolved.Warning, StringComparison.Ordinal);
            Assert.DoesNotContain("phonemizer", resolved.Warning, StringComparison.Ordinal);
        }
        else
        {
            Assert.Contains("only picks the phonemizer", resolved.Warning, StringComparison.Ordinal);
            Assert.DoesNotContain("Japanese", resolved.Warning, StringComparison.Ordinal);
        }
    }

    /// <summary>
    /// The no-map warning of <c>--language</c> calls the model
    /// single-language only when <c>num_languages</c> is at most 1.
    /// </summary>
    [Theory]
    [InlineData(null, true)]
    [InlineData(1, true)]
    [InlineData(2, false)]
    public void ResolveCliLanguage_NoMap_WarningNamesSingleLanguageOnlyWhenItIs(int? numLanguages, bool single)
    {
        Program.CliLanguage resolved = Program.ResolveCliLanguage(
            new PiperConfig { NumLanguages = numLanguages }, "en", explicitLanguage: true);

        Assert.Equal(single, resolved.Warning!.Contains("single-language", StringComparison.Ordinal));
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
    /// A model without a <c>language_id_map</c> and a <c>--language</c> code
    /// that no G2P of the CLI reads (<c>docs/spec/cli-flag-contract.toml</c>
    /// <c>[language_resolution]</c> <c>no_map_unknown_text_code</c>): text
    /// input stops with the one line
    /// <c>piper-plus: language_id: unknown-language-code (...)</c>, exit 1,
    /// before inference and with no warning before it, with or without
    /// <c>--quiet</c> and <c>--test-mode</c>. No WAV is written.
    /// </summary>
    [Theory]
    [InlineData("xx", false, false)]
    [InlineData("xx", true, false)]
    [InlineData("xx", false, true)]
    [InlineData("ja-xx", false, false)]
    [InlineData("PT-pt", true, false)]
    public void Cli_Text_NoLanguageIdMap_CodeNoG2pReads_IsOneErrorLine(string code, bool testMode, bool quiet)
    {
        string configPath = NoLanguageMapConfig();
        string outFile = Path.Join(Path.GetTempPath(), "piper-langcode-" + Guid.NewGuid().ToString("N") + ".wav");
        try
        {
            string model = CliRunner.RepoPath(Model);
            List<string> args = ["--model", model, "--config", configPath, "--text", "hello", "--language", code, "--no-warmup"];
            args.AddRange(testMode ? ["--test-mode"] : ["--output-file", outFile]);
            if (quiet)
            {
                args.Add("--quiet");
            }

            (int exit, string stderr) = CliRunner.Run([], [.. args]);

            Assert.True(exit == 1, $"CLI exited {exit}: {stderr}");
            string error = Assert.Single(stderr.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries));
            Assert.StartsWith("piper-plus: language_id: unknown-language-code (", error, StringComparison.Ordinal);
            Assert.Contains($"'{code}'", error, StringComparison.Ordinal);
            Assert.False(File.Exists(outFile), "a WAV was written for a code no G2P reads");
        }
        finally
        {
            File.Delete(configPath);
            File.Delete(outFile);
        }
    }

    /// <summary>
    /// A map-less <c>phoneme_type</c> <c>"openjtalk"</c> model: a code no G2P
    /// reads (<c>xx</c>) is the same one line, exit 1, no warning before it
    /// (judged from the code, not the phoneme_type); a code a G2P reads
    /// (<c>en</c>) warns once and the text is still read as Japanese
    /// (<c>no_map_openjtalk</c>).
    /// </summary>
    [Theory]
    [InlineData("xx")]
    [InlineData("en")]
    public void Cli_TestMode_OpenJTalkNoLanguageIdMap_Code(string code)
    {
        JsonNode root = JsonNode.Parse(File.ReadAllText(CliRunner.RepoPath(Model + ".json")))!;
        root.AsObject().Remove("language_id_map");
        root.AsObject().Remove("num_languages");
        root["phoneme_type"] = "openjtalk";
        string configPath = Path.Join(Path.GetTempPath(), "piper-langcode-" + Guid.NewGuid().ToString("N") + ".json");
        File.WriteAllText(configPath, root.ToJsonString());
        try
        {
            (int exit, string stderr) = CliRunner.Run(
                [], "--test-mode", "--config", configPath, "--text", "こんにちは", "--language", code);
            string[] lines = stderr.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);

            if (code == "xx")
            {
                Assert.True(exit == 1, $"CLI exited {exit}: {stderr}");
                string error = Assert.Single(lines);
                Assert.StartsWith("piper-plus: language_id: unknown-language-code (", error, StringComparison.Ordinal);
                Assert.Contains("'xx'", error, StringComparison.Ordinal);
            }
            else
            {
                Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
                string warning = Assert.Single(lines, l => l.StartsWith("[WRN]", StringComparison.Ordinal));
                Assert.Contains("an openjtalk model reads the text in Japanese", warning, StringComparison.Ordinal);
                Assert.DoesNotContain("phonemizer", warning, StringComparison.Ordinal);
                Assert.Contains("phoneme_ids", stderr, StringComparison.Ordinal);
            }
        }
        finally
        {
            File.Delete(configPath);
        }
    }

    /// <summary>
    /// The same code over JSONL: a <c>"text"</c> line needs the G2P, so it
    /// is the same one line (with <c>[JSONL line 1]</c>), exit 1, no WAV
    /// and no warning before it; a <c>"phoneme_ids"</c> line needs no G2P,
    /// so the run goes on and writes its WAV
    /// (<c>no_map_unknown_text_code</c>: "A JSONL phoneme_ids line's code
    /// needs no G2P and stays no_map").
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Cli_Jsonl_NoLanguageIdMap_CodeNoG2pReads(bool textLine)
    {
        string configPath = NoLanguageMapConfig();
        string outDir = Path.Join(Path.GetTempPath(), "piper-langcode-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(outDir);
        try
        {
            string model = CliRunner.RepoPath(Model);
            string line = textLine ? "{\"text\": \"hello\"}" : "{\"phoneme_ids\": [1, 10, 2]}";
            (int exit, string stderr) = CliRunner.Run(
                [line],
                "--model", model, "--config", configPath, "--json-input", "--language", "xx",
                "--output-dir", outDir, "--no-warmup");

            if (textLine)
            {
                Assert.True(exit == 1, $"CLI exited {exit}: {stderr}");
                string[] lines = stderr.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                    .Where(l => !l.StartsWith("[INF]", StringComparison.Ordinal)).ToArray();
                string error = Assert.Single(lines);
                Assert.StartsWith("piper-plus: language_id: unknown-language-code (", error, StringComparison.Ordinal);
                Assert.EndsWith("[JSONL line 1]", error, StringComparison.Ordinal);
                Assert.Empty(Directory.GetFiles(outDir));
            }
            else
            {
                Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
                Assert.DoesNotContain("unknown-language-code", stderr, StringComparison.Ordinal);
                Assert.Single(Directory.GetFiles(outDir));
            }
        }
        finally
        {
            File.Delete(configPath);
            Directory.Delete(outDir, recursive: true);
        }
    }

    /// <summary>
    /// A JSONL <c>"text"</c> line's own <c>"language"</c> on a model without
    /// a map: a code no G2P reads (<c>xx</c>) is the one error line with
    /// <c>[JSONL line 1]</c>, exit 1, no WAV and no warning before it, in
    /// synthesis and in <c>--test-mode</c>; a code a G2P reads (<c>en</c>)
    /// warns once and the WAV is written (<c>no_map_unknown_text_code</c>).
    /// </summary>
    [Theory]
    [InlineData("xx", false)]
    [InlineData("xx", true)]
    [InlineData("en", false)]
    public void Cli_Jsonl_NoLanguageIdMap_TextLineCode(string code, bool testMode)
    {
        string configPath = NoLanguageMapConfig();
        string outDir = Path.Join(Path.GetTempPath(), "piper-langcode-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(outDir);
        try
        {
            string model = CliRunner.RepoPath(Model);
            List<string> args = ["--model", model, "--config", configPath, "--json-input", "--no-warmup"];
            args.AddRange(testMode ? ["--test-mode"] : ["--output-dir", outDir]);

            // A map-less config reads its default languages, ja among them
            // (#1442), so the first run on a machine without the OpenJTalk
            // dictionary downloads it and prints the progress to stderr. Run
            // once in --test-mode first, so the run below shows only its own
            // lines.
            CliRunner.Run(
                ["{\"text\": \"hello\"}"],
                "--model",
                model,
                "--config",
                configPath,
                "--json-input",
                "--no-warmup",
                "--test-mode");
            (int exit, string stderr) = CliRunner.Run([$"{{\"text\": \"hello\", \"language\": \"{code}\"}}"], [.. args]);
            string[] lines = stderr.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                .Where(l => !l.StartsWith("[INF]", StringComparison.Ordinal)
                    && !l.StartsWith("[test-mode]", StringComparison.Ordinal)).ToArray();

            if (code == "xx")
            {
                Assert.True(exit == 1, $"CLI exited {exit}: {stderr}");
                string error = Assert.Single(lines);
                Assert.StartsWith("piper-plus: language_id: unknown-language-code (", error, StringComparison.Ordinal);
                Assert.Contains("'xx'", error, StringComparison.Ordinal);
                Assert.EndsWith("[JSONL line 1]", error, StringComparison.Ordinal);
                Assert.Empty(Directory.GetFiles(outDir));
            }
            else
            {
                Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
                string warning = Assert.Single(lines);
                Assert.StartsWith("[WRN]", warning, StringComparison.Ordinal);
                Assert.Contains("language_id_map", warning, StringComparison.Ordinal);
                Assert.Single(Directory.GetFiles(outDir));
            }
        }
        finally
        {
            File.Delete(configPath);
            Directory.Delete(outDir, recursive: true);
        }
    }

    /// <summary>The words of the JSONL text-line tests: Spanish and English read them differently.</summary>
    private const string TextLineWords = "gracias amigo";

    /// <summary>
    /// A JSONL text line picks its own G2P (<c>docs/spec/cli-flag-contract.toml</c>
    /// <c>[language_resolution]</c> <c>jsonl_text_line</c>): the line's
    /// <c>"language"</c> reads the text as <c>--language</c> of that code
    /// does; its <c>"language_id"</c> reads it in the map's code for that id
    /// and wins over <c>"language"</c> (a pt-PT dialect is then lost); a line
    /// with neither follows <c>--language</c>. The <c>--test-mode</c> ids of
    /// the line are the ids <c>--test-mode --text</c> prints for the expected
    /// code, through the six-language config (map ja=0, en=1, zh=2, es=3,
    /// fr=4, pt=5).
    /// </summary>
    [Theory]
    [InlineData("\"language\": \"es\"", null, "es")]
    [InlineData("\"language_id\": 3", null, "es")]
    [InlineData("\"language\": \"en\", \"language_id\": 3", null, "es")]
    [InlineData("\"language\": \"es\", \"language_id\": 1", null, "en")]
    [InlineData("\"language\": \"pt-PT\"", null, "pt-PT")]
    [InlineData("\"language\": \"pt-PT\", \"language_id\": 5", null, "pt")]
    [InlineData("\"language\": \"es\"", "en", "es")]
    [InlineData(null, "es", "es")]
    [InlineData(null, null, null)]
    public void Cli_TestMode_JsonlTextLine_PicksTheG2p(string? fields, string? flag, string? expected)
    {
        string configPath = CliRunner.RepoPath(Model + ".json");
        string line = fields is null
            ? $"{{\"text\": \"{TextLineWords}\"}}"
            : $"{{\"text\": \"{TextLineWords}\", {fields}}}";
        List<string> args = ["--test-mode", "--config", configPath, "--json-input"];
        if (flag is not null)
        {
            args.AddRange(["--language", flag]);
        }

        (int exit, string stderr) = CliRunner.Run([line], [.. args]);
        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        string got = TestModeIds(stderr, "[test-mode] line 1: phoneme_ids(");

        Assert.Equal(TextModeIds(configPath, expected), got);
        if (expected is "es" or "en")
        {
            // The two readings differ, so the line's G2P is the one compared.
            Assert.NotEqual(TextModeIds(configPath, expected == "es" ? "en" : "es"), got);
        }
    }

    /// <summary>
    /// The same in synthesis, with and without <c>--streaming</c>: each text
    /// line is phonemized by its own G2P, so a line with <c>"language": "es"</c>
    /// feeds as many ids as <c>--test-mode --text --language es</c> prints,
    /// the next line with <c>"language_id": 1</c> as many as English, and a
    /// line with neither as many as the run's <c>--language es</c>
    /// (the <c>input</c> shape of the <c>[DBG] ONNX feed</c> lines).
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Cli_Jsonl_TextLine_PicksTheG2p(bool streaming)
    {
        string model = CliRunner.RepoPath(Model);
        string configPath = model + ".json";
        string outDir = Path.Join(Path.GetTempPath(), "piper-langcode-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(outDir);
        try
        {
            string[] lines =
            [
                $"{{\"text\": \"{TextLineWords}\", \"language\": \"en\"}}",
                $"{{\"text\": \"{TextLineWords}\", \"language_id\": 1}}",
                $"{{\"text\": \"{TextLineWords}\"}}",
            ];
            List<string> args = ["--model", model, "--config", configPath, "--json-input", "--language", "es", "--no-warmup", "--debug"];
            args.AddRange(streaming ? ["--streaming"] : ["--output-dir", outDir]);

            (int exit, byte[] _, string stderr) = CliRunner.RunCapturingStdout(lines, [.. args]);

            Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
            long en = IdCount(TextModeIds(configPath, "en"));
            long es = IdCount(TextModeIds(configPath, "es"));
            Assert.NotEqual(en, es);
            long[] fed = OnnxIoKindsCliTests.FeedLines(stderr, warmup: false).Select(f => f["input"].Shape[1]).ToArray();
            Assert.Equal([en, en, es], fed);
        }
        finally
        {
            Directory.Delete(outDir, recursive: true);
        }
    }

    /// <summary>The ids <c>--test-mode --text</c> prints for <see cref="TextLineWords"/> in <paramref name="language"/> (the config's default when <c>null</c>).</summary>
    private static string TextModeIds(string configPath, string? language)
    {
        List<string> args = ["--test-mode", "--config", configPath, "--text", TextLineWords];
        if (language is not null)
        {
            args.AddRange(["--language", language]);
        }

        (int exit, string stderr) = CliRunner.Run([], [.. args]);
        Assert.True(exit == 0, $"--test-mode --text --language {language} exited {exit}: {stderr}");
        return TestModeIds(stderr, "[test-mode] phoneme_ids(");
    }

    /// <summary>"(n): [ids]" of the one stderr line that starts with <paramref name="prefix"/>.</summary>
    private static string TestModeIds(string stderr, string prefix)
    {
        string line = Assert.Single(
            stderr.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries),
            l => l.StartsWith(prefix, StringComparison.Ordinal));
        return line[(prefix.Length - 1)..];
    }

    /// <summary>The n of "(n): [ids]".</summary>
    private static long IdCount(string ids) =>
        long.Parse(ids[1..ids.IndexOf(')', StringComparison.Ordinal)], System.Globalization.CultureInfo.InvariantCulture);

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
