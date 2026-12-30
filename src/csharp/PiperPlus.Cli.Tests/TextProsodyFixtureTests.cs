using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using PiperPlus.Core.Config;
using PiperPlus.Core.Phonemize;
using Xunit;

namespace PiperPlus.Cli.Tests;

/// <summary>
/// Text input on a multilingual model: the phoneme IDs and the
/// <c>prosody_features</c> rows (A1/A2/A3 per ID) the C# CLI feeds the model
/// match the training side, for the Portuguese cases of
/// <c>tests/fixtures/g2p/text_prosody_cases.json</c>. The expected values are
/// made by <c>scripts/regenerate_text_prosody_fixture.py</c> from
/// <c>piper_plus_g2p</c> (<c>MultilingualPhonemizer.phonemize_with_prosody</c>,
/// laid out as <c>prepare_multilingual_dataset</c> wrote the training data).
/// </summary>
/// <remarks>
/// The rows are built as <c>--text</c> mode builds them: the fixture config is
/// loaded with <see cref="PiperConfig.LoadFromFile"/>, the phonemizer comes from
/// <see cref="Program.ResolveTextModePhonemizer(string, PiperConfig)"/> for the
/// case language, and <see cref="PhonemeEncoder.EncodeDirect"/> turns the text
/// into the ID and flat prosody arrays given to the session. There is no ONNX
/// session. Only the <c>pt</c> cases are checked here: they pin the stress
/// (A2) of falling diphthongs and hiatuses (mais, muito, partiu, órgão, caiu,
/// país).
/// </remarks>
public sealed class TextProsodyFixtureTests : IDisposable
{
    private const string FixturePath = "tests/fixtures/g2p/text_prosody_cases.json";

    private static readonly Lazy<JsonDocument> S_fixture =
        new(() => JsonDocument.Parse(File.ReadAllText(CliRunner.RepoPath(FixturePath))));

    private readonly string _dir = Directory.CreateTempSubdirectory("piper-text-prosody-").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    /// <summary>The <c>pt</c> cases of the fixture, by text.</summary>
    /// <returns>The case texts.</returns>
    public static TheoryData<string> PortugueseCases()
    {
        var data = new TheoryData<string>();
        foreach (JsonElement c in Cases())
        {
            data.Add(c.GetProperty("text").GetString()!);
        }

        return data;
    }

    [Fact]
    public void Fixture_HasPortugueseCases()
    {
        Assert.True(Cases().Count() >= 3, "expected the pt cases of text_prosody_cases.json");
    }

    /// <summary>
    /// The IDs and the prosody rows of the case text match the training side.
    /// </summary>
    /// <param name="text">The case text.</param>
    [Theory]
    [MemberData(nameof(PortugueseCases))]
    public void TextMode_PhonemeIdsAndProsodyMatchTrainingSide(string text)
    {
        JsonElement c = Cases().Single(e => e.GetProperty("text").GetString() == text);
        string configName = c.GetProperty("config").GetString()!;
        string configPath = Path.Join(_dir, configName + ".onnx.json");
        File.WriteAllText(
            configPath,
            S_fixture.Value.RootElement.GetProperty("configs").GetProperty(configName).GetRawText());
        PiperConfig config = PiperConfig.LoadFromFile(configPath);

#pragma warning disable IL2026 // the CLI suppresses the same warning at its call sites
        IPhonemizer phonemizer = Program.ResolveTextModePhonemizer(c.GetProperty("language").GetString()!, config);
#pragma warning restore IL2026
        (long[] ids, long[]? prosody) = PhonemeEncoder.EncodeDirect(phonemizer, text, config.PhonemeIdMap!);

        long[] expectedIds = [.. c.GetProperty("phoneme_ids").EnumerateArray().Select(v => v.GetInt64())];
        long[] expectedProsody =
        [
            .. c.GetProperty("prosody_features").EnumerateArray()
                .SelectMany(row => row.EnumerateArray().Select(v => v.GetInt64())),
        ];

        Assert.Equal(expectedIds, ids);
        Assert.NotNull(prosody);
        Assert.True(
            expectedProsody.SequenceEqual(prosody),
            $"{text}: prosody rows differ\n" +
            $"  expected A2 at IDs [{string.Join(", ", StressedIds(expectedProsody))}]\n" +
            $"  got      A2 at IDs [{string.Join(", ", StressedIds(prosody))}]\n" +
            $"  expected [{Rows(expectedProsody)}]\n" +
            $"  got      [{Rows(prosody)}]");
    }

    private static IEnumerable<JsonElement> Cases() =>
        S_fixture.Value.RootElement.GetProperty("cases").EnumerateArray()
            .Where(c => c.GetProperty("language").GetString() == "pt");

    private static IEnumerable<int> StressedIds(long[] flat) =>
        Enumerable.Range(0, flat.Length / 3).Where(i => flat[(i * 3) + 1] == 2);

    private static string Rows(long[] flat) =>
        string.Join(
            " ",
            Enumerable.Range(0, flat.Length / 3).Select(i => $"[{flat[i * 3]},{flat[(i * 3) + 1]},{flat[(i * 3) + 2]}]"));
}
