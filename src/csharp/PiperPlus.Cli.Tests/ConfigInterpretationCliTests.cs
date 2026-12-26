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
/// How the CLI interprets config.json, end to end (Issues #1071, #1082;
/// <c>docs/spec/inference-input-contract.toml</c>, shared cases in
/// <c>tests/fixtures/config/config_interpretation_cases.json</c>, which
/// <c>PiperPlus.Core.Tests/ConfigInterpretationContractTests.cs</c> reads).
/// <para>
/// The scale cases set noise to 0 so the model output is deterministic: two
/// runs that feed the same scales write the same bytes, so "the config's
/// <c>inference</c> section reached the model" is checked by comparing with a
/// run that passes the same values as flags.
/// </para>
/// </summary>
public sealed class ConfigInterpretationCliTests : IDisposable
{
    private const string Model = "test/models/multilingual-test-medium.onnx";
    private const string ZeroShotModel = "test/models/zero-shot-test.onnx";
    private const string FixturePath = "tests/fixtures/config/config_interpretation_cases.json";
    private const string IdsLine = "{\"phoneme_ids\": [1, 10, 0, 11, 0, 12, 0, 13, 0, 14, 0, 12, 0, 11, 0, 10, 0, 2], \"language_id\": 0}";

    private static readonly Lazy<JsonDocument> S_fixture = new(
        () => JsonDocument.Parse(File.ReadAllText(CliRunner.RepoPath(FixturePath))));

    private readonly string _dir = Path.Join(Path.GetTempPath(), "piper-config-cli-" + Guid.NewGuid().ToString("N"));

    public ConfigInterpretationCliTests() => Directory.CreateDirectory(_dir);

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Fact]
    public void NoScaleFlags_UsesConfigInferenceSection()
    {
        string config = WriteConfig(Model, "lengthy.json", c =>
            c["inference"] = new JsonObject { ["noise_scale"] = 0, ["length_scale"] = 1.5, ["noise_w"] = 0 });

        byte[] fromConfig = Synthesize(Model, config);
        byte[] fromFlags = Synthesize(
            Model, CliRunner.RepoPath(Model) + ".json",
            "--noise-scale", "0", "--noise-w", "0", "--length-scale", "1.5");
        byte[] fallbackLength = Synthesize(
            Model, CliRunner.RepoPath(Model) + ".json",
            "--noise-scale", "0", "--noise-w", "0", "--length-scale", "1");

        Assert.Equal(fromFlags, fromConfig);
        Assert.NotEqual(fallbackLength.Length, fromConfig.Length);
    }

    [Fact]
    public void ExplicitFlag_WinsOverConfig()
    {
        string config = WriteConfig(Model, "lengthy.json", c =>
            c["inference"] = new JsonObject { ["noise_scale"] = 0, ["length_scale"] = 1.5, ["noise_w"] = 0 });

        byte[] explicitOne = Synthesize(Model, config, "--length-scale", "1");
        byte[] reference = Synthesize(
            Model, CliRunner.RepoPath(Model) + ".json",
            "--noise-scale", "0", "--noise-w", "0", "--length-scale", "1");

        Assert.Equal(reference, explicitOne);
    }

    [Fact]
    public void LegacyNoiseScaleWKey_IsRead()
    {
        // Without the legacy key the fallback noise_w (0.5) would make the
        // output random, so the two runs would differ.
        string config = WriteConfig(Model, "legacy.json", c =>
            c["inference"] = new JsonObject { ["noise_scale"] = 0, ["length_scale"] = 1, ["noise_scale_w"] = 0 });

        byte[] fromConfig = Synthesize(Model, config);
        byte[] reference = Synthesize(
            Model, CliRunner.RepoPath(Model) + ".json",
            "--noise-scale", "0", "--noise-w", "0", "--length-scale", "1");

        Assert.Equal(reference, fromConfig);
    }

    [Fact]
    public void NoInferenceSection_IsAccepted()
    {
        string config = WriteConfig(Model, "no-inference.json", c => c.Remove("inference"));

        byte[] fromConfig = Synthesize(Model, config, "--noise-scale", "0", "--noise-w", "0");
        byte[] reference = Synthesize(
            Model, CliRunner.RepoPath(Model) + ".json",
            "--noise-scale", "0", "--noise-w", "0", "--length-scale", "1");

        Assert.Equal(reference, fromConfig);
    }

    [Theory]
    [InlineData("espeak")]
    [InlineData("text")]
    [InlineData("Multilingual")]
    public void UnsupportedPhonemeType_FailsAtLoad(string phonemeType)
    {
        string config = WriteConfig(Model, "phoneme-type.json", c => c["phoneme_type"] = phonemeType);

        (int exit, string stderr) = Run(Model, config);

        Assert.NotEqual(0, exit);
        Assert.Contains("piper-plus: config: unsupported-phoneme-type", stderr, StringComparison.Ordinal);
    }

    /// <summary>
    /// A <c>phoneme_type</c> that is not a string (JSON null, a number) is
    /// unsupported too; only an absent key means multilingual.
    /// </summary>
    /// <param name="rawJson">The value written into config.json as is.</param>
    [Theory]
    [InlineData("null")]
    [InlineData("1")]
    public void NonStringPhonemeType_FailsAtLoad(string rawJson)
    {
        string config = WriteConfig(Model, "phoneme-type-raw.json", c => c["phoneme_type"] = JsonNode.Parse(rawJson));

        (int exit, string stderr) = Run(Model, config);

        Assert.NotEqual(0, exit);
        Assert.Contains("piper-plus: config: unsupported-phoneme-type", stderr, StringComparison.Ordinal);
    }

    /// <summary>
    /// A <c>speaker_embedding_dim</c> that is not a JSON integer fails with
    /// the contract's code, not a JSON type error, even when it reads as the
    /// graph's width (<c>"192"</c>).
    /// </summary>
    /// <summary>
    /// A scale the config.json <c>inference</c> section gives is checked
    /// after it fills an unset flag, with the same range as a flag
    /// (<c>docs/spec/inference-input-contract.toml</c> <c>[scales]</c>,
    /// #1084): out of range, the CLI exits 1 with
    /// <c>piper-plus: scales: &lt;code&gt; (...)</c> at the start of a line and
    /// writes no audio. <c>noise_scale_w</c> is the legacy key for
    /// <c>noise_w</c>.
    /// </summary>
    /// <param name="key">The key written into the <c>inference</c> section.</param>
    /// <param name="value">Its out-of-range value.</param>
    /// <param name="expected">The start of the error line.</param>
    [Theory]
    [InlineData("noise_scale", 6.0, "piper-plus: scales: noise-scale-out-of-range (noise_scale=6, expected [0, 5])")]
    [InlineData("length_scale", 0.0, "piper-plus: scales: length-scale-out-of-range (length_scale=0, expected (0, 5])")]
    [InlineData("noise_w", -1.0, "piper-plus: scales: noise-w-out-of-range (noise_w=-1, expected [0, 5])")]
    [InlineData("noise_scale_w", 5.5, "piper-plus: scales: noise-w-out-of-range (noise_w=5.5, expected [0, 5])")]
    public void OutOfRangeConfigScale_IsRejected(string key, double value, string expected)
    {
        string config = WriteConfig(Model, "bad-scale.json", c => c["inference"] = new JsonObject { [key] = value });
        string outDir = Path.Join(_dir, "out-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(outDir);

        (int exit, string stderr) = CliRunner.Run(
            [IdsLine],
            "--model", CliRunner.RepoPath(Model), "--config", config, "--json-input",
            "--output-dir", outDir, "--no-warmup", "--quiet");

        Assert.Equal(1, exit);
        Assert.True(
            stderr.Split('\n').Any(line => line.StartsWith(expected, StringComparison.Ordinal)),
            $"no line starts with \"{expected}\":\n{stderr}");
        Assert.Empty(Directory.GetFiles(outDir));
    }

    /// <summary>
    /// The check is on the value that reaches the model: a flag wins over an
    /// out-of-range config value, which is then not used and not rejected.
    /// </summary>
    [Fact]
    public void OutOfRangeConfigScale_OverriddenByFlag_IsAccepted()
    {
        string config = WriteConfig(Model, "bad-length.json", c =>
            c["inference"] = new JsonObject { ["noise_scale"] = 0, ["length_scale"] = 0, ["noise_w"] = 0 });

        byte[] overridden = Synthesize(Model, config, "--length-scale", "1");
        byte[] reference = Synthesize(
            Model, CliRunner.RepoPath(Model) + ".json",
            "--noise-scale", "0", "--noise-w", "0", "--length-scale", "1");

        Assert.Equal(reference, overridden);
    }

    /// <summary>
    /// A config.json <c>speaker_embedding_dim</c> that is not a JSON integer
    /// fails the load with <c>invalid-config-dim</c> (#1082).
    /// </summary>
    /// <param name="rawJson">The value written into config.json as is.</param>
    [Theory]
    [InlineData("192.5")]
    [InlineData("\"192\"")]
    [InlineData("true")]
    public void NonIntegerConfigSpeakerEmbeddingDim_FailsAtLoad(string rawJson)
    {
        string config = WriteConfig(ZeroShotModel, "zs-raw.json", c => c["speaker_embedding_dim"] = JsonNode.Parse(rawJson));

        (int exit, string stderr) = Run(ZeroShotModel, config);

        Assert.NotEqual(0, exit);
        Assert.Contains("piper-plus: speaker_embedding: invalid-config-dim", stderr, StringComparison.Ordinal);
    }

    [Fact]
    public void ConfigSpeakerEmbeddingDim_MismatchWithGraph_FailsAtLoad()
    {
        string config = WriteConfig(ZeroShotModel, "zs-256.json", c => c["speaker_embedding_dim"] = 256);

        (int exit, string stderr) = Run(ZeroShotModel, config);

        Assert.NotEqual(0, exit);
        Assert.Contains("piper-plus: speaker_embedding: config-dim-mismatch", stderr, StringComparison.Ordinal);
    }

    [Fact]
    public void ConfigSpeakerEmbeddingDim_MatchingGraph_Loads()
    {
        string config = WriteConfig(ZeroShotModel, "zs-192.json", c => c["speaker_embedding_dim"] = 192);

        (int exit, string stderr) = Run(ZeroShotModel, config);

        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
    }

    /// <summary>
    /// A <c>--speaker-embedding</c> file of another width is zero-padded or
    /// cut to a zero-shot model's width (the test model has
    /// <c>speaker_embedding</c> [1, 192] and no <c>speaker_embedding_mask</c>)
    /// with the warning the Rust / Go / C++ CLIs give, and synthesizes
    /// (#1422 / #1429). A model with the mask fails with <c>wrong-dim</c>
    /// instead (<c>SpeakerEmbeddingFileTests.ModelWithMask_IsNotFitted</c>).
    /// </summary>
    /// <param name="count">The values written to the file.</param>
    [Theory]
    [InlineData(100)]
    [InlineData(256)]
    public void SpeakerEmbeddingFile_OfOtherWidth_IsFittedForZeroShotModel(int count)
    {
        string embedding = Path.Join(_dir, $"emb-{count}.bin");
        File.WriteAllBytes(embedding, new byte[count * sizeof(float)]);
        string outDir = Path.Join(_dir, "out-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(outDir);

        // Without --quiet, which hides the warning as in the Rust CLI.
        (int exit, string stderr) = CliRunner.Run(
            [IdsLine],
            "--model", CliRunner.RepoPath(ZeroShotModel),
            "--config", CliRunner.RepoPath(ZeroShotModel) + ".json", "--json-input",
            "--output-dir", outDir, "--no-warmup", "--speaker-embedding", embedding);

        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        Assert.Contains(
            $"Speaker embedding has {count} values, expected 192; padding/truncating", stderr, StringComparison.Ordinal);
        Assert.DoesNotContain("wrong-dim", stderr, StringComparison.Ordinal);
        Assert.True(File.Exists(Path.Join(outDir, "0.wav")), stderr);
    }

    /// <summary>
    /// An empty <c>--speaker-embedding</c> file (no values) is rejected, also
    /// for a zero-shot model: only a file with at least one value is padded.
    /// Both forms: a 0-byte raw file and a <c>.npy</c> of <c>shape (0,)</c>.
    /// </summary>
    /// <param name="npy">Write a <c>.npy</c> of shape <c>(0,)</c> instead of a 0-byte raw file.</param>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SpeakerEmbeddingFile_Empty_IsRejected(bool npy)
    {
        string embedding = Path.Join(_dir, npy ? "empty.npy" : "empty.bin");
        File.WriteAllBytes(embedding, npy ? EmptyNpy() : []);
        string outDir = Path.Join(_dir, "out-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(outDir);

        (int exit, string stderr) = CliRunner.Run(
            [IdsLine],
            "--model", CliRunner.RepoPath(ZeroShotModel),
            "--config", CliRunner.RepoPath(ZeroShotModel) + ".json", "--json-input",
            "--output-dir", outDir, "--no-warmup", "--speaker-embedding", embedding);

        // One "piper-plus: speaker_embedding: unreadable" line (#1471,
        // docs/spec/onnx-io-signature.toml [runtime_feed.cli]).
        Assert.NotEqual(0, exit);
        Assert.Contains("piper-plus: speaker_embedding: unreadable", stderr, StringComparison.Ordinal);
        Assert.Contains(npy ? "holds no values" : "non-zero multiple of 4", stderr, StringComparison.Ordinal);
        Assert.DoesNotContain("padding/truncating", stderr, StringComparison.Ordinal);
        Assert.Empty(Directory.GetFiles(outDir));
    }

    [Fact]
    public void LoadSpeakerEmbedding_ReturnsValuesAsStored()
    {
        float[] stored = [1f, 2f, 3f];
        string path = Path.Join(_dir, "three.bin");
        byte[] bytes = new byte[stored.Length * sizeof(float)];
        Buffer.BlockCopy(stored, 0, bytes, 0, bytes.Length);
        File.WriteAllBytes(path, bytes);

        Assert.Equal(stored, SpeakerEmbeddingFile.Load(path));
    }

    /// <summary>The <c>phoneme_type</c> cases the runtime accepts (no <c>expected_error</c>).</summary>
    /// <returns>The case names.</returns>
    public static TheoryData<string> AcceptedPhonemeTypeCases()
    {
        var data = new TheoryData<string>();
        foreach (JsonElement c in S_fixture.Value.RootElement.GetProperty("phoneme_type").GetProperty("cases").EnumerateArray())
        {
            if (!c.TryGetProperty("expected_error", out _))
            {
                data.Add(c.GetProperty("name").GetString()!);
            }
        }

        return data;
    }

    /// <summary>
    /// The phonemizer --text mode builds from a config, for the language the
    /// CLI resolves (<c>--language</c> omitted) and for an explicit
    /// <c>--language en</c>: <c>phoneme_type</c> alone decides it. An
    /// openjtalk config reads the whole text with
    /// <see cref="JapanesePhonemizer"/> and writes no PAD, also when its
    /// <c>language_id_map</c> has two languages (case
    /// <c>openjtalk_multi_language</c>), as the Python runtime does
    /// (<c>docs/spec/inference-input-contract.toml</c> <c>[phoneme_type]</c>).
    /// </summary>
    /// <param name="name">The fixture case.</param>
    [Theory]
    [MemberData(nameof(AcceptedPhonemeTypeCases))]
    public void PhonemeType_PicksPhonemizerAndLayout(string name)
    {
        JsonElement c = PhonemeTypeCase(name);
        PiperConfig config = PiperConfig.LoadFromFile(WritePhonemeTypeConfig(c));
        bool openjtalk = c.GetProperty("expected_kind").GetString() == "openjtalk";

        Assert.Equal(!openjtalk, Program.UsesTrainingLayout(config));
        foreach (string language in new[] { Program.DefaultTextLanguage(config), "en" })
        {
#pragma warning disable IL2026 // the CLI suppresses the same warning at its call sites
            IPhonemizer phonemizer = Program.ResolveTextModePhonemizer(language, config);
#pragma warning restore IL2026
            if (openjtalk)
            {
                Assert.IsType<JapanesePhonemizer>(phonemizer);
            }
            else
            {
                Assert.IsType<MultilingualPhonemizer>(phonemizer);
            }
        }
    }

    /// <summary>
    /// End to end: <c>--test-mode --text</c> prints the IDs inference gets.
    /// An inline phoneme block needs no OpenJTalk dictionary; openjtalk writes
    /// <c>BOS, a, i, EOS</c> (no PAD), the other kinds
    /// <c>BOS, PAD, a, PAD, i, PAD, EOS</c>. With and without <c>--language</c>.
    /// </summary>
    /// <param name="name">The fixture case.</param>
    [Theory]
    [MemberData(nameof(AcceptedPhonemeTypeCases))]
    public void PhonemeType_TestModeIdsFollowTheKind(string name)
    {
        JsonElement c = PhonemeTypeCase(name);
        string configPath = WritePhonemeTypeConfig(c);
        Dictionary<string, int[]> map = PiperConfig.LoadFromFile(configPath).PhonemeIdMap!;
        int bos = map["^"][0], eos = map["$"][0], pad = map["_"][0], a = map["a"][0], i = map["i"][0];
        long[] expected = c.GetProperty("expected_kind").GetString() == "openjtalk"
            ? [bos, a, i, eos]
            : [bos, pad, a, pad, i, pad, eos];

        foreach (string[] language in new[] { Array.Empty<string>(), ["--language", "en"] })
        {
            (int exit, string stderr) = CliRunner.Run(
                [],
                ["--test-mode", "--config", configPath, "--text", "[[ a i ]]", .. language]);

            Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
            Match m = Regex.Match(stderr, @"\[test-mode\] phoneme_ids\(\d+\): \[([^\]]*)\]");
            Assert.True(m.Success, stderr);
            long[] ids = m.Groups[1].Value.Split(", ", StringSplitOptions.RemoveEmptyEntries).Select(long.Parse).ToArray();
            Assert.Equal(expected, ids);
        }
    }

    private static JsonElement PhonemeTypeCase(string name) =>
        S_fixture.Value.RootElement.GetProperty("phoneme_type").GetProperty("cases").EnumerateArray()
            .Single(c => c.GetProperty("name").GetString() == name);

    /// <summary>
    /// The multilingual test model's config with the case's
    /// <c>phoneme_type</c> (removed when absent) and its optional
    /// <c>config</c> keys written next to it.
    /// </summary>
    private string WritePhonemeTypeConfig(JsonElement c) =>
        WriteConfig(Model, "phoneme-type-" + c.GetProperty("name").GetString() + ".json", root =>
        {
            root.Remove("phoneme_type");
            if (c.GetProperty("present").GetBoolean())
            {
                root["phoneme_type"] = JsonNode.Parse(c.GetProperty("value").GetRawText());
            }

            if (c.TryGetProperty("config", out JsonElement extra))
            {
                foreach (JsonProperty p in extra.EnumerateObject())
                {
                    root[p.Name] = JsonNode.Parse(p.Value.GetRawText());
                }
            }
        });

    /// <summary>A version 1.0 <c>.npy</c> file of float32 and <c>shape (0,)</c>.</summary>
    private static byte[] EmptyNpy()
    {
        string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (0,), }";
        header = header.PadRight(64 - 10 - 1) + "\n";
        byte[] text = System.Text.Encoding.ASCII.GetBytes(header);
        byte[] head = [0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y', 1, 0, (byte)text.Length, 0];
        return [.. head, .. text];
    }

    private string WriteConfig(string model, string name, Action<JsonObject> edit)
    {
        JsonObject config = JsonNode.Parse(File.ReadAllText(CliRunner.RepoPath(model) + ".json"))!.AsObject();
        edit(config);
        string path = Path.Join(_dir, name);
        File.WriteAllText(path, config.ToJsonString());
        return path;
    }

    private (int Exit, string Stderr) Run(string model, string config, params string[] extra)
    {
        string outDir = Path.Join(_dir, "out-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(outDir);
        return CliRunner.Run(
            [IdsLine],
            [
                "--model", CliRunner.RepoPath(model), "--config", config, "--json-input",
                "--output-dir", outDir, "--no-warmup", "--quiet", .. extra,
            ]);
    }

    private byte[] Synthesize(string model, string config, params string[] extra)
    {
        string outDir = Path.Join(_dir, "out-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(outDir);
        (int exit, string stderr) = CliRunner.Run(
            [IdsLine],
            [
                "--model", CliRunner.RepoPath(model), "--config", config, "--json-input",
                "--output-dir", outDir, "--no-warmup", "--quiet", .. extra,
            ]);
        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        return File.ReadAllBytes(Path.Join(outDir, "0.wav"));
    }
}
