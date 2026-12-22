using System;
using System.IO;
using System.Text.Json.Nodes;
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
    private const string IdsLine = "{\"phoneme_ids\": [1, 10, 0, 11, 0, 12, 0, 13, 0, 14, 0, 12, 0, 11, 0, 10, 0, 2], \"language_id\": 0}";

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

    [Fact]
    public void SpeakerEmbeddingFile_OfWrongWidth_IsRejected()
    {
        // 100 floats for a model whose speaker_embedding is 192 wide: the CLI
        // used to zero-pad it to 192 and synthesize anyway.
        string embedding = Path.Join(_dir, "short.bin");
        File.WriteAllBytes(embedding, new byte[100 * sizeof(float)]);

        (int exit, string stderr) = Run(
            ZeroShotModel, CliRunner.RepoPath(ZeroShotModel) + ".json", "--speaker-embedding", embedding);

        Assert.NotEqual(0, exit);
        Assert.Contains("piper-plus: speaker_embedding: wrong-dim", stderr, StringComparison.Ordinal);
    }

    [Fact]
    public void LoadSpeakerEmbedding_ReturnsValuesAsStored()
    {
        float[] stored = [1f, 2f, 3f];
        string path = Path.Join(_dir, "three.bin");
        byte[] bytes = new byte[stored.Length * sizeof(float)];
        Buffer.BlockCopy(stored, 0, bytes, 0, bytes.Length);
        File.WriteAllBytes(path, bytes);

        Assert.Equal(stored, Program.LoadSpeakerEmbedding(path));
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
