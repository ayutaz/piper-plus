using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using Xunit;

namespace PiperPlus.Cli.Tests;

/// <summary>
/// The ONNX feed rule (<c>docs/spec/onnx-io-signature.toml</c> <c>[runtime_feed]</c>)
/// through the CLI: <c>--json-input</c> phoneme ids, warmup on, and
/// <c>--speaker-embedding</c> files for the kinds that take an embedding.
/// <para>
/// Cases: <c>tests/fixtures/onnx_io_kinds/cases.json</c>. The
/// <c>--speaker-embedding</c> file is fitted to 192 values only for a zero-shot
/// model (speaker_embedding without speaker_embedding_mask,
/// <c>docs/spec/inference-input-contract.toml</c> <c>[speaker_embedding.file]</c>);
/// a model with the mask takes the values as they are.
/// </para>
/// </summary>
public sealed class OnnxIoKindsCliTests
{
    private const string CasesFixture = "tests/fixtures/onnx_io_kinds/cases.json";
    private const string WrongDtypePrefix = "piper-plus: output: wrong-dtype";

    private static readonly Lazy<JsonDocument> S_fixture = new(
        () => JsonDocument.Parse(File.ReadAllText(CliRunner.RepoPath(CasesFixture))));

    public static TheoryData<string> AllCases()
    {
        var data = new TheoryData<string>();
        foreach (JsonElement c in S_fixture.Value.RootElement.GetProperty("cases").EnumerateArray())
        {
            data.Add(c.GetProperty("name").GetString()!);
        }

        return data;
    }

    public static TheoryData<string> EmbeddingCases()
    {
        var data = new TheoryData<string>();
        foreach (JsonElement c in S_fixture.Value.RootElement.GetProperty("cases").EnumerateArray())
        {
            if (c.TryGetProperty("speaker_embedding_dim", out JsonElement d) && d.ValueKind == JsonValueKind.Number)
            {
                data.Add(c.GetProperty("name").GetString()!);
            }
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(AllCases))]
    public void JsonInput_NoEmbedding_FollowsTheFeedRule(string name)
    {
        RunCase(name, embeddingValues: null);
    }

    /// <summary>
    /// An embedding file of the graph width: fed as is (256 for the v1.12
    /// voice-cloning kind with a mask), with sid still fed when declared.
    /// </summary>
    [Theory]
    [MemberData(nameof(EmbeddingCases))]
    public void SpeakerEmbeddingFile_OfTheGraphWidth_FollowsTheFeedRule(string name)
    {
        int dim = Case(name).GetProperty("speaker_embedding_dim").GetInt32();
        RunCase(name, Enumerable.Repeat(1f / MathF.Sqrt(dim), dim).ToArray());
    }

    /// <summary>
    /// A zero-shot model (no mask) still gets a shorter file padded to 192.
    /// </summary>
    [Fact]
    public void SpeakerEmbeddingFile_Shorter_IsPaddedForZeroShot()
    {
        RunCase("zero-shot-multilingual-prosody", Enumerable.Repeat(0.1f, 100).ToArray());
    }

    private static void RunCase(string name, float[]? embeddingValues)
    {
        JsonElement c = Case(name);
        string dir = Path.Join(Path.GetTempPath(), "piper-onnx-io-cli-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            // A copy, so the optimized-model cache stays out of the fixture directory.
            string model = Path.Join(dir, "model.onnx");
            File.Copy(CliRunner.RepoPath(c.GetProperty("model").GetString()!), model);
            File.Copy(CliRunner.RepoPath(c.GetProperty("config").GetString()!), model + ".json");
            string outDir = Path.Join(dir, "out");
            Directory.CreateDirectory(outDir);

            string ids = "[" + string.Join(", ", S_fixture.Value.RootElement.GetProperty("phoneme_ids")
                .EnumerateArray().Select(v => v.GetInt64())) + "]";
            string line = c.TryGetProperty("language_id", out JsonElement l) && l.ValueKind == JsonValueKind.Number
                ? $"{{\"phoneme_ids\": {ids}, \"language_id\": {l.GetInt32()}}}"
                : $"{{\"phoneme_ids\": {ids}}}";

            var args = new List<string>
            {
                "--model", model, "--config", model + ".json", "--json-input", "--output-dir", outDir,
            };
            if (embeddingValues is not null)
            {
                string emb = Path.Join(dir, "speaker.bin");
                File.WriteAllBytes(emb, embeddingValues.SelectMany(BitConverter.GetBytes).ToArray());
                args.Add("--speaker-embedding");
                args.Add(emb);
            }

            (int exit, string stderr) = CliRunner.Run([line], [.. args]);

            if (c.GetProperty("expect").GetString() == "error")
            {
                Assert.True(exit != 0, $"CLI exited 0 for an FP16 output: {stderr}");
                Assert.Contains(WrongDtypePrefix, stderr, StringComparison.Ordinal);

                // The warmup meets the output first: it warns and the load
                // goes on, then the synthesis fails (onnx-io-signature.toml
                // [runtime_feed]).
                Assert.Contains(
                    "[WRN] Warmup failed (non-fatal, inference will still work): " + WrongDtypePrefix,
                    stderr,
                    StringComparison.Ordinal);
                return;
            }

            Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
            string wav = Path.Join(outDir, "0.wav");
            Assert.True(File.Exists(wav), $"no 0.wav: {stderr}");
            Assert.True(new FileInfo(wav).Length > 44, "0.wav holds no samples");
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static JsonElement Case(string name) =>
        S_fixture.Value.RootElement.GetProperty("cases").EnumerateArray()
            .Single(c => c.GetProperty("name").GetString() == name);
}
