using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.RegularExpressions;
using Xunit;
using static PiperPlus.Cli.Tests.OnnxIoKindsCliTests;

namespace PiperPlus.Cli.Tests;

/// <summary>
/// The JSONL input of the ONNX feed rule through the built CLI: phoneme ids
/// on every fixture model, <c>speaker_embedding</c> widths, and
/// <c>speaker_id</c> / <c>language_id</c> types (<c>[runtime_feed.jsonl_ids]</c>).
/// The cases and helpers are <see cref="OnnxIoKindsCliTests"/>'s; this class
/// is its own xUnit collection so it runs beside that one (each test starts
/// the CLI as a child process).
/// </summary>
public sealed class OnnxIoKindsJsonlCliTests
{
    /// <summary>
    /// JSONL phoneme ids, for every case and scenario: <c>default</c> (no
    /// speaker, no embedding; <c>--language</c> when the case has one),
    /// <c>with_embedding</c> (a <c>--speaker-embedding</c> file of the graph
    /// width) and <c>with_speaker_id_1</c> (JSONL <c>"speaker_id": 1</c>). The
    /// run and the warmup feed the expected values; an error case ends with
    /// its one contract line and leaves no file.
    /// </summary>
    [Theory]
    [MemberData(nameof(FeedScenarios), MemberType = typeof(OnnxIoKindsCliTests))]
    public void JsonInput_FeedsTheExpectedValues(string name, string scenario)
    {
        JsonElement c = Case(name);
        using var dir = new CaseDir(c);
        var args = new List<string>(dir.BaseArgs) { "--json-input", "--output-dir", dir.OutDir };
        string line = $"{{\"phoneme_ids\": {IdsJson()}}}";
        switch (scenario)
        {
            case "with_embedding":
                int width = c.GetProperty("speaker_embedding_width").GetInt32();
                args.Add("--speaker-embedding");
                args.Add(dir.WriteEmbedding(Enumerable.Repeat(1f / MathF.Sqrt(width), width).ToArray()));
                break;
            case "with_speaker_id_1":
                line = $"{{\"phoneme_ids\": {IdsJson()}, \"speaker_id\": 1}}";
                break;
        }

        (int exit, string stderr) = CliRunner.Run([line], [.. args]);
        JsonElement expected = c.GetProperty("expected_feed").GetProperty(scenario);

        if (c.GetProperty("expect").GetString() == "error")
        {
            AssertContractFailure(exit, stderr, ErrorPrefix(c), dir);
            if (c.GetProperty("error").GetString() == "output-missing")
            {
                // Refused before any run, the warmup's included.
                Assert.Empty(FeedLines(stderr, warmup: false));
                Assert.Empty(FeedLines(stderr, warmup: true));
                return;
            }

            AssertFeed(expected, Assert.Single(FeedLines(stderr, warmup: false)), $"{name} {scenario}");
            AssertFeed(WarmupExpectation(c), Assert.Single(FeedLines(stderr, warmup: true)), $"{name} warmup");
            return;
        }

        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        AssertWav(Path.Join(dir.OutDir, "0.wav"), stderr);
        AssertFeed(expected, Assert.Single(FeedLines(stderr, warmup: false)), $"{name} {scenario}");
        AssertFeed(WarmupExpectation(c), Assert.Single(FeedLines(stderr, warmup: true)), $"{name} warmup");
    }

    /// <summary>
    /// A JSONL <c>speaker_embedding</c> is never fitted: the resolved width
    /// (the graph's static width, else config.json's
    /// <c>speaker_embedding_dim</c>) feeds the values and mask 1 when declared,
    /// another width is one <c>wrong-dim</c> line with no file.
    /// </summary>
    [Theory]
    [MemberData(nameof(EmbeddingCases), MemberType = typeof(OnnxIoKindsCliTests))]
    public void JsonlSpeakerEmbedding_IsCheckedAgainstTheGraphWidth(string name)
    {
        JsonElement c = Case(name);
        using var dir = new CaseDir(c);
        int width = c.GetProperty("speaker_embedding_width").GetInt32();
        int wrong = c.GetProperty("wrong_dim_width").GetInt32();

        (int exit, string stderr) = CliRunner.Run(
            [$"{{\"phoneme_ids\": {IdsJson()}, \"speaker_embedding\": {EmbeddingJson(wrong)}}}"],
            [.. dir.BaseArgs, "--json-input", "--output-dir", dir.OutDir]);
        AssertContractFailure(exit, stderr, WrongDimPrefix, dir);

        (exit, stderr) = CliRunner.Run(
            [$"{{\"phoneme_ids\": {IdsJson()}, \"speaker_embedding\": {EmbeddingJson(width)}}}"],
            [.. dir.BaseArgs, "--json-input", "--output-dir", dir.OutDir]);
        if (c.GetProperty("expect").GetString() == "error")
        {
            AssertContractFailure(exit, stderr, ErrorPrefix(c), dir);
            return;
        }

        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        AssertWav(Path.Join(dir.OutDir, "0.wav"), stderr);
        AssertFeed(
            c.GetProperty("expected_feed").GetProperty("with_embedding"),
            Assert.Single(FeedLines(stderr, warmup: false)),
            $"{name} jsonl speaker_embedding");
    }

    /// <summary>
    /// A graph that declares <c>sid</c> and <c>speaker_embedding</c>
    /// (fixture-426-sid-mask) gets both from a JSONL line with
    /// <c>"speaker_id": 1</c> and a <c>speaker_embedding</c> (or the
    /// <c>--speaker-embedding</c> file): sid 1, the embedding, mask 1. The
    /// expected values are the fixture's <c>with_embedding</c> feed with the
    /// <c>sid</c> of <c>with_speaker_id_1</c>.
    /// </summary>
    [Fact]
    public void JsonlSpeakerIdWithEmbedding_FeedsBoth()
    {
        JsonElement c = Case("fixture-426-sid-mask");
        using var dir = new CaseDir(c);
        int width = c.GetProperty("speaker_embedding_width").GetInt32();
        JsonElement feeds = c.GetProperty("expected_feed");
        IEnumerable<string> members = feeds.GetProperty("with_embedding").EnumerateObject().Select(p => p.Name == "sid"
            ? $"\"sid\": {feeds.GetProperty("with_speaker_id_1").GetProperty("sid").GetRawText()}"
            : $"\"{p.Name}\": {p.Value.GetRawText()}");
        JsonElement expected = JsonDocument.Parse("{" + string.Join(", ", members) + "}").RootElement;

        (int exit, string stderr) = CliRunner.Run(
            [$"{{\"phoneme_ids\": {IdsJson()}, \"speaker_id\": 1, \"speaker_embedding\": {EmbeddingJson(width)}}}"],
            [.. dir.BaseArgs, "--json-input", "--output-dir", dir.OutDir]);
        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        AssertWav(Path.Join(dir.OutDir, "0.wav"), stderr);
        Dictionary<string, Fed> feed = Assert.Single(FeedLines(stderr, warmup: false));
        AssertFeed(expected, feed, "jsonl speaker_id 1 + speaker_embedding");
        Assert.Equal([1.0], feed["sid"].Values);

        string emb = dir.WriteEmbedding(Enumerable.Repeat(1f / MathF.Sqrt(width), width).ToArray());
        (exit, stderr) = CliRunner.Run(
            [$"{{\"phoneme_ids\": {IdsJson()}, \"speaker_id\": 1}}"],
            [.. dir.BaseArgs, "--json-input", "--output-dir", dir.OutDir, "--speaker-embedding", emb]);
        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        AssertFeed(expected, Assert.Single(FeedLines(stderr, warmup: false)), "jsonl speaker_id 1 + --speaker-embedding");
    }

    /// <summary>
    /// JSONL <c>speaker_id</c> / <c>language_id</c>: a JSON integer &gt;= 0
    /// only (<c>[runtime_feed.jsonl_ids]</c>). Anything else is one
    /// <c>piper-plus: &lt;field&gt;: &lt;code&gt;</c> line, exit 1, no file, in
    /// synthesis and in <c>--test-mode</c>.
    /// </summary>
    [Theory]
    [InlineData("speaker_id", "\"1\"", "wrong-dtype")]
    [InlineData("speaker_id", "1.5", "wrong-dtype")]
    [InlineData("speaker_id", "1.0", "wrong-dtype")]
    [InlineData("speaker_id", "1e0", "wrong-dtype")]
    [InlineData("speaker_id", "true", "wrong-dtype")]
    [InlineData("speaker_id", "[1]", "wrong-dtype")]
    [InlineData("speaker_id", "{}", "wrong-dtype")]
    [InlineData("speaker_id", "-1", "out-of-range")]
    [InlineData("language_id", "\"1\"", "wrong-dtype")]
    [InlineData("language_id", "1.5", "wrong-dtype")]
    [InlineData("language_id", "false", "wrong-dtype")]
    [InlineData("language_id", "-1", "out-of-range")]
    public void JsonlIds_ThatAreNotIntegersAtLeastZero_AreOneErrorLine(string field, string value, string code)
    {
        JsonElement c = Case(field == "speaker_id" ? "fixture-426-sid-mask" : "zero-shot-multilingual-prosody");
        using var dir = new CaseDir(c);
        string line = $"{{\"phoneme_ids\": {IdsJson()}, \"{field}\": {value}}}";
        string prefix = $"piper-plus: {field}: {code}";

        (int exit, string stderr) = CliRunner.Run([line], [.. dir.BaseArgs, "--json-input", "--output-dir", dir.OutDir]);
        AssertContractFailure(exit, stderr, prefix, dir);
        Assert.Empty(FeedLines(stderr, warmup: false));

        (exit, stderr) = CliRunner.Run([line], [.. dir.BaseArgs, "--json-input", "--test-mode"]);
        AssertContractFailure(exit, stderr, prefix, dir);
    }

    /// <summary>
    /// <c>null</c> ids mean "not given": the default feed (sid 0, lid from
    /// <c>--language</c>).
    /// </summary>
    [Theory]
    [InlineData("fixture-426-sid-mask")]
    [InlineData("zero-shot-multilingual-prosody")]
    public void JsonlIds_Null_MeanNotGiven(string name)
    {
        JsonElement c = Case(name);
        using var dir = new CaseDir(c);
        string line = $"{{\"phoneme_ids\": {IdsJson()}, \"speaker_id\": null, \"language_id\": null}}";

        (int exit, string stderr) = CliRunner.Run([line], [.. dir.BaseArgs, "--json-input", "--output-dir", dir.OutDir]);
        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        AssertFeed(c.GetProperty("expected_feed").GetProperty("default"), Assert.Single(FeedLines(stderr, warmup: false)), name);
    }
}
