using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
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
/// <para>
/// The rows that expect a synthesis read one shared run per case
/// (<see cref="MergedRun"/>); the rows that expect an error, and the runs
/// with a <c>--speaker-embedding</c> file or another flag, start their own.
/// </para>
/// </summary>
public sealed class OnnxIoKindsJsonlCliTests
{
    private const string SidMaskCase = "fixture-426-sid-mask";

    private const string KindDefault = "default";
    private const string KindSpeakerId1 = "with_speaker_id_1";
    private const string KindNullIds = "null_ids";
    private const string KindJsonlEmbedding = "jsonl_speaker_embedding";
    private const string KindSpeakerId1AndEmbedding = "speaker_id_1_and_jsonl_speaker_embedding";

    /// <summary>The cases <see cref="JsonlIds_Null_MeanNotGiven"/> runs (their merged run has a null-ids line).</summary>
    private static readonly string[] S_nullIdCases = [SidMaskCase, "zero-shot-multilingual-prosody"];

    private static readonly ConcurrentDictionary<string, Lazy<MergedRun>> S_merged = new(StringComparer.Ordinal);

    /// <summary>
    /// JSONL phoneme ids, for every case and scenario: <c>default</c> (no
    /// speaker, no embedding; <c>--language</c> when the case has one),
    /// <c>with_embedding</c> (a <c>--speaker-embedding</c> file of the graph
    /// width) and <c>with_speaker_id_1</c> (JSONL <c>"speaker_id": 1</c>). The
    /// run and the warmup feed the expected values; an error case ends with
    /// its one contract line and leaves no file. <c>default</c> and
    /// <c>with_speaker_id_1</c> of a case that synthesizes are lines of the
    /// case's <see cref="MergedRun"/>.
    /// </summary>
    [Theory]
    [MemberData(nameof(FeedScenarios), MemberType = typeof(OnnxIoKindsCliTests))]
    public void JsonInput_FeedsTheExpectedValues(string name, string scenario)
    {
        JsonElement c = Case(name);
        JsonElement expected = c.GetProperty("expected_feed").GetProperty(scenario);
        bool isError = c.GetProperty("expect").GetString() == "error";

        if (!isError && scenario is KindDefault or KindSpeakerId1)
        {
            MergedRun run = Merged(name);
            AssertFeed(expected, run.Feed(scenario), run.Label(scenario));
            AssertFeed(WarmupExpectation(c), run.WarmupFeed(), $"{name} warmup");
            return;
        }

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
            case KindSpeakerId1:
                line = $"{{\"phoneme_ids\": {IdsJson()}, \"speaker_id\": 1}}";
                break;
        }

        (int exit, string stderr) = CliRunner.Run([line], [.. args]);

        if (isError)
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
    /// another width is one <c>wrong-dim</c> line with no file. The line of
    /// the resolved width is a line of the case's <see cref="MergedRun"/>
    /// when the case synthesizes.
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

        if (c.GetProperty("expect").GetString() == "error")
        {
            (exit, stderr) = CliRunner.Run(
                [$"{{\"phoneme_ids\": {IdsJson()}, \"speaker_embedding\": {EmbeddingJson(width)}}}"],
                [.. dir.BaseArgs, "--json-input", "--output-dir", dir.OutDir]);
            AssertContractFailure(exit, stderr, ErrorPrefix(c), dir);
            return;
        }

        MergedRun run = Merged(name);
        AssertFeed(
            c.GetProperty("expected_feed").GetProperty("with_embedding"),
            run.Feed(KindJsonlEmbedding),
            run.Label(KindJsonlEmbedding));
    }

    /// <summary>
    /// A graph that declares <c>sid</c> and <c>speaker_embedding</c>
    /// (fixture-426-sid-mask) gets both from a JSONL line with
    /// <c>"speaker_id": 1</c> and a <c>speaker_embedding</c> (a line of the
    /// case's <see cref="MergedRun"/>), or the <c>--speaker-embedding</c>
    /// file: sid 1, the embedding, mask 1. The expected values are the
    /// fixture's <c>with_embedding</c> feed with the <c>sid</c> of
    /// <c>with_speaker_id_1</c>.
    /// </summary>
    [Fact]
    public void JsonlSpeakerIdWithEmbedding_FeedsBoth()
    {
        JsonElement c = Case(SidMaskCase);
        int width = c.GetProperty("speaker_embedding_width").GetInt32();
        JsonElement feeds = c.GetProperty("expected_feed");
        IEnumerable<string> members = feeds.GetProperty("with_embedding").EnumerateObject().Select(p => p.Name == "sid"
            ? $"\"sid\": {feeds.GetProperty("with_speaker_id_1").GetProperty("sid").GetRawText()}"
            : $"\"{p.Name}\": {p.Value.GetRawText()}");
        JsonElement expected = JsonDocument.Parse("{" + string.Join(", ", members) + "}").RootElement;

        MergedRun run = Merged(SidMaskCase);
        Dictionary<string, Fed> feed = run.Feed(KindSpeakerId1AndEmbedding);
        AssertFeed(expected, feed, $"jsonl speaker_id 1 + speaker_embedding, {run.Label(KindSpeakerId1AndEmbedding)}");
        Assert.Equal([1.0], feed["sid"].Values);

        using var dir = new CaseDir(c);
        string emb = dir.WriteEmbedding(Enumerable.Repeat(1f / MathF.Sqrt(width), width).ToArray());
        (int exit, string stderr) = CliRunner.Run(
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
        JsonElement c = Case(field == "speaker_id" ? SidMaskCase : "zero-shot-multilingual-prosody");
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
    /// <c>--language</c>). The line is a line of the case's <see cref="MergedRun"/>.
    /// </summary>
    [Theory]
    [InlineData(SidMaskCase)]
    [InlineData("zero-shot-multilingual-prosody")]
    public void JsonlIds_Null_MeanNotGiven(string name)
    {
        JsonElement c = Case(name);
        MergedRun run = Merged(name);
        AssertFeed(c.GetProperty("expected_feed").GetProperty("default"), run.Feed(KindNullIds), run.Label(KindNullIds));
    }

    private static MergedRun Merged(string name) =>
        S_merged.GetOrAdd(name, n => new Lazy<MergedRun>(() => MergedRun.Start(n))).Value;

    /// <summary>
    /// One <c>--json-input</c> run of a case that synthesizes, with one JSONL
    /// line for each row of this class that expects a synthesis on it
    /// (<c>default</c>, <c>with_speaker_id_1</c>, null ids, a
    /// <c>speaker_embedding</c> of the resolved width, speaker id 1 with that
    /// embedding), started once and read by every such row. The CLI
    /// synthesizes the lines in order and prints one <c>[DBG] ONNX feed:</c>
    /// line per JSONL line, so the n-th feed line is line n's; each row checks
    /// its own line and WAV, and its failure names the case, the line and the
    /// run's other lines.
    /// <para>
    /// Not merged: an error ends the run at its line (and the exit code, the
    /// one error line and "no file" are the run's), and a flag such as
    /// <c>--speaker-embedding</c> applies to the whole run, so those rows
    /// start their own run.
    /// </para>
    /// </summary>
    private sealed class MergedRun
    {
        private readonly string _name;
        private readonly string[] _kinds;
        private readonly int _exit;
        private readonly string _stderr;
        private readonly string _outDir;
        private readonly List<Dictionary<string, Fed>> _feeds;

        private MergedRun(string name, string[] kinds, int exit, string stderr, string outDir)
        {
            _name = name;
            _kinds = kinds;
            _exit = exit;
            _stderr = stderr;
            _outDir = outDir;
            _feeds = FeedLines(stderr, warmup: false);
        }

        internal static MergedRun Start(string name)
        {
            JsonElement c = Case(name);
            Assert.True(c.GetProperty("expect").GetString() == "audio", $"{name}: only a case that synthesizes has a merged run");
            string ids = IdsJson();
            var lines = new List<(string Kind, string Json)> { (KindDefault, $"{{\"phoneme_ids\": {ids}}}") };
            JsonElement feeds = c.GetProperty("expected_feed");
            bool hasSpeakerId1 = feeds.TryGetProperty(KindSpeakerId1, out _);
            bool hasWidth = c.TryGetProperty("speaker_embedding_width", out JsonElement w) && w.ValueKind == JsonValueKind.Number;
            if (hasSpeakerId1)
            {
                lines.Add((KindSpeakerId1, $"{{\"phoneme_ids\": {ids}, \"speaker_id\": 1}}"));
            }

            if (S_nullIdCases.Contains(name))
            {
                lines.Add((KindNullIds, $"{{\"phoneme_ids\": {ids}, \"speaker_id\": null, \"language_id\": null}}"));
            }

            if (hasWidth)
            {
                lines.Add((KindJsonlEmbedding, $"{{\"phoneme_ids\": {ids}, \"speaker_embedding\": {EmbeddingJson(w.GetInt32())}}}"));
            }

            if (name == SidMaskCase)
            {
                lines.Add((KindSpeakerId1AndEmbedding,
                    $"{{\"phoneme_ids\": {ids}, \"speaker_id\": 1, \"speaker_embedding\": {EmbeddingJson(w.GetInt32())}}}"));
            }

            string outDir = SharedModels.NewDir("jsonl-" + name);
            (int exit, string stderr) = CliRunner.Run(
                lines.Select(l => l.Json), [.. CaseArgs(c), "--json-input", "--output-dir", outDir]);
            return new MergedRun(name, lines.Select(l => l.Kind).ToArray(), exit, stderr, outDir);
        }

        /// <summary>"&lt;case&gt; &lt;kind&gt; (JSONL line n of the run's k: ...)", for the failure messages.</summary>
        internal string Label(string kind) =>
            $"{_name} {kind} (JSONL line {Array.IndexOf(_kinds, kind) + 1} of one run of {_kinds.Length}: {string.Join(", ", _kinds)})";

        /// <summary>
        /// The feed of the line for <paramref name="kind"/>, after checking
        /// that the run exited 0, printed one feed line per JSONL line, and
        /// wrote that line's WAV.
        /// </summary>
        internal Dictionary<string, Fed> Feed(string kind)
        {
            int line = Array.IndexOf(_kinds, kind);
            Assert.True(line >= 0, $"the merged run of {_name} has no {kind} line ({string.Join(", ", _kinds)}); add it in MergedRun.Start");
            string label = Label(kind);
            Assert.True(_exit == 0, $"{label}: CLI exited {_exit}: {_stderr}");
            Assert.True(_feeds.Count == _kinds.Length, $"{label}: {_feeds.Count} feed lines for {_kinds.Length} JSONL lines: {_stderr}");
            AssertWav(Path.Join(_outDir, $"{line}.wav"), $"{label}: {_stderr}");
            return _feeds[line];
        }

        /// <summary>The one warmup feed of the run.</summary>
        internal Dictionary<string, Fed> WarmupFeed() => Assert.Single(FeedLines(_stderr, warmup: true));
    }
}
