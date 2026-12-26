using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.RegularExpressions;
using Xunit;

namespace PiperPlus.Cli.Tests;

/// <summary>
/// The ONNX feed rule (<c>docs/spec/onnx-io-signature.toml</c> <c>[runtime_feed]</c>
/// and <c>[runtime_feed.cli]</c> / <c>[runtime_feed.jsonl_ids]</c>) through the
/// built CLI: <c>--json-input</c> phoneme ids, <c>--text</c>, <c>--text --streaming</c>,
/// <c>--speaker-embedding</c> files and JSONL <c>speaker_embedding</c>, with the
/// warmup on.
/// <para>
/// Cases: <c>tests/fixtures/onnx_io_kinds/cases.json</c>. The values fed are
/// read from the <c>[DBG] ONNX feed: ...</c> line <c>--debug</c> prints before
/// each run (and <c>[DBG] ONNX feed (warmup): ...</c> for the warmup) and
/// compared with the case's <c>expected_feed</c>. The
/// <c>--speaker-embedding</c> file is fitted to the width resolved at load
/// (the graph's axis, else config.json's <c>speaker_embedding_dim</c>) only for
/// a zero-shot model (speaker_embedding without speaker_embedding_mask,
/// <c>docs/spec/inference-input-contract.toml</c> <c>[speaker_embedding.file]</c>);
/// a model with the mask takes the values as they are, and a width that is
/// not the graph's is <c>piper-plus: speaker_embedding: wrong-dim</c>.
/// </para>
/// <para>
/// A failing CLI writes the contract error as one line starting with
/// <c>piper-plus: </c> on stderr, no stack trace, exits non-zero, and leaves
/// no output file (an existing one is not truncated).
/// </para>
/// </summary>
public sealed partial class OnnxIoKindsCliTests
{
    private const string CasesFixture = "tests/fixtures/onnx_io_kinds/cases.json";
    private const string ContractPrefix = "piper-plus: ";
    private const string WrongDimPrefix = "piper-plus: speaker_embedding: wrong-dim";
    private const string DurationsDtypePrefix = "piper-plus: durations: wrong-dtype";
    private const string DurationsLinePrefix = "piper-plus: durations:";

    /// <summary>An SSML document of two segments (two syntheses).</summary>
    private const string Ssml = "<speak>One.<break time=\"100ms\"/>Two.</speak>";

    /// <summary><see cref="Ssml"/> as a JSONL <c>text</c> line.</summary>
    private const string SsmlJsonl = "{\"text\": \"<speak>One.<break time=\\\"100ms\\\"/>Two.</speak>\"}";

    private static readonly string[] S_conditioningInputs =
        ["sid", "lid", "speaker_embedding", "speaker_embedding_mask"];

    private static readonly Lazy<JsonDocument> S_fixture = new(
        () => JsonDocument.Parse(File.ReadAllText(CliRunner.RepoPath(CasesFixture))));

    public static TheoryData<string> AudioCases() => CasesWhere(c => c.GetProperty("expect").GetString() == "audio");

    public static TheoryData<string> ErrorCases() => CasesWhere(c => c.GetProperty("expect").GetString() == "error");

    /// <summary>Cases whose graph takes an embedding without a mask is not fitted: those with a mask.</summary>
    public static TheoryData<string> MaskCases() => CasesWhere(c => c.GetProperty("inputs").TryGetProperty("speaker_embedding_mask", out _)
        && c.GetProperty("expect").GetString() != "load-error");

    public static TheoryData<string> EmbeddingCases() => CasesWhere(c => c.TryGetProperty("speaker_embedding_width", out JsonElement w)
        && w.ValueKind == JsonValueKind.Number
        && c.GetProperty("expect").GetString() != "load-error");

    public static TheoryData<string> LoadErrorCases() => CasesWhere(c => c.GetProperty("expect").GetString() == "load-error");

    /// <summary>Every (case, scenario) pair of <c>expected_feed</c>.</summary>
    public static TheoryData<string, string> FeedScenarios()
    {
        var data = new TheoryData<string, string>();
        foreach (JsonElement c in S_fixture.Value.RootElement.GetProperty("cases").EnumerateArray())
        {
            if (!c.TryGetProperty("expected_feed", out JsonElement feeds))
            {
                continue;
            }

            foreach (JsonProperty scenario in feeds.EnumerateObject())
            {
                data.Add(c.GetProperty("name").GetString()!, scenario.Name);
            }
        }

        return data;
    }

    /// <summary>
    /// JSONL phoneme ids, for every case and scenario: <c>default</c> (no
    /// speaker, no embedding; <c>--language</c> when the case has one),
    /// <c>with_embedding</c> (a <c>--speaker-embedding</c> file of the graph
    /// width) and <c>with_speaker_id_1</c> (JSONL <c>"speaker_id": 1</c>). The
    /// run and the warmup feed the expected values; an error case ends with
    /// its one contract line and leaves no file.
    /// </summary>
    [Theory]
    [MemberData(nameof(FeedScenarios))]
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
    /// <c>--text</c> to a WAV file and <c>--text --streaming</c> to stdout, for
    /// every case, feed the <c>default</c> values (the text phonemized, no
    /// speaker, no embedding).
    /// </summary>
    [Theory]
    [MemberData(nameof(AudioCases))]
    public void Text_AndStreaming_FeedTheDefaultValues(string name)
    {
        JsonElement c = Case(name);
        using var dir = new CaseDir(c);
        JsonElement expected = c.GetProperty("expected_feed").GetProperty("default");
        string wav = Path.Join(dir.Root, "text.wav");

        (int exit, string stderr) = CliRunner.Run([], [.. dir.BaseArgs, "--text", "One.", "--output-file", wav]);
        Assert.True(exit == 0, $"--text exited {exit}: {stderr}");
        AssertWav(wav, stderr);
        AssertFeed(expected, Assert.Single(FeedLines(stderr, warmup: false)), $"{name} --text");

        (exit, byte[] stdout, stderr) = CliRunner.RunCapturingStdout([], [.. dir.BaseArgs, "--text", "One.", "--streaming"]);
        Assert.True(exit == 0, $"--streaming exited {exit}: {stderr}");
        Assert.NotEmpty(stdout);
        AssertFeed(expected, Assert.Single(FeedLines(stderr, warmup: false)), $"{name} --streaming");
    }

    /// <summary>
    /// An error case through <c>--text</c> and <c>--text --streaming</c>: one
    /// contract line, non-zero exit, and neither the output file nor the
    /// timing file is created.
    /// </summary>
    [Theory]
    [MemberData(nameof(ErrorCases))]
    public void Text_ErrorCase_FailsWithOneLineAndNoFile(string name)
    {
        JsonElement c = Case(name);
        using var dir = new CaseDir(c);
        string wav = Path.Join(dir.OutDir, "text.wav");
        string timing = Path.Join(dir.OutDir, "text.json");

        (int exit, string stderr) = CliRunner.Run([], [.. dir.BaseArgs, "--text", "One.", "--output-file", wav, "--output-timing", timing]);
        AssertContractFailure(exit, stderr, ErrorPrefix(c), dir);

        (exit, byte[] stdout, stderr) = CliRunner.RunCapturingStdout([], [.. dir.BaseArgs, "--text", "One.", "--streaming"]);
        AssertContractFailure(exit, stderr, ErrorPrefix(c), dir);
        Assert.Empty(stdout);
    }

    /// <summary>
    /// A synthesis that fails does not truncate an output file that is
    /// already there (<c>--output-file</c> in JSONL and in <c>--text</c> mode).
    /// </summary>
    [Theory]
    [MemberData(nameof(ErrorCases))]
    public void ErrorCase_LeavesAnExistingOutputFileAlone(string name)
    {
        JsonElement c = Case(name);
        using var dir = new CaseDir(c);
        string existing = Path.Join(dir.Root, "existing.wav");
        byte[] content = [1, 2, 3, 4, 5, 6, 7, 8];
        File.WriteAllBytes(existing, content);

        (int exit, string stderr) = CliRunner.Run(
            [$"{{\"phoneme_ids\": {IdsJson()}}}"], [.. dir.BaseArgs, "--json-input", "--output-file", existing]);
        AssertContractFailure(exit, stderr, ErrorPrefix(c), dir);
        Assert.Equal(content, File.ReadAllBytes(existing));

        (exit, stderr) = CliRunner.Run([], [.. dir.BaseArgs, "--text", "One.", "--output-file", existing]);
        AssertContractFailure(exit, stderr, ErrorPrefix(c), dir);
        Assert.Equal(content, File.ReadAllBytes(existing));
    }

    /// <summary>
    /// A model with a speaker_embedding_mask takes a <c>--speaker-embedding</c>
    /// file as it is: another width than the graph's is one
    /// <c>piper-plus: speaker_embedding: wrong-dim</c> line, before any run,
    /// with no output file.
    /// </summary>
    [Theory]
    [MemberData(nameof(MaskCases))]
    public void SpeakerEmbeddingFile_OfAnotherWidth_IsWrongDim(string name)
    {
        JsonElement c = Case(name);
        using var dir = new CaseDir(c);
        int wrong = c.GetProperty("wrong_dim_width").GetInt32();
        string emb = dir.WriteEmbedding(Enumerable.Repeat(1f / MathF.Sqrt(wrong), wrong).ToArray());

        (int exit, string stderr) = CliRunner.Run(
            [$"{{\"phoneme_ids\": {IdsJson()}}}"],
            [.. dir.BaseArgs, "--json-input", "--output-dir", dir.OutDir, "--speaker-embedding", emb]);
        AssertContractFailure(exit, stderr, WrongDimPrefix, dir);
        Assert.Empty(FeedLines(stderr, warmup: false));

        (exit, stderr) = CliRunner.Run([], [.. dir.BaseArgs, "--text", "One.", "--output-file", Path.Join(dir.OutDir, "t.wav"), "--speaker-embedding", emb]);
        AssertContractFailure(exit, stderr, WrongDimPrefix, dir);
    }

    /// <summary>
    /// A JSONL <c>speaker_embedding</c> is never fitted: the resolved width
    /// (the graph's static width, else config.json's
    /// <c>speaker_embedding_dim</c>) feeds the values and mask 1 when declared,
    /// another width is one <c>wrong-dim</c> line with no file.
    /// </summary>
    [Theory]
    [MemberData(nameof(EmbeddingCases))]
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
    /// A zero-shot model (no mask) still gets a shorter file padded to its
    /// width: the file's values, then zeros. For the symbolic graph the width
    /// is config.json's <c>speaker_embedding_dim</c> (192).
    /// </summary>
    [Theory]
    [InlineData("zero-shot-multilingual-prosody")]
    [InlineData("symbolic-embedding-width")]
    public void SpeakerEmbeddingFile_Shorter_IsPaddedForZeroShot(string name)
    {
        JsonElement c = Case(name);
        using var dir = new CaseDir(c);
        string emb = dir.WriteEmbedding(Enumerable.Repeat(0.1f, 100).ToArray());

        (int exit, string stderr) = CliRunner.Run(
            [$"{{\"phoneme_ids\": {IdsJson()}}}"],
            [.. dir.BaseArgs, "--json-input", "--output-dir", dir.OutDir, "--speaker-embedding", emb]);
        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        AssertWav(Path.Join(dir.OutDir, "0.wav"), stderr);

        Dictionary<string, Fed> feed = Assert.Single(FeedLines(stderr, warmup: false));
        Fed embedding = feed["speaker_embedding"];
        Assert.Equal([1L, c.GetProperty("speaker_embedding_width").GetInt64()], embedding.Shape);
        Assert.All(embedding.Values.Take(100), v => Assert.Equal(0.1f, (float)v));
        Assert.All(embedding.Values.Skip(100), v => Assert.Equal(0.0, v));
        Assert.Contains(
            $"[WRN] Speaker embedding has 100 values, expected {c.GetProperty("speaker_embedding_width").GetInt32()}; padding/truncating",
            Lines(stderr));
    }

    /// <summary>
    /// A <c>load-error</c> case (symbolic width, no <c>speaker_embedding_dim</c>
    /// in config.json) ends the CLI at load with one
    /// <c>piper-plus: speaker_embedding: dim-unknown</c> line, exit 1, no
    /// stack trace and no file, in JSONL and <c>--text</c>, with no run.
    /// </summary>
    [Theory]
    [MemberData(nameof(LoadErrorCases))]
    public void LoadErrorCase_FailsWithOneLineAndNoFile(string name)
    {
        JsonElement c = Case(name);
        string prefix = ErrorPrefix(c);
        using var dir = new CaseDir(c);

        (int exit, string stderr) = CliRunner.Run(
            [$"{{\"phoneme_ids\": {IdsJson()}}}"], [.. dir.BaseArgs, "--json-input", "--output-dir", dir.OutDir]);
        AssertContractFailure(exit, stderr, prefix, dir);
        Assert.Equal(1, exit);
        Assert.Empty(FeedLines(stderr, warmup: false));
        Assert.Empty(FeedLines(stderr, warmup: true));

        (exit, stderr) = CliRunner.Run([], [.. dir.BaseArgs, "--text", "One.", "--output-file", Path.Join(dir.OutDir, "t.wav")]);
        AssertContractFailure(exit, stderr, prefix, dir);
        Assert.Equal(1, exit);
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
    /// int64-durations: the audio is written, and stderr has one line per
    /// synthesis that starts with <c>piper-plus: durations: wrong-dtype</c>.
    /// </summary>
    [Fact]
    public void NonFloat32Durations_WarnAndTheAudioIsWritten()
    {
        JsonElement c = Case("int64-durations");
        Assert.Equal(
            DurationsDtypePrefix,
            S_fixture.Value.RootElement.GetProperty("warnings").GetProperty(c.GetProperty("warning").GetString()!).GetString());
        using var dir = new CaseDir(c);

        (int exit, string stderr) = CliRunner.Run(
            [$"{{\"phoneme_ids\": {IdsJson()}}}"], [.. dir.BaseArgs, "--json-input", "--output-dir", dir.OutDir]);
        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        AssertWav(Path.Join(dir.OutDir, "0.wav"), stderr);
        Assert.Single(Lines(stderr), l => l.StartsWith(DurationsDtypePrefix, StringComparison.Ordinal));

        string wav = Path.Join(dir.Root, "text.wav");
        (exit, stderr) = CliRunner.Run([], [.. dir.BaseArgs, "--text", "One.", "--output-file", wav]);
        Assert.True(exit == 0, $"--text exited {exit}: {stderr}");
        AssertWav(wav, stderr);
        Assert.Single(Lines(stderr), l => l.StartsWith(DurationsDtypePrefix, StringComparison.Ordinal));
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

    /// <summary>
    /// A <c>--speaker-embedding</c> file the CLI cannot use is one
    /// <c>piper-plus: speaker_embedding: file-not-found</c> (no such path) or
    /// <c>unreadable</c> (cannot be opened, a malformed .npy, a raw file whose
    /// size is not a multiple of 4) line, no "[ERR] ", exit 1, no file, in
    /// JSONL and in <c>--text</c> mode.
    /// </summary>
    [Theory]
    [InlineData("missing", "file-not-found")]
    [InlineData("missing-dir", "file-not-found")]
    [InlineData("raw-5-bytes", "unreadable")]
    [InlineData("empty", "unreadable")]
    [InlineData("npy-bad-version", "unreadable")]
    [InlineData("npy-truncated", "unreadable")]
    [InlineData("directory", "unreadable")]
    [InlineData("npy-shape-0", "unreadable")]
    public void SpeakerEmbeddingFile_ThatCannotBeRead_IsOneErrorLine(string kind, string code)
    {
        JsonElement c = Case("zero-shot-multilingual-prosody");
        using var dir = new CaseDir(c);
        string path = Path.Join(dir.Root, "speaker.bin");
        switch (kind)
        {
            case "missing":
                break;
            case "missing-dir":
                path = Path.Join(dir.Root, "no-such-dir", "speaker.npy");
                break;
            case "raw-5-bytes":
                File.WriteAllBytes(path, [1, 2, 3, 4, 5]);
                break;
            case "empty":
                File.WriteAllBytes(path, []);
                break;
            case "npy-bad-version":
                File.WriteAllBytes(path, [0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y', 9, 0, 0, 0]);
                break;
            case "npy-truncated":
                File.WriteAllBytes(path, [0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y', 1]);
                break;
            case "directory":
                path = Path.Join(dir.Root, "a-directory");
                Directory.CreateDirectory(path);
                break;
            case "npy-shape-0":
                // A valid .npy whose shape holds no values.
                string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (0,), }";
                header = header.PadRight(64 - 10 - 1) + "\n";
                File.WriteAllBytes(path, [0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y', 1, 0,
                    (byte)header.Length, 0, .. System.Text.Encoding.ASCII.GetBytes(header)]);
                break;
        }

        string prefix = $"piper-plus: speaker_embedding: {code}";
        (int exit, string stderr) = CliRunner.Run(
            [$"{{\"phoneme_ids\": {IdsJson()}}}"],
            [.. dir.BaseArgs, "--json-input", "--output-dir", dir.OutDir, "--speaker-embedding", path]);
        AssertContractFailure(exit, stderr, prefix, dir);

        (exit, stderr) = CliRunner.Run([], [.. dir.BaseArgs, "--text", "One.", "--output-file", Path.Join(dir.OutDir, "t.wav"), "--speaker-embedding", path]);
        AssertContractFailure(exit, stderr, prefix, dir);
    }

    /// <summary>
    /// <c>--output-timing</c> when the durations cannot be used (int64
    /// durations, or no durations output): the audio is written, no timing
    /// file is created (an existing one is left as it was), exit 0, and stderr
    /// has exactly one line with <c>piper-plus: durations:</c>, of the form
    /// <c>piper-plus: durations: &lt;code&gt; (&lt;reason&gt;); no timing written to &lt;path&gt;</c>
    /// (no session wrong-dtype warning besides it), also with <c>--quiet</c>.
    /// JSONL and <c>--text</c>. A model with float32 durations writes it.
    /// </summary>
    [Theory]
    [InlineData("int64-durations", "wrong-dtype", false)]
    [InlineData("int64-durations", "wrong-dtype", true)]
    [InlineData("legacy-upstream-multispeaker", "missing", false)]
    [InlineData("legacy-upstream-multispeaker", "missing", true)]
    [InlineData("zero-shot-multilingual-prosody", null, false)]
    public void OutputTiming_WithoutUsableDurations_WritesTheAudioAndOneLine(string name, string? code, bool quiet)
    {
        JsonElement c = Case(name);
        using var dir = new CaseDir(c);
        string[] baseArgs = quiet ? [.. dir.BaseArgs.Where(a => a != "--debug"), "--quiet"] : dir.BaseArgs;
        string timing = Path.Join(dir.OutDir, "timing.json");

        string wav = Path.Join(dir.OutDir, "text.wav");
        (int exit, string stderr) = CliRunner.Run([], [.. baseArgs, "--text", "One.", "--output-file", wav, "--output-timing", timing]);
        Assert.True(exit == 0, $"--text exited {exit}: {stderr}");
        AssertWav(wav, stderr);
        AssertTimingOutcome(stderr, timing, code);

        (exit, stderr) = CliRunner.Run(
            [$"{{\"phoneme_ids\": {IdsJson()}}}"],
            [.. baseArgs, "--json-input", "--output-dir", dir.OutDir, "--output-timing", timing]);
        Assert.True(exit == 0, $"JSONL exited {exit}: {stderr}");
        AssertWav(Path.Join(dir.OutDir, "0.wav"), stderr);
        AssertTimingOutcome(stderr, Path.Join(dir.OutDir, "timing_001.json"), code);
    }

    /// <summary>
    /// JSONL with N lines and <c>--output-timing</c>: one
    /// <c>piper-plus: durations:</c> line per timing file not written, and an
    /// existing timing file is left as it was.
    /// </summary>
    [Fact]
    public void OutputTiming_Jsonl_OneLinePerTimingFileNotWritten()
    {
        JsonElement c = Case("int64-durations");
        using var dir = new CaseDir(c);
        string timing = Path.Join(dir.Root, "timing.json");
        string kept = Path.Join(dir.Root, "timing_002.json");
        File.WriteAllText(kept, "old");
        string line = $"{{\"phoneme_ids\": {IdsJson()}}}";

        (int exit, string stderr) = CliRunner.Run(
            [line, line, line], [.. dir.BaseArgs, "--json-input", "--output-dir", dir.OutDir, "--output-timing", timing]);
        Assert.True(exit == 0, $"JSONL exited {exit}: {stderr}");
        string[] lines = Lines(stderr).Where(l => l.Contains(DurationsLinePrefix, StringComparison.Ordinal)).ToArray();
        Assert.Equal(3, lines.Length);
        for (int i = 0; i < 3; i++)
        {
            string path = Path.Join(dir.Root, $"timing_{i + 1:D3}.json");
            Assert.Equal(
                $"piper-plus: durations: wrong-dtype (the model's durations output is int64, expected float32); no timing written to {path}",
                lines[i]);
        }

        Assert.Equal("old", File.ReadAllText(kept));
        Assert.False(File.Exists(Path.Join(dir.Root, "timing_001.json")));
    }

    /// <summary>
    /// SSML input is synthesized segment by segment, so with
    /// <c>--output-timing</c> no timing is written: the audio is, exit 0, and
    /// one line says why: <c>unavailable</c> for a model with float32
    /// durations, <c>wrong-dtype</c> / <c>missing</c> for a model without
    /// usable durations (one line, not one per segment). <c>--text</c> and
    /// JSONL <c>text</c>, also with <c>--quiet</c>.
    /// </summary>
    [Theory]
    [InlineData("zero-shot-multilingual-prosody", "unavailable", false)]
    [InlineData("zero-shot-multilingual-prosody", "unavailable", true)]
    [InlineData("int64-durations", "wrong-dtype", false)]
    [InlineData("legacy-upstream-multispeaker", "missing", false)]
    public void OutputTiming_Ssml_WritesTheAudioAndOneLine(string name, string code, bool quiet)
    {
        JsonElement c = Case(name);
        using var dir = new CaseDir(c);
        string[] baseArgs = quiet ? [.. dir.BaseArgs.Where(a => a != "--debug"), "--quiet"] : dir.BaseArgs;
        string timing = Path.Join(dir.OutDir, "timing.json");

        string wav = Path.Join(dir.OutDir, "ssml.wav");
        (int exit, string stderr) = CliRunner.Run([], [.. baseArgs, "--text", Ssml, "--output-file", wav, "--output-timing", timing]);
        Assert.True(exit == 0, $"--text SSML exited {exit}: {stderr}");
        AssertWav(wav, stderr);
        AssertTimingOutcome(stderr, timing, code);

        (exit, stderr) = CliRunner.Run(
            [SsmlJsonl],
            [.. baseArgs, "--json-input", "--output-dir", dir.OutDir, "--output-timing", timing]);
        Assert.True(exit == 0, $"JSONL SSML exited {exit}: {stderr}");
        AssertWav(Path.Join(dir.OutDir, "0.wav"), stderr);
        AssertTimingOutcome(stderr, Path.Join(dir.OutDir, "timing_001.json"), code);
    }

    /// <summary>
    /// SSML without <c>--output-timing</c>: the segments go through the CLI's
    /// logger, so a non-float32 durations output warns once per segment
    /// synthesis, as the other paths do (int64-durations).
    /// </summary>
    [Fact]
    public void Ssml_NonFloat32Durations_WarnsPerSegment()
    {
        JsonElement c = Case("int64-durations");
        using var dir = new CaseDir(c);
        string wav = Path.Join(dir.OutDir, "ssml.wav");

        (int exit, string stderr) = CliRunner.Run([], [.. dir.BaseArgs, "--text", Ssml, "--output-file", wav]);
        Assert.True(exit == 0, $"--text SSML exited {exit}: {stderr}");
        AssertWav(wav, stderr);
        Assert.Equal(2, Lines(stderr).Count(l => l.StartsWith(DurationsDtypePrefix, StringComparison.Ordinal)));

        (exit, stderr) = CliRunner.Run(
            [SsmlJsonl],
            [.. dir.BaseArgs, "--json-input", "--output-dir", dir.OutDir]);
        Assert.True(exit == 0, $"JSONL SSML exited {exit}: {stderr}");
        Assert.Equal(2, Lines(stderr).Count(l => l.StartsWith(DurationsDtypePrefix, StringComparison.Ordinal)));
    }

    /// <summary>
    /// The timing file is written and no durations line is printed
    /// (<paramref name="code"/> null), or no file and exactly one
    /// <c>piper-plus: durations: &lt;code&gt; (...); no timing written to &lt;path&gt;</c>
    /// line, with nothing in front of it, and no other line that mentions
    /// <c>piper-plus: durations:</c>.
    /// </summary>
    private static void AssertTimingOutcome(string stderr, string timingPath, string? code)
    {
        string[] lines = Lines(stderr);
        Assert.DoesNotContain(lines, l => l.StartsWith("[ERR]", StringComparison.Ordinal));
        if (code is null)
        {
            Assert.True(File.Exists(timingPath), $"no {Path.GetFileName(timingPath)}: {stderr}");
            Assert.DoesNotContain(lines, l => l.Contains(DurationsLinePrefix, StringComparison.Ordinal));
            return;
        }

        Assert.False(File.Exists(timingPath), $"{Path.GetFileName(timingPath)} was written");
        string line = Assert.Single(lines, l => l.Contains(DurationsLinePrefix, StringComparison.Ordinal));
        Assert.StartsWith($"{DurationsLinePrefix} {code} (", line, StringComparison.Ordinal);
        Assert.EndsWith($"); no timing written to {timingPath}", line, StringComparison.Ordinal);
        Assert.Single(lines, l => l.StartsWith(ContractPrefix, StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("0", 0)]
    [InlineData("1", 1)]
    [InlineData("null", null)]
    [InlineData("2147483647", int.MaxValue)]
    public void JsonlIdParser_AcceptsIntegersAtLeastZeroAndNull(string json, int? expected)
    {
        using JsonDocument doc = JsonDocument.Parse(json);
        Assert.Equal(expected, JsonlIdParser.Read(doc.RootElement, "speaker_id"));
        Assert.Null(JsonlIdParser.Read(null, "speaker_id"));
    }

    [Theory]
    [InlineData("2147483648", "out-of-range")]
    [InlineData("99999999999999999999", "out-of-range")]
    [InlineData("-0.5", "wrong-dtype")]
    [InlineData("\"x\"", "wrong-dtype")]
    public void JsonlIdParser_RefusesTheRest(string json, string code)
    {
        using JsonDocument doc = JsonDocument.Parse(json);
        FormatException ex = Assert.Throws<FormatException>(() => JsonlIdParser.Read(doc.RootElement, "language_id"));
        Assert.StartsWith($"piper-plus: language_id: {code} ", ex.Message, StringComparison.Ordinal);
    }

    /// <summary>
    /// The error line: a contract message alone (also when wrapped), without
    /// .NET's " (Parameter '...')" or a second line; anything else keeps the
    /// "[ERR] " form.
    /// </summary>
    [Fact]
    public void SynthesisErrorLine_WritesTheContractMessageAlone()
    {
        ArgumentException wrongDim = WrongDim(new float[193]);
        Assert.Equal(
            "piper-plus: speaker_embedding: wrong-dim (got 193 values, the model's speaker_embedding input is 192 wide) on line 3",
            Program.SynthesisErrorLine(wrongDim, "Synthesis failed on line 3", 3));

        var wrapped = new InvalidOperationException("outer", new InvalidOperationException("piper-plus: output: missing (x)\nsecond line"));
        Assert.Equal("piper-plus: output: missing (x)", Program.SynthesisErrorLine(wrapped, "Synthesis failed", null));

        Assert.Equal(
            "[ERR] Synthesis failed: boom",
            Program.SynthesisErrorLine(new InvalidOperationException("boom"), "Synthesis failed", null));

        // As OnnxFeed.Build throws it: .NET appends " (Parameter 'speakerEmbedding')".
        static ArgumentException WrongDim(float[] speakerEmbedding) => new(
            $"piper-plus: speaker_embedding: wrong-dim (got {speakerEmbedding.Length} values, the model's speaker_embedding input is 192 wide)",
            nameof(speakerEmbedding));
    }

    // ------------------------------------------------------------------
    // Helpers
    // ------------------------------------------------------------------
    private static TheoryData<string> CasesWhere(Func<JsonElement, bool> predicate)
    {
        var data = new TheoryData<string>();
        foreach (JsonElement c in S_fixture.Value.RootElement.GetProperty("cases").EnumerateArray())
        {
            if (predicate(c))
            {
                data.Add(c.GetProperty("name").GetString()!);
            }
        }

        return data;
    }

    private static JsonElement Case(string name) =>
        S_fixture.Value.RootElement.GetProperty("cases").EnumerateArray()
            .Single(c => c.GetProperty("name").GetString() == name);

    private static string ErrorPrefix(JsonElement c) =>
        S_fixture.Value.RootElement.GetProperty("errors").GetProperty(c.GetProperty("error").GetString()!).GetString()!;

    private static string IdsJson() =>
        "[" + string.Join(", ", S_fixture.Value.RootElement.GetProperty("phoneme_ids")
            .EnumerateArray().Select(v => v.GetInt64())) + "]";

    private static string EmbeddingJson(int width) =>
        "[" + string.Join(", ", Enumerable.Repeat((1f / MathF.Sqrt(width)).ToString("R", CultureInfo.InvariantCulture), width)) + "]";

    private static string[] Lines(string stderr) =>
        stderr.Split('\n').Select(l => l.TrimEnd('\r')).Where(l => l.Length > 0).ToArray();

    /// <summary>
    /// The CLI failed as <c>[runtime_feed.cli]</c> says: non-zero exit, the
    /// error as exactly one stderr line that starts with
    /// <paramref name="prefix"/>, no other line that starts with
    /// <c>piper-plus: </c> and is an error, no stack trace, and no file in
    /// the output directory.
    /// </summary>
    private static void AssertContractFailure(int exit, string stderr, string prefix, CaseDir dir)
    {
        Assert.True(exit != 0, $"CLI exited 0: {stderr}");
        string[] lines = Lines(stderr);
        Assert.Single(lines, l => l.StartsWith(prefix, StringComparison.Ordinal));
        Assert.Single(lines, l => l.StartsWith(ContractPrefix, StringComparison.Ordinal));
        Assert.DoesNotContain(lines, l => l.StartsWith("[ERR]", StringComparison.Ordinal));
        Assert.DoesNotContain(lines, l => l.TrimStart().StartsWith("at ", StringComparison.Ordinal));
        Assert.DoesNotContain("Stack trace", stderr, StringComparison.Ordinal);
        Assert.DoesNotContain("(Parameter '", stderr, StringComparison.Ordinal);
        Assert.Empty(Directory.GetFiles(dir.OutDir, "*", SearchOption.AllDirectories));
    }

    private static void AssertWav(string path, string stderr)
    {
        Assert.True(File.Exists(path), $"no {Path.GetFileName(path)}: {stderr}");
        Assert.True(new FileInfo(path).Length > 44, $"{Path.GetFileName(path)} holds no samples");
    }

    /// <summary>The <c>[DBG] ONNX feed: ...</c> (or warmup) lines of stderr, parsed.</summary>
    private static List<Dictionary<string, Fed>> FeedLines(string stderr, bool warmup)
    {
        string marker = warmup ? "[DBG] ONNX feed (warmup): " : "[DBG] ONNX feed: ";
        var feeds = new List<Dictionary<string, Fed>>();
        foreach (string line in Lines(stderr).Where(l => l.StartsWith(marker, StringComparison.Ordinal)))
        {
            var feed = new Dictionary<string, Fed>(StringComparer.Ordinal);
            foreach (string part in line[marker.Length..].Split("; "))
            {
                Match m = FeedPart().Match(part);
                Assert.True(m.Success, $"unreadable feed entry \"{part}\" in {line}");
                long[] shape = m.Groups["shape"].Value.Split(',', StringSplitOptions.RemoveEmptyEntries)
                    .Select(s => long.Parse(s, CultureInfo.InvariantCulture)).ToArray();
                double[] values = [];
                if (m.Groups["kind"].Success)
                {
                    double[] listed = m.Groups["values"].Value.Split(',')
                        .Select(s => double.Parse(s, CultureInfo.InvariantCulture)).ToArray();
                    values = m.Groups["kind"].Value == "fill"
                        ? Enumerable.Repeat(listed[0], (int)shape.Aggregate(1L, (a, b) => a * b)).ToArray()
                        : listed;
                }

                feed[m.Groups["name"].Value] = new Fed(m.Groups["dtype"].Value, shape, values);
            }

            feeds.Add(feed);
        }

        return feeds;
    }

    /// <summary>
    /// The warmup passes no language: <c>expected_feed.default</c> with lid 0.
    /// </summary>
    private static JsonElement WarmupExpectation(JsonElement c)
    {
        JsonElement expected = c.GetProperty("expected_feed").GetProperty("default");
        IEnumerable<string> members = expected.EnumerateObject().Select(p => p.Name == "lid"
            ? "\"lid\": {\"dtype\": \"int64\", \"shape\": [1], \"fill\": 0}"
            : $"\"{p.Name}\": {p.Value.GetRawText()}");
        return JsonDocument.Parse("{" + string.Join(", ", members) + "}").RootElement;
    }

    private static void AssertFeed(JsonElement expected, Dictionary<string, Fed> feed, string label)
    {
        string[] expectedNames = expected.EnumerateObject().Select(p => p.Name).OrderBy(n => n, StringComparer.Ordinal).ToArray();
        string[] fedNames = feed.Keys.Where(k => S_conditioningInputs.Contains(k)).OrderBy(n => n, StringComparer.Ordinal).ToArray();
        Assert.True(expectedNames.SequenceEqual(fedNames), $"{label}: fed [{string.Join(", ", fedNames)}], expected [{string.Join(", ", expectedNames)}]");

        foreach (JsonProperty p in expected.EnumerateObject())
        {
            Fed got = feed[p.Name];
            Assert.True(p.Value.GetProperty("dtype").GetString() == got.Dtype, $"{label}: {p.Name} dtype {got.Dtype}");
            long[] shape = p.Value.GetProperty("shape").EnumerateArray().Select(v => v.GetInt64()).ToArray();
            Assert.True(shape.SequenceEqual(got.Shape), $"{label}: {p.Name} shape [{string.Join(",", got.Shape)}]");
            double[] want = p.Value.TryGetProperty("fill", out JsonElement fill)
                ? Enumerable.Repeat(fill.GetDouble(), (int)shape.Aggregate(1L, (a, b) => a * b)).ToArray()
                : p.Value.GetProperty("values").EnumerateArray().Select(v => v.GetDouble()).ToArray();
            Assert.True(want.Length == got.Values.Length, $"{label}: {p.Name} has {got.Values.Length} values, expected {want.Length}");
            for (int i = 0; i < want.Length; i++)
            {
                Assert.True(Math.Abs(want[i] - got.Values[i]) <= 1e-7, $"{label}: {p.Name}[{i}] = {got.Values[i]}, expected {want[i]}");
            }
        }
    }

    [GeneratedRegex(@"^(?<name>\S+) (?<dtype>\w+)\[(?<shape>[\d,]*)\](?: (?<kind>fill|values) (?<values>\S+))?$")]
    private static partial Regex FeedPart();

    private sealed record Fed(string Dtype, long[] Shape, double[] Values);

    /// <summary>
    /// A temporary copy of the case's model and config (so the optimized-model
    /// cache stays out of the fixture directory), an empty output directory,
    /// and the arguments every run shares (<c>--debug</c>, and
    /// <c>--language</c> when the case has one).
    /// </summary>
    private sealed class CaseDir : IDisposable
    {
        internal CaseDir(JsonElement c)
        {
            Root = Path.Join(Path.GetTempPath(), "piper-onnx-io-cli-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(Root);
            string model = Path.Join(Root, "model.onnx");
            File.Copy(CliRunner.RepoPath(c.GetProperty("model").GetString()!), model);
            File.Copy(CliRunner.RepoPath(c.GetProperty("config").GetString()!), model + ".json");
            OutDir = Path.Join(Root, "out");
            Directory.CreateDirectory(OutDir);

            var args = new List<string> { "--model", model, "--config", model + ".json", "--debug" };
            if (c.TryGetProperty("language", out JsonElement l) && l.ValueKind == JsonValueKind.String)
            {
                args.Add("--language");
                args.Add(l.GetString()!);
            }

            BaseArgs = [.. args];
        }

        internal string Root { get; }

        internal string OutDir { get; }

        internal string[] BaseArgs { get; }

        internal string WriteEmbedding(float[] values)
        {
            string path = Path.Join(Root, $"speaker-{values.Length}.bin");
            File.WriteAllBytes(path, values.SelectMany(BitConverter.GetBytes).ToArray());
            return path;
        }

        public void Dispose()
        {
            Directory.Delete(Root, recursive: true);
        }
    }
}
