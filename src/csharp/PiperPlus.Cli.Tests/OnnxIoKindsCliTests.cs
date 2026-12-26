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
/// <c>--speaker-embedding</c> file is fitted to 192 values only for a zero-shot
/// model (speaker_embedding without speaker_embedding_mask,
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

    private static readonly string[] S_conditioningInputs =
        ["sid", "lid", "speaker_embedding", "speaker_embedding_mask"];

    private static readonly Lazy<JsonDocument> S_fixture = new(
        () => JsonDocument.Parse(File.ReadAllText(CliRunner.RepoPath(CasesFixture))));

    public static TheoryData<string> AudioCases() => CasesWhere(c => c.GetProperty("expect").GetString() == "audio");

    public static TheoryData<string> ErrorCases() => CasesWhere(c => c.GetProperty("expect").GetString() == "error");

    /// <summary>Cases whose graph takes an embedding without a mask is not fitted: those with a mask.</summary>
    public static TheoryData<string> MaskCases() => CasesWhere(c => c.GetProperty("inputs").TryGetProperty("speaker_embedding_mask", out _));

    public static TheoryData<string> EmbeddingCases() => CasesWhere(c => c.TryGetProperty("speaker_embedding_width", out JsonElement w)
        && w.ValueKind == JsonValueKind.Number);

    /// <summary>Every (case, scenario) pair of <c>expected_feed</c>.</summary>
    public static TheoryData<string, string> FeedScenarios()
    {
        var data = new TheoryData<string, string>();
        foreach (JsonElement c in S_fixture.Value.RootElement.GetProperty("cases").EnumerateArray())
        {
            foreach (JsonProperty scenario in c.GetProperty("expected_feed").EnumerateObject())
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
    /// A JSONL <c>speaker_embedding</c> is never fitted: the graph width (192
    /// when symbolic) feeds the values and mask 1 when declared, another width
    /// is one <c>wrong-dim</c> line with no file.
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
    /// A zero-shot model (no mask) still gets a shorter file padded to 192:
    /// the file's values, then zeros.
    /// </summary>
    [Fact]
    public void SpeakerEmbeddingFile_Shorter_IsPaddedForZeroShot()
    {
        JsonElement c = Case("zero-shot-multilingual-prosody");
        using var dir = new CaseDir(c);
        string emb = dir.WriteEmbedding(Enumerable.Repeat(0.1f, 100).ToArray());

        (int exit, string stderr) = CliRunner.Run(
            [$"{{\"phoneme_ids\": {IdsJson()}}}"],
            [.. dir.BaseArgs, "--json-input", "--output-dir", dir.OutDir, "--speaker-embedding", emb]);
        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        AssertWav(Path.Join(dir.OutDir, "0.wav"), stderr);

        Dictionary<string, Fed> feed = Assert.Single(FeedLines(stderr, warmup: false));
        Fed embedding = feed["speaker_embedding"];
        Assert.Equal([1L, 192L], embedding.Shape);
        Assert.All(embedding.Values.Take(100), v => Assert.Equal(0.1f, (float)v));
        Assert.All(embedding.Values.Skip(100), v => Assert.Equal(0.0, v));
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
    /// file is created, one <c>piper-plus: durations: </c> warning line, exit
    /// 0 (JSONL, <c>--text</c>). A model with float32 durations writes it.
    /// </summary>
    [Theory]
    [InlineData("int64-durations", "piper-plus: durations: wrong-dtype")]
    [InlineData("legacy-upstream-multispeaker", "piper-plus: durations: missing")]
    [InlineData("zero-shot-multilingual-prosody", null)]
    public void OutputTiming_WithoutUsableDurations_WritesTheAudioAndWarns(string name, string? warning)
    {
        JsonElement c = Case(name);
        using var dir = new CaseDir(c);
        string timing = Path.Join(dir.OutDir, "timing.json");

        string wav = Path.Join(dir.OutDir, "text.wav");
        (int exit, string stderr) = CliRunner.Run([], [.. dir.BaseArgs, "--text", "One.", "--output-file", wav, "--output-timing", timing]);
        Assert.True(exit == 0, $"--text exited {exit}: {stderr}");
        AssertWav(wav, stderr);
        AssertTimingOutcome(stderr, timing, warning);

        (exit, stderr) = CliRunner.Run(
            [$"{{\"phoneme_ids\": {IdsJson()}}}"],
            [.. dir.BaseArgs, "--json-input", "--output-dir", dir.OutDir, "--output-timing", timing]);
        Assert.True(exit == 0, $"JSONL exited {exit}: {stderr}");
        AssertWav(Path.Join(dir.OutDir, "0.wav"), stderr);
        AssertTimingOutcome(stderr, Path.Join(dir.OutDir, "timing_001.json"), warning);

        static void AssertTimingOutcome(string stderr, string timingPath, string? warning)
        {
            string[] lines = Lines(stderr);
            Assert.DoesNotContain(lines, l => l.StartsWith("[ERR]", StringComparison.Ordinal));
            if (warning is null)
            {
                Assert.True(File.Exists(timingPath), $"no {Path.GetFileName(timingPath)}: {stderr}");
                Assert.DoesNotContain(lines, l => l.StartsWith("piper-plus: ", StringComparison.Ordinal));
                return;
            }

            Assert.False(File.Exists(timingPath), $"{Path.GetFileName(timingPath)} was written");
            Assert.Single(lines, l => l.StartsWith("piper-plus: ", StringComparison.Ordinal));
            Assert.Single(lines, l => l.StartsWith(warning, StringComparison.Ordinal));
        }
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
            "piper-plus: speaker_embedding: wrong-dim (got 193 values, the model takes 192) on line 3",
            Program.SynthesisErrorLine(wrongDim, "Synthesis failed on line 3", 3));

        var wrapped = new InvalidOperationException("outer", new InvalidOperationException("piper-plus: output: missing (x)\nsecond line"));
        Assert.Equal("piper-plus: output: missing (x)", Program.SynthesisErrorLine(wrapped, "Synthesis failed", null));

        Assert.Equal(
            "[ERR] Synthesis failed: boom",
            Program.SynthesisErrorLine(new InvalidOperationException("boom"), "Synthesis failed", null));

        // As OnnxFeed.Build throws it: .NET appends " (Parameter 'speakerEmbedding')".
        static ArgumentException WrongDim(float[] speakerEmbedding) => new(
            $"piper-plus: speaker_embedding: wrong-dim (got {speakerEmbedding.Length} values, the model takes 192)",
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
