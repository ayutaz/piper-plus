using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using Xunit;
using static PiperPlus.Cli.Tests.OnnxIoKindsCliTests;

namespace PiperPlus.Cli.Tests;

/// <summary>
/// The language id of a JSONL line through the built CLI, on the two
/// fixture models that declare <c>lid</c>
/// (<c>docs/spec/cli-flag-contract.toml</c> <c>[language_resolution]</c>,
/// <c>docs/spec/inference-input-contract.toml</c> <c>[language_id]</c>):
/// <list type="bullet">
///   <item><c>lid-without-language-map</c> (no <c>language_id_map</c>, no
///         <c>num_languages</c>): a <c>language_id</c> warns once (not with
///         <c>--quiet</c>), the run goes on, and lid 0 is fed.</item>
///   <item><c>multilingual-prosody</c> (map <c>{ja: 0, en: 1}</c>,
///         <c>num_languages</c> 2): an id the map has is fed as it is; an
///         id it does not have is one error line, exit 1, no file and no
///         run.</item>
///   <item>On both, an id that is not a JSON integer is
///         <c>piper-plus: language_id: wrong-dtype</c> and a negative one
///         <c>piper-plus: language_id: out-of-range</c>, before the map.</item>
/// </list>
/// The values fed are read from the <c>[DBG] ONNX feed: ...</c> lines.
/// The helpers are <see cref="OnnxIoKindsCliTests"/>'s; this class is its own
/// xUnit collection so it runs beside that one. The shared cases that expect
/// a synthesis are run in groups (<see cref="SynthesisGroup"/>); the rows
/// that expect an error start their own runs.
/// </summary>
public sealed class OnnxIoKindsLanguageIdCliTests
{
    private const string NoMapCase = "lid-without-language-map";
    private const string MapCase = "multilingual-prosody";
    private const string JsonlLanguageIdFixture = "tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json";

    private static readonly Lazy<JsonDocument> S_jsonlLanguageIdCases = new(
        () => JsonDocument.Parse(File.ReadAllText(CliRunner.RepoPath(JsonlLanguageIdFixture))));

    private static readonly ConcurrentDictionary<string, Lazy<SynthesisGroup>> S_groups = new(StringComparer.Ordinal);

    /// <summary>
    /// A model without a <c>language_id_map</c> (and no
    /// <c>num_languages</c>): JSONL <c>"language_id": 1</c> warns once per
    /// run, exit 0, and every line feeds lid 0 (the warmup too).
    /// <c>--quiet</c> keeps the warning quiet. The runs are the
    /// <c>no-map-no-num-languages</c> group's (<see cref="SynthesisGroup"/>):
    /// its config is the case's, and its lines (ids 0, 1 and 5) include
    /// <c>"language_id": 1</c>.
    /// </summary>
    [Fact]
    public void JsonlLanguageId_ModelWithoutMap_WarnsOnceAndFeedsZero()
    {
        JsonElement c = Case(NoMapCase);
        SynthesisGroup g = NoMapGroup(c);
        string label = g.Label(NoMapLanguageId1, "--json-input");

        Assert.True(g.Json.Exit == 0, $"{label}: CLI exited {g.Json.Exit}: {g.Json.Stderr}");
        for (int i = 0; i < g.LineCount; i++)
        {
            AssertWav(Path.Join(g.OutDir, $"{i}.wav"), $"{label}: {g.Json.Stderr}");
        }

        Assert.Single(Lines(g.Json.Stderr), l => l.StartsWith("[WRN]", StringComparison.Ordinal) && l.Contains("language_id_map", StringComparison.Ordinal));
        List<Dictionary<string, Fed>> runs = FeedLines(g.Json.Stderr, warmup: false);
        Assert.Equal(g.LineCount, runs.Count);
        Assert.All(runs, feed => AssertFeed(c.GetProperty("expected_feed").GetProperty("default"), feed, label));
        AssertFeed(WarmupExpectation(c), Assert.Single(FeedLines(g.Json.Stderr, warmup: true)), "warmup");

        Assert.True(g.JsonQuiet.Exit == 0, $"{label} --quiet: CLI exited {g.JsonQuiet.Exit}: {g.JsonQuiet.Stderr}");
        Assert.DoesNotContain("[WRN]", g.JsonQuiet.Stderr, StringComparison.Ordinal);
        Assert.DoesNotContain("language_id_map", g.JsonQuiet.Stderr, StringComparison.Ordinal);
    }

    /// <summary>
    /// The same in <c>--test-mode</c>: one warning per run (none with
    /// <c>--quiet</c>), exit 0. The runs are the <c>no-map-no-num-languages</c>
    /// group's, as above.
    /// </summary>
    [Fact]
    public void JsonlLanguageId_ModelWithoutMap_TestMode_WarnsOnce()
    {
        SynthesisGroup g = NoMapGroup(Case(NoMapCase));
        string label = g.Label(NoMapLanguageId1, "--test-mode");

        Assert.True(g.Test.Exit == 0, $"{label}: CLI exited {g.Test.Exit}: {g.Test.Stderr}");
        Assert.Single(Lines(g.Test.Stderr), l => l.StartsWith("[WRN]", StringComparison.Ordinal) && l.Contains("language_id_map", StringComparison.Ordinal));

        Assert.True(g.TestQuiet.Exit == 0, $"{label} --quiet: CLI exited {g.TestQuiet.Exit}: {g.TestQuiet.Stderr}");
        Assert.DoesNotContain("[WRN]", g.TestQuiet.Stderr, StringComparison.Ordinal);
    }

    /// <summary>
    /// <c>num_languages</c> 2 and map <c>{ja: 0, en: 1}</c>: JSONL
    /// <c>"language_id": 4</c> is one error line, exit 1, no file (an
    /// existing one is kept as it is), and no synthesis run. The same in
    /// <c>--test-mode</c>.
    /// </summary>
    [Fact]
    public void JsonlLanguageId_NotInTheMap_IsOneErrorLineAndNoRun()
    {
        JsonElement c = Case(MapCase);
        using var dir = new CaseDir(c);
        string line = $"{{\"phoneme_ids\": {IdsJson()}, \"language_id\": 4}}";

        (int exit, string stderr) = CliRunner.Run([line], [.. WithoutLanguage(dir.BaseArgs), "--json-input", "--output-dir", dir.OutDir]);
        AssertLanguageIdError(exit, stderr);
        Assert.Empty(Directory.GetFiles(dir.OutDir, "*", SearchOption.AllDirectories));
        Assert.Empty(FeedLines(stderr, warmup: false));

        // An existing output file is left as it is.
        string existing = Path.Join(dir.Root, "keep.wav");
        File.WriteAllBytes(existing, [1, 2, 3]);
        (exit, stderr) = CliRunner.Run([line], [.. WithoutLanguage(dir.BaseArgs), "--json-input", "--output-file", existing]);
        AssertLanguageIdError(exit, stderr);
        Assert.Equal([1, 2, 3], File.ReadAllBytes(existing));
        Assert.Empty(FeedLines(stderr, warmup: false));

        (exit, stderr) = CliRunner.Run([line], [.. WithoutLanguage(dir.BaseArgs), "--json-input", "--test-mode"]);
        AssertLanguageIdError(exit, stderr);
    }

    /// <summary>
    /// An id the map has is fed as it is, and over <c>--language</c>:
    /// <c>"language_id": 1</c> with no <c>--language</c> feeds lid 1 (a line
    /// of the <c>map-two-languages</c> group's run, whose config is the
    /// case's), <c>"language_id": 0</c> with <c>--language en</c> (id 1)
    /// feeds lid 0.
    /// </summary>
    [Theory]
    [InlineData(1, false)]
    [InlineData(0, true)]
    public void JsonlLanguageId_InTheMap_IsFed(int id, bool withLanguageEn)
    {
        JsonElement c = Case(MapCase);
        if (!withLanguageEn)
        {
            SynthesisGroup g = GroupOf(MapLanguageId1);
            Assert.True(JsonNode.DeepEquals(g.Config, OriginalConfig(MapCase)), $"{MapLanguageId1}: the group's config is not the case's");
            Assert.Equal((long?)id, g.LanguageId(MapLanguageId1));
            int n = g.LineOf(MapLanguageId1);
            string label = g.Label(MapLanguageId1, "--json-input");
            Assert.True(g.Json.Exit == 0, $"{label}: CLI exited {g.Json.Exit}: {g.Json.Stderr}");
            AssertWav(Path.Join(g.OutDir, $"{n}.wav"), $"{label}: {g.Json.Stderr}");
            Assert.DoesNotContain("[WRN]", g.Json.Stderr, StringComparison.Ordinal);
            List<Dictionary<string, Fed>> runs = FeedLines(g.Json.Stderr, warmup: false);
            Assert.True(runs.Count == g.LineCount, $"{label}: {runs.Count} feed lines for {g.LineCount} JSONL lines");
            Assert.Equal("int64", runs[n]["lid"].Dtype);
            Assert.Equal([1L], runs[n]["lid"].Shape);
            Assert.Equal([(double)id], runs[n]["lid"].Values);
            return;
        }

        // withLanguageEn: the case's own args, which give --language en.
        using var dir = new CaseDir(c);
        string[] baseArgs = dir.BaseArgs;
        Assert.Contains("en", baseArgs);

        (int exit, string stderr) = CliRunner.Run(
            [$"{{\"phoneme_ids\": {IdsJson()}, \"language_id\": {id}}}"],
            [.. baseArgs, "--json-input", "--output-dir", dir.OutDir]);
        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        AssertWav(Path.Join(dir.OutDir, "0.wav"), stderr);
        Assert.DoesNotContain("[WRN]", stderr, StringComparison.Ordinal);
        Dictionary<string, Fed> feed = Assert.Single(FeedLines(stderr, warmup: false));
        Assert.Equal("int64", feed["lid"].Dtype);
        Assert.Equal([1L], feed["lid"].Shape);
        Assert.Equal([(double)id], feed["lid"].Values);
    }

    /// <summary>
    /// The type and the sign are checked first, on both models: a value
    /// that is not a JSON integer is <c>wrong-dtype</c>, a negative one
    /// <c>out-of-range</c>; one line, exit 1, no file, no run.
    /// </summary>
    [Theory]
    [InlineData(MapCase, "\"1\"", "wrong-dtype")]
    [InlineData(MapCase, "1.0", "wrong-dtype")]
    [InlineData(MapCase, "true", "wrong-dtype")]
    [InlineData(MapCase, "-1", "out-of-range")]
    [InlineData(NoMapCase, "\"1\"", "wrong-dtype")]
    [InlineData(NoMapCase, "1.0", "wrong-dtype")]
    [InlineData(NoMapCase, "true", "wrong-dtype")]
    [InlineData(NoMapCase, "-1", "out-of-range")]
    public void JsonlLanguageId_WrongTypeOrNegative_IsTheContractLine(string name, string value, string code)
    {
        JsonElement c = Case(name);
        using var dir = new CaseDir(c);
        string line = $"{{\"phoneme_ids\": {IdsJson()}, \"language_id\": {value}}}";
        string prefix = $"piper-plus: language_id: {code}";

        (int exit, string stderr) = CliRunner.Run([line], [.. dir.BaseArgs, "--json-input", "--output-dir", dir.OutDir]);
        AssertContractFailure(exit, stderr, prefix, dir);
        Assert.Empty(FeedLines(stderr, warmup: false));
        Assert.DoesNotContain("[WRN]", stderr, StringComparison.Ordinal);

        (exit, stderr) = CliRunner.Run([line], [.. dir.BaseArgs, "--json-input", "--test-mode"]);
        AssertContractFailure(exit, stderr, prefix, dir);
    }

    /// <summary>
    /// The shared cases of <c>tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json</c>
    /// (<c>docs/spec/cli-flag-contract.toml</c>
    /// <c>[language_resolution.jsonl_language_id]</c>), one row per case id.
    /// </summary>
    public static TheoryData<string> JsonlLanguageIdCases()
    {
        var data = new TheoryData<string>();
        foreach (JsonElement c in S_jsonlLanguageIdCases.Value.RootElement.GetProperty("cases").EnumerateArray())
        {
            data.Add(c.GetProperty("id").GetString()!);
        }

        return data;
    }

    /// <summary>
    /// Each case of <c>jsonl_language_id_cases.json</c> through the JSONL
    /// entry points of the CLI: <c>--json-input</c> to a file, with
    /// <c>--streaming</c> to stdout, and <c>--test-mode</c>. The model is the
    /// case's <c>&lt;model&gt;.onnx</c> with its config after
    /// <c>config_patch</c> (a <c>null</c> value removes the key).
    /// <list type="bullet">
    ///   <item><c>warn</c>: one <c>[WRN]</c> line per run (none with
    ///         <c>--quiet</c>), exit 0, audio, and lid <c>expect.lid</c> fed
    ///         (read from the <c>--debug</c> feed lines, which <c>--quiet</c>
    ///         also hides).</item>
    ///   <item><c>pass</c>: no warning, exit 0, audio, lid <c>expect.lid</c> fed.</item>
    ///   <item><c>error</c>: one error line that starts with
    ///         <c>expect.line_prefix</c> and names the id (and, without a
    ///         map, the range <c>[0, num_languages)</c>) or the line's
    ///         <c>"language"</c> code, exit 1, no audio (an existing file is
    ///         left as it was), no synthesis run.</item>
    /// </list>
    /// The <c>warn</c> and <c>pass</c> cases are lines of their group's runs
    /// (<see cref="SynthesisGroup"/>): the warning is once per run, so a run
    /// of several lines also checks that it is not once per line. An
    /// <c>error</c> case starts its own runs: the error ends a run, and the
    /// exit code and the one error line are the run's.
    /// </summary>
    [Theory]
    [MemberData(nameof(JsonlLanguageIdCases))]
    public void JsonlLanguageId_SharedCases(string id)
    {
        JsonElement c = SharedCase(id);
        JsonElement expect = c.GetProperty("expect");
        string result = expect.GetProperty("result").GetString()!;

        if (result == "error")
        {
            AssertSharedErrorCase(id, c);
            return;
        }

        Assert.True(result is "warn" or "pass", $"{id}: unknown expect.result {result}");
        double lid = expect.GetProperty("lid").GetDouble();
        int warnings = result == "warn" ? 1 : 0;
        SynthesisGroup g = GroupOf(id);
        int n = g.LineOf(id);

        string label = g.Label(id, "--json-input");
        Assert.True(g.Json.Exit == 0, $"{label}: CLI exited {g.Json.Exit}: {g.Json.Stderr}");
        AssertWav(Path.Join(g.OutDir, $"{n}.wav"), $"{label}: {g.Json.Stderr}");
        AssertLanguageIdWarnings(g.Json.Stderr, warnings, label);
        AssertFedLid(g.Json.Stderr, lid, label, n, g.LineCount);

        label = g.Label(id, "--streaming");
        Assert.True(g.Stream.Exit == 0, $"{label}: CLI exited {g.Stream.Exit}: {g.Stream.Stderr}");
        Assert.NotEmpty(g.Stream.Stdout);
        AssertLanguageIdWarnings(g.Stream.Stderr, warnings, label);
        AssertFedLid(g.Stream.Stderr, lid, label, n, g.LineCount);

        label = g.Label(id, "--test-mode");
        Assert.True(g.Test.Exit == 0, $"{label}: CLI exited {g.Test.Exit}: {g.Test.Stderr}");
        AssertLanguageIdWarnings(g.Test.Stderr, warnings, label);

        if (result == "warn")
        {
            label = g.Label(id, "--json-input --quiet");
            Assert.True(g.JsonQuiet.Exit == 0, $"{label}: CLI exited {g.JsonQuiet.Exit}: {g.JsonQuiet.Stderr}");
            AssertWav(Path.Join(g.QuietOutDir, $"{n}.wav"), $"{label}: {g.JsonQuiet.Stderr}");
            AssertLanguageIdWarnings(g.JsonQuiet.Stderr, 0, label);

            label = g.Label(id, "--streaming --quiet");
            Assert.True(g.StreamQuiet.Exit == 0, $"{label}: CLI exited {g.StreamQuiet.Exit}: {g.StreamQuiet.Stderr}");
            Assert.NotEmpty(g.StreamQuiet.Stdout);
            AssertLanguageIdWarnings(g.StreamQuiet.Stderr, 0, label);

            label = g.Label(id, "--test-mode --quiet");
            Assert.True(g.TestQuiet.Exit == 0, $"{label}: CLI exited {g.TestQuiet.Exit}: {g.TestQuiet.Stderr}");
            AssertLanguageIdWarnings(g.TestQuiet.Stderr, 0, label);
        }
    }

    /// <summary>An <c>error</c> case of the shared fixture, each entry point in its own run.</summary>
    private static void AssertSharedErrorCase(string id, JsonElement c)
    {
        string modelName = c.GetProperty("model").GetString()!;
        JsonObject config = PatchedConfig(modelName, c.GetProperty("config_patch"));
        using var dir = new CaseDir(Case(modelName), config.ToJsonString());
        string[] baseArgs = WithoutLanguage(dir.BaseArgs);
        JsonElement jsonl = c.GetProperty("jsonl");
        string line = JsonNode.Parse(jsonl.GetRawText())!.ToJsonString();
        string prefix = c.GetProperty("expect").GetProperty("line_prefix").GetString()!;

        // The line names what it gave: "language_id <id>" (and, without a
        // map, the range [0, num_languages)) for an id, "'<code>'" for a
        // "language" code alone (language_id wins when a line has both).
        string named;
        string? range = null;
        if (jsonl.TryGetProperty("language_id", out JsonElement languageId) && languageId.ValueKind != JsonValueKind.Null)
        {
            named = $"language_id {languageId.GetInt64().ToString(CultureInfo.InvariantCulture)}";
            range = config["language_id_map"] is JsonObject { Count: > 0 }
                ? null
                : $"[0, {config["num_languages"]!.GetValue<long>().ToString(CultureInfo.InvariantCulture)})";
        }
        else
        {
            named = $"'{jsonl.GetProperty("language").GetString()}'";
        }

        (int exit, string stderr) = CliRunner.Run([line], [.. baseArgs, "--json-input", "--output-dir", dir.OutDir]);
        AssertSharedLanguageIdError(exit, stderr, prefix, named, range, $"{id} --json-input");
        Assert.Empty(Directory.GetFiles(dir.OutDir, "*", SearchOption.AllDirectories));
        Assert.Empty(FeedLines(stderr, warmup: false));

        (int streamExit, byte[] stdout, string streamStderr) =
            CliRunner.RunCapturingStdout([line], [.. baseArgs, "--json-input", "--streaming"]);
        AssertSharedLanguageIdError(streamExit, streamStderr, prefix, named, range, $"{id} --streaming");
        Assert.Empty(stdout);
        Assert.Empty(FeedLines(streamStderr, warmup: false));

        (exit, stderr) = CliRunner.Run([line], [.. baseArgs, "--json-input", "--test-mode"]);
        AssertSharedLanguageIdError(exit, stderr, prefix, named, range, $"{id} --test-mode");

        string existing = Path.Join(dir.Root, "keep.wav");
        File.WriteAllBytes(existing, [1, 2, 3]);
        (exit, stderr) = CliRunner.Run([line], [.. baseArgs, "--json-input", "--output-file", existing]);
        AssertSharedLanguageIdError(exit, stderr, prefix, named, range, $"{id} --output-file");
        Assert.Equal([1, 2, 3], File.ReadAllBytes(existing));
        Assert.Empty(FeedLines(stderr, warmup: false));
    }

    private const string NoMapLanguageId1 = "no-map-no-num-languages-id-1";
    private const string MapLanguageId1 = "map-two-languages-id-1";

    private static JsonElement SharedCase(string id) =>
        S_jsonlLanguageIdCases.Value.RootElement.GetProperty("cases").EnumerateArray()
            .Single(e => e.GetProperty("id").GetString() == id);

    /// <summary>The config file of the case named <paramref name="modelName"/>, unpatched.</summary>
    private static JsonNode OriginalConfig(string modelName) =>
        JsonNode.Parse(File.ReadAllText(CliRunner.RepoPath($"tests/fixtures/onnx_io_kinds/{modelName}.onnx.json")))!;

    /// <summary>The <c>no-map-no-num-languages</c> group, after checking its config is the <see cref="NoMapCase"/> case's.</summary>
    private static SynthesisGroup NoMapGroup(JsonElement c)
    {
        SynthesisGroup g = GroupOf(NoMapLanguageId1);
        Assert.Equal(NoMapCase, c.GetProperty("name").GetString());
        Assert.True(JsonNode.DeepEquals(g.Config, OriginalConfig(NoMapCase)), $"{NoMapLanguageId1}: the group's config is not the case's");
        Assert.Equal((long?)1, g.LanguageId(NoMapLanguageId1));
        return g;
    }

    /// <summary>The group of the shared case <paramref name="id"/> (a warn or pass case), run once.</summary>
    private static SynthesisGroup GroupOf(string id)
    {
        JsonElement c = SharedCase(id);
        string key = SynthesisGroup.Key(c);
        return S_groups.GetOrAdd(key, k => new Lazy<SynthesisGroup>(() => SynthesisGroup.Start(k))).Value;
    }

    /// <summary>
    /// The <c>warn</c> or <c>pass</c> cases of the shared fixture that have
    /// one model, one <c>config_patch</c> and one result, as the JSONL lines
    /// (in fixture order) of one run per entry point: <c>--json-input</c> to
    /// a directory, <c>--streaming</c>, <c>--test-mode</c>, and for
    /// <c>warn</c> the three with <c>--quiet</c>. Started once, read by each
    /// case's row (and by the tests above that check the same config). The
    /// CLI synthesizes the lines in order and prints one feed line per line,
    /// so a row reads its own line's feed and WAV; its failure names the
    /// case, the entry point and the run's lines.
    /// </summary>
    private sealed class SynthesisGroup
    {
        private readonly string[] _ids;
        private readonly long?[] _languageIds;

        private SynthesisGroup(string[] ids, long?[] languageIds, JsonObject config, string outDir, string quietOutDir)
        {
            _ids = ids;
            _languageIds = languageIds;
            Config = config;
            OutDir = outDir;
            QuietOutDir = quietOutDir;
        }

        internal JsonObject Config { get; }

        internal string OutDir { get; }

        internal string QuietOutDir { get; }

        internal int LineCount => _ids.Length;

        internal (int Exit, string Stderr) Json { get; private set; }

        internal (int Exit, byte[] Stdout, string Stderr) Stream { get; private set; }

        internal (int Exit, string Stderr) Test { get; private set; }

        internal (int Exit, string Stderr) JsonQuiet { get; private set; }

        internal (int Exit, byte[] Stdout, string Stderr) StreamQuiet { get; private set; }

        internal (int Exit, string Stderr) TestQuiet { get; private set; }

        /// <summary>
        /// The group of a case: its model, <c>config_patch</c> and result, and
        /// whether its line gives a <c>language_id</c> or a <c>"language"</c>
        /// code only, so that the once-per-run warning of an id line cannot
        /// stand in for a code line that warns nothing.
        /// </summary>
        internal static string Key(JsonElement c)
        {
            string given = c.GetProperty("jsonl").TryGetProperty("language_id", out JsonElement v) && v.ValueKind != JsonValueKind.Null
                ? "language_id"
                : "language";
            return $"{c.GetProperty("model").GetString()} {c.GetProperty("config_patch").GetRawText()} {c.GetProperty("expect").GetProperty("result").GetString()} {given}";
        }

        internal static SynthesisGroup Start(string key)
        {
            JsonElement[] members = S_jsonlLanguageIdCases.Value.RootElement.GetProperty("cases").EnumerateArray()
                .Where(e => Key(e) == key).ToArray();
            JsonElement first = members[0];
            string result = first.GetProperty("expect").GetProperty("result").GetString()!;
            Assert.True(result is "warn" or "pass", $"{key}: only warn and pass cases run in a group");
            string modelName = first.GetProperty("model").GetString()!;
            JsonObject config = PatchedConfig(modelName, first.GetProperty("config_patch"));

            string dir = SharedModels.NewDir("language-id-" + modelName);
            string configPath = Path.Join(dir, "config.json");
            File.WriteAllText(configPath, config.ToJsonString());
            string[] baseArgs = WithoutLanguage(CaseArgs(Case(modelName), configPath));
            string[] lines = members.Select(m => JsonNode.Parse(m.GetProperty("jsonl").GetRawText())!.ToJsonString()).ToArray();
            string outDir = Path.Join(dir, "out");
            string quietOutDir = Path.Join(dir, "out-quiet");
            Directory.CreateDirectory(outDir);
            Directory.CreateDirectory(quietOutDir);

            var g = new SynthesisGroup(
                members.Select(m => m.GetProperty("id").GetString()!).ToArray(),
                members.Select(m => m.GetProperty("jsonl").TryGetProperty("language_id", out JsonElement v) && v.ValueKind != JsonValueKind.Null
                    ? v.GetInt64()
                    : (long?)null).ToArray(),
                config,
                outDir,
                quietOutDir)
            {
                Json = CliRunner.Run(lines, [.. baseArgs, "--json-input", "--output-dir", outDir]),
                Test = CliRunner.Run(lines, [.. baseArgs, "--json-input", "--test-mode"]),
                Stream = CliRunner.RunCapturingStdout(lines, [.. baseArgs, "--json-input", "--streaming"]),
            };
            if (result == "warn")
            {
                g.JsonQuiet = CliRunner.Run(lines, [.. baseArgs, "--json-input", "--output-dir", quietOutDir, "--quiet"]);
                g.StreamQuiet = CliRunner.RunCapturingStdout(lines, [.. baseArgs, "--json-input", "--streaming", "--quiet"]);
                g.TestQuiet = CliRunner.Run(lines, [.. baseArgs, "--json-input", "--test-mode", "--quiet"]);
            }

            return g;
        }

        internal int LineOf(string id)
        {
            int line = Array.IndexOf(_ids, id);
            Assert.True(line >= 0, $"{id} is not a line of the group of {string.Join(", ", _ids)}");
            return line;
        }

        /// <summary>The line's <c>language_id</c>, or <c>null</c> for a line with a <c>"language"</c> code only.</summary>
        internal long? LanguageId(string id) => _languageIds[LineOf(id)];

        /// <summary>"&lt;id&gt; &lt;entry point&gt; (JSONL line n of one run of k: ...)", for the failure messages.</summary>
        internal string Label(string id, string entryPoint) =>
            $"{id} {entryPoint} (JSONL line {LineOf(id) + 1} of one run of {_ids.Length}: {string.Join(", ", _ids)})";
    }

    /// <summary>The model's <c>&lt;model&gt;.onnx.json</c> with <paramref name="patch"/> applied (a null value removes the key).</summary>
    private static JsonObject PatchedConfig(string modelName, JsonElement patch)
    {
        var config = (JsonObject)JsonNode.Parse(File.ReadAllText(
            CliRunner.RepoPath($"tests/fixtures/onnx_io_kinds/{modelName}.onnx.json")))!;
        foreach (JsonProperty p in patch.EnumerateObject())
        {
            if (p.Value.ValueKind == JsonValueKind.Null)
            {
                config.Remove(p.Name);
            }
            else
            {
                config[p.Name] = JsonNode.Parse(p.Value.GetRawText());
            }
        }

        return config;
    }

    /// <summary><paramref name="count"/> <c>[WRN]</c> lines about the language id, and no error.</summary>
    private static void AssertLanguageIdWarnings(string stderr, int count, string label)
    {
        string[] warnings = Lines(stderr).Where(l => l.StartsWith("[WRN]", StringComparison.Ordinal)).ToArray();
        Assert.True(warnings.Length == count, $"{label}: {warnings.Length} warning lines, expected {count}: {stderr}");
        Assert.All(warnings, w => Assert.Contains("language_id", w, StringComparison.Ordinal));
        Assert.DoesNotContain(Lines(stderr), l => l.StartsWith("[ERR]", StringComparison.Ordinal));
    }

    /// <summary>
    /// The run synthesized each of its <paramref name="lineCount"/> JSONL
    /// lines, and line <paramref name="line"/> (from 0) fed the int64
    /// <c>lid</c> <paramref name="lid"/>.
    /// </summary>
    private static void AssertFedLid(string stderr, double lid, string label, int line, int lineCount)
    {
        List<Dictionary<string, Fed>> runs = FeedLines(stderr, warmup: false);
        Assert.True(runs.Count == lineCount, $"{label}: {runs.Count} synthesis runs for {lineCount} JSONL lines: {stderr}");
        Assert.True(runs[line].TryGetValue("lid", out Fed? fed), $"{label}: no lid fed");
        Assert.Equal("int64", fed.Dtype);
        Assert.Equal([1L], fed.Shape);
        Assert.True(fed.Values.SequenceEqual([lid]), $"{label}: lid {string.Join(",", fed.Values)}, expected {lid}");
    }

    /// <summary>
    /// Exit 1 and one error line that starts with <paramref name="prefix"/>
    /// (the case's <c>expect.line_prefix</c>), names what the line gave
    /// (<paramref name="named"/>) and <paramref name="range"/> when given,
    /// and ends with <c>[JSONL line 1]</c>; no warning before it, no stack trace.
    /// </summary>
    private static void AssertSharedLanguageIdError(int exit, string stderr, string prefix, string named, string? range, string label)
    {
        Assert.True(exit == 1, $"{label}: CLI exited {exit}: {stderr}");
        string[] errors = Lines(stderr).Where(l => !l.StartsWith("[DBG]", StringComparison.Ordinal)
            && !l.StartsWith("[INF]", StringComparison.Ordinal)
            && !l.Contains("[W:onnxruntime", StringComparison.Ordinal)).ToArray();
        Assert.True(errors.Length == 1, $"{label}: expected one error line: {stderr}");
        Assert.StartsWith(prefix + " (", errors[0], StringComparison.Ordinal);
        Assert.EndsWith("[JSONL line 1]", errors[0], StringComparison.Ordinal);
        Assert.Contains(named, errors[0], StringComparison.Ordinal);
        if (range is not null)
        {
            Assert.Contains(range, errors[0], StringComparison.Ordinal);
        }

        Assert.DoesNotContain("Stack trace", stderr, StringComparison.Ordinal);
    }

    /// <summary>The CLI arguments without <c>--language &lt;code&gt;</c>.</summary>
    private static string[] WithoutLanguage(string[] args)
    {
        int at = Array.IndexOf(args, "--language");
        return at < 0 ? args : [.. args.Take(at), .. args.Skip(at + 2)];
    }

    /// <summary>Exit 1 and the unknown-id error as the one error line, no stack trace.</summary>
    private static void AssertLanguageIdError(int exit, string stderr)
    {
        Assert.True(exit == 1, $"CLI exited {exit}: {stderr}");
        string[] errors = Lines(stderr).Where(l => !l.StartsWith("[DBG]", StringComparison.Ordinal)
            && !l.StartsWith("[INF]", StringComparison.Ordinal)
            && !l.Contains("[W:onnxruntime", StringComparison.Ordinal)).ToArray();
        string error = Assert.Single(errors);

        // One contract line, no "[ERR] " (B-2 D9, invalid_input_cases.json lid-line-out-of-map).
        Assert.StartsWith("piper-plus: language_id: out-of-range (", error, StringComparison.Ordinal);
        Assert.EndsWith("[JSONL line 1]", error, StringComparison.Ordinal);
        Assert.Contains("language_id 4", error, StringComparison.Ordinal);
        Assert.Contains("ja=0, en=1", error, StringComparison.Ordinal);
        Assert.DoesNotContain("Stack trace", stderr, StringComparison.Ordinal);
    }
}
