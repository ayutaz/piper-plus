using System;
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
/// xUnit collection so it runs beside that one.
/// </summary>
public sealed class OnnxIoKindsLanguageIdCliTests
{
    private const string NoMapCase = "lid-without-language-map";
    private const string MapCase = "multilingual-prosody";
    private const string JsonlLanguageIdFixture = "tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json";

    private static readonly Lazy<JsonDocument> S_jsonlLanguageIdCases = new(
        () => JsonDocument.Parse(File.ReadAllText(CliRunner.RepoPath(JsonlLanguageIdFixture))));

    /// <summary>
    /// A model without a <c>language_id_map</c> (and no
    /// <c>num_languages</c>): JSONL <c>"language_id": 1</c> warns once, exit
    /// 0, and the run feeds lid 0 (the warmup too). <c>--quiet</c> keeps the
    /// warning quiet.
    /// </summary>
    [Fact]
    public void JsonlLanguageId_ModelWithoutMap_WarnsOnceAndFeedsZero()
    {
        JsonElement c = Case(NoMapCase);
        using var dir = new CaseDir(c);
        string line = $"{{\"phoneme_ids\": {IdsJson()}, \"language_id\": 1}}";

        (int exit, string stderr) = CliRunner.Run([line, line], [.. dir.BaseArgs, "--json-input", "--output-dir", dir.OutDir]);
        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        AssertWav(Path.Join(dir.OutDir, "0.wav"), stderr);
        AssertWav(Path.Join(dir.OutDir, "1.wav"), stderr);
        Assert.Single(Lines(stderr), l => l.StartsWith("[WRN]", StringComparison.Ordinal) && l.Contains("language_id_map", StringComparison.Ordinal));
        List<Dictionary<string, Fed>> runs = FeedLines(stderr, warmup: false);
        Assert.Equal(2, runs.Count);
        Assert.All(runs, feed => AssertFeed(c.GetProperty("expected_feed").GetProperty("default"), feed, "jsonl language_id 1"));
        AssertFeed(WarmupExpectation(c), Assert.Single(FeedLines(stderr, warmup: true)), "warmup");

        (exit, stderr) = CliRunner.Run([line], [.. dir.BaseArgs, "--json-input", "--output-dir", dir.OutDir, "--quiet"]);
        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        Assert.DoesNotContain("[WRN]", stderr, StringComparison.Ordinal);
        Assert.DoesNotContain("language_id_map", stderr, StringComparison.Ordinal);
    }

    /// <summary>The same in <c>--test-mode</c>: one warning (none with <c>--quiet</c>), exit 0.</summary>
    [Fact]
    public void JsonlLanguageId_ModelWithoutMap_TestMode_WarnsOnce()
    {
        JsonElement c = Case(NoMapCase);
        using var dir = new CaseDir(c);
        string line = $"{{\"phoneme_ids\": {IdsJson()}, \"language_id\": 1}}";

        (int exit, string stderr) = CliRunner.Run([line, line], [.. dir.BaseArgs, "--json-input", "--test-mode"]);
        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        Assert.Single(Lines(stderr), l => l.StartsWith("[WRN]", StringComparison.Ordinal) && l.Contains("language_id_map", StringComparison.Ordinal));

        (exit, stderr) = CliRunner.Run([line], [.. dir.BaseArgs, "--json-input", "--test-mode", "--quiet"]);
        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        Assert.DoesNotContain("[WRN]", stderr, StringComparison.Ordinal);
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
    /// <c>"language_id": 1</c> with no <c>--language</c> feeds lid 1,
    /// <c>"language_id": 0</c> with <c>--language en</c> (id 1) feeds lid 0.
    /// </summary>
    [Theory]
    [InlineData(1, false)]
    [InlineData(0, true)]
    public void JsonlLanguageId_InTheMap_IsFed(int id, bool withLanguageEn)
    {
        JsonElement c = Case(MapCase);
        using var dir = new CaseDir(c);
        string[] baseArgs = withLanguageEn ? dir.BaseArgs : WithoutLanguage(dir.BaseArgs);
        Assert.Equal(withLanguageEn, baseArgs.Contains("en"));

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
    /// <c>config_patch</c> (a <c>null</c> value removes the key), copied to a
    /// temporary directory.
    /// <list type="bullet">
    ///   <item><c>warn</c>: one <c>[WRN]</c> line (none with <c>--quiet</c>),
    ///         exit 0, audio, and lid <c>expect.lid</c> fed (read from the
    ///         <c>--debug</c> feed lines, which <c>--quiet</c> also hides).</item>
    ///   <item><c>pass</c>: no warning, exit 0, audio, lid <c>expect.lid</c> fed.</item>
    ///   <item><c>error</c>: one error line that names the id (and, without a
    ///         map, the range <c>[0, num_languages)</c>), exit 1, no audio (an
    ///         existing file is left as it was), no synthesis run.</item>
    /// </list>
    /// </summary>
    [Theory]
    [MemberData(nameof(JsonlLanguageIdCases))]
    public void JsonlLanguageId_SharedCases(string id)
    {
        JsonElement c = S_jsonlLanguageIdCases.Value.RootElement.GetProperty("cases").EnumerateArray()
            .Single(e => e.GetProperty("id").GetString() == id);
        string modelName = c.GetProperty("model").GetString()!;
        using var dir = new CaseDir(Case(modelName));
        JsonObject config = PatchedConfig(modelName, c.GetProperty("config_patch"));
        File.WriteAllText(Path.Join(dir.Root, "model.onnx.json"), config.ToJsonString());
        string[] baseArgs = WithoutLanguage(dir.BaseArgs);
        string line = JsonNode.Parse(c.GetProperty("jsonl").GetRawText())!.ToJsonString();
        long languageId = c.GetProperty("jsonl").GetProperty("language_id").GetInt64();
        JsonElement expect = c.GetProperty("expect");
        string result = expect.GetProperty("result").GetString()!;

        (int exit, string stderr) = CliRunner.Run([line], [.. baseArgs, "--json-input", "--output-dir", dir.OutDir]);
        (int testExit, string testStderr) = CliRunner.Run([line], [.. baseArgs, "--json-input", "--test-mode"]);
        (int streamExit, byte[] stdout, string streamStderr) =
            CliRunner.RunCapturingStdout([line], [.. baseArgs, "--json-input", "--streaming"]);

        if (result == "error")
        {
            string? range = config.ContainsKey("language_id_map")
                ? null
                : $"[0, {config["num_languages"]!.GetValue<long>().ToString(CultureInfo.InvariantCulture)})";
            AssertSharedLanguageIdError(exit, stderr, languageId, range, $"{id} --json-input");
            Assert.Empty(Directory.GetFiles(dir.OutDir, "*", SearchOption.AllDirectories));
            Assert.Empty(FeedLines(stderr, warmup: false));

            AssertSharedLanguageIdError(streamExit, streamStderr, languageId, range, $"{id} --streaming");
            Assert.Empty(stdout);
            Assert.Empty(FeedLines(streamStderr, warmup: false));

            AssertSharedLanguageIdError(testExit, testStderr, languageId, range, $"{id} --test-mode");

            string existing = Path.Join(dir.Root, "keep.wav");
            File.WriteAllBytes(existing, [1, 2, 3]);
            (exit, stderr) = CliRunner.Run([line], [.. baseArgs, "--json-input", "--output-file", existing]);
            AssertSharedLanguageIdError(exit, stderr, languageId, range, $"{id} --output-file");
            Assert.Equal([1, 2, 3], File.ReadAllBytes(existing));
            Assert.Empty(FeedLines(stderr, warmup: false));
            return;
        }

        Assert.True(result is "warn" or "pass", $"{id}: unknown expect.result {result}");
        double lid = expect.GetProperty("lid").GetDouble();
        int warnings = result == "warn" ? 1 : 0;

        Assert.True(exit == 0, $"{id}: CLI exited {exit}: {stderr}");
        AssertWav(Path.Join(dir.OutDir, "0.wav"), stderr);
        AssertLanguageIdWarnings(stderr, warnings, $"{id} --json-input");
        AssertFedLid(stderr, lid, $"{id} --json-input");

        Assert.True(streamExit == 0, $"{id}: CLI --streaming exited {streamExit}: {streamStderr}");
        Assert.NotEmpty(stdout);
        AssertLanguageIdWarnings(streamStderr, warnings, $"{id} --streaming");
        AssertFedLid(streamStderr, lid, $"{id} --streaming");

        Assert.True(testExit == 0, $"{id}: CLI --test-mode exited {testExit}: {testStderr}");
        AssertLanguageIdWarnings(testStderr, warnings, $"{id} --test-mode");

        if (result == "warn")
        {
            (exit, stderr) = CliRunner.Run([line], [.. baseArgs, "--json-input", "--output-dir", dir.OutDir, "--quiet"]);
            Assert.True(exit == 0, $"{id}: CLI --quiet exited {exit}: {stderr}");
            AssertWav(Path.Join(dir.OutDir, "0.wav"), stderr);
            AssertLanguageIdWarnings(stderr, 0, $"{id} --quiet");

            (exit, stdout, stderr) = CliRunner.RunCapturingStdout([line], [.. baseArgs, "--json-input", "--streaming", "--quiet"]);
            Assert.True(exit == 0, $"{id}: CLI --streaming --quiet exited {exit}: {stderr}");
            Assert.NotEmpty(stdout);
            AssertLanguageIdWarnings(stderr, 0, $"{id} --streaming --quiet");

            (exit, stderr) = CliRunner.Run([line], [.. baseArgs, "--json-input", "--test-mode", "--quiet"]);
            Assert.True(exit == 0, $"{id}: CLI --test-mode --quiet exited {exit}: {stderr}");
            AssertLanguageIdWarnings(stderr, 0, $"{id} --test-mode --quiet");
        }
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

    /// <summary>Every synthesis run fed the int64 <c>lid</c> <paramref name="lid"/>.</summary>
    private static void AssertFedLid(string stderr, double lid, string label)
    {
        List<Dictionary<string, Fed>> runs = FeedLines(stderr, warmup: false);
        Assert.True(runs.Count > 0, $"{label}: no synthesis run: {stderr}");
        foreach (Dictionary<string, Fed> feed in runs)
        {
            Assert.True(feed.ContainsKey("lid"), $"{label}: no lid fed");
            Assert.Equal("int64", feed["lid"].Dtype);
            Assert.Equal([1L], feed["lid"].Shape);
            Assert.True(feed["lid"].Values.SequenceEqual([lid]), $"{label}: lid {string.Join(",", feed["lid"].Values)}, expected {lid}");
        }
    }

    /// <summary>
    /// Exit 1 and one error line that names the id (and <paramref name="range"/>
    /// when given), no stack trace.
    /// </summary>
    private static void AssertSharedLanguageIdError(int exit, string stderr, long id, string? range, string label)
    {
        Assert.True(exit == 1, $"{label}: CLI exited {exit}: {stderr}");
        string[] errors = Lines(stderr).Where(l => !l.StartsWith("[DBG]", StringComparison.Ordinal)
            && !l.StartsWith("[INF]", StringComparison.Ordinal)
            && !l.Contains("[W:onnxruntime", StringComparison.Ordinal)).ToArray();
        Assert.True(errors.Length == 1, $"{label}: expected one error line: {stderr}");
        Assert.Contains($"language_id {id.ToString(CultureInfo.InvariantCulture)}", errors[0], StringComparison.Ordinal);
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
        Assert.Contains("language_id 4", error, StringComparison.Ordinal);
        Assert.Contains("ja=0, en=1", error, StringComparison.Ordinal);
        Assert.DoesNotContain("Stack trace", stderr, StringComparison.Ordinal);
    }
}
