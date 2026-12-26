using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using Xunit;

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
/// </summary>
public sealed partial class OnnxIoKindsCliTests
{
    private const string NoMapCase = "lid-without-language-map";
    private const string MapCase = "multilingual-prosody";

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
