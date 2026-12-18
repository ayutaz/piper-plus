using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text.Json;
using Xunit;

namespace PiperPlus.Cli.Tests;

/// <summary>
/// The shared JSONL <c>prosody_features</c> contract (Issue #1086,
/// <c>docs/spec/inference-input-contract.toml</c> <c>[prosody_features.jsonl]</c>).
/// <para>
/// Reads <c>tests/fixtures/phoneme_input/jsonl_prosody_cases.json</c> for the
/// parser cases, and feeds
/// <c>tests/fixtures/audio-corpus/parity/prosody_phoneme_ids.jsonl</c> to the
/// CLI end to end.
/// </para>
/// </summary>
public sealed class JsonlProsodyContractTests
{
    private const string CasesFixture = "tests/fixtures/phoneme_input/jsonl_prosody_cases.json";
    private const string CliFixture = "tests/fixtures/audio-corpus/parity/prosody_phoneme_ids.jsonl";
    private const string Model = "test/models/multilingual-test-medium.onnx";

    private static readonly Lazy<JsonDocument> S_cases = new(
        () => JsonDocument.Parse(File.ReadAllText(RepoPath(CasesFixture))));

    public static TheoryData<string> ValidCaseNames() => Names("valid");

    public static TheoryData<string> InvalidCaseNames() => Names("invalid");

    [Theory]
    [MemberData(nameof(ValidCaseNames))]
    public void ValidLine_DecodesToExpectedRows(string name)
    {
        JsonElement c = Case("valid", name);

        long[]? actual = JsonlProsodyParser.FromUtterance(Deserialize(c.GetProperty("line").GetString()!));

        JsonElement expected = c.GetProperty("expected");
        if (expected.ValueKind == JsonValueKind.Null)
        {
            Assert.Null(actual);
            return;
        }

        long[] flat = expected.EnumerateArray()
            .SelectMany(row => row.EnumerateArray().Select(v => v.GetInt64()))
            .ToArray();
        Assert.Equal(flat, actual);
    }

    [Theory]
    [MemberData(nameof(InvalidCaseNames))]
    public void InvalidLine_IsRejectedWithCode(string name)
    {
        JsonElement c = Case("invalid", name);
        string code = c.GetProperty("error_code").GetString()!;

        FormatException ex = Assert.Throws<FormatException>(
            () => JsonlProsodyParser.FromUtterance(Deserialize(c.GetProperty("line").GetString()!)));

        Assert.StartsWith(JsonlProsodyParser.ErrorPrefix, ex.Message, StringComparison.Ordinal);
        Assert.Contains(code, ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void TextLine_IgnoresProsodyField()
    {
        // A line that carries `text` derives prosody from G2P; the CLI never
        // reads the field there, so even a malformed one must not matter.
        JsonlUtterance u = Deserialize("{\"text\": \"a\", \"prosody_features\": 5}");

        Assert.Equal("a", u.Text);
    }

    /// <summary>
    /// End to end: the three fixture lines (object / array / mixed with null)
    /// decode to the same rows, so with noise 0 the CLI must write identical
    /// audio for each, and audio different from the same ids without prosody.
    /// The ids are short enough for short-text padding, so this also checks
    /// that the prosody rows survive the padding.
    /// </summary>
    [Fact]
    public void Cli_AllElementForms_GiveIdenticalAudio_DifferentFromNoProsody()
    {
        string model = RepoPath(Model);
        string[] lines = File.ReadAllLines(RepoPath(CliFixture))
            .Where(l => !string.IsNullOrWhiteSpace(l))
            .ToArray();
        Assert.Equal(3, lines.Length);

        using JsonDocument first = JsonDocument.Parse(lines[0]);
        string noProsody =
            $"{{\"phoneme_ids\": {first.RootElement.GetProperty("phoneme_ids").GetRawText()}, " +
            $"\"language_id\": {first.RootElement.GetProperty("language_id").GetRawText()}}}";

        string outDir = Path.Join(Path.GetTempPath(), "piper-jsonl-prosody-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(outDir);
        try
        {
            (int exit, string stderr) = RunCli(
                [.. lines, noProsody],
                "--model", model, "--config", model + ".json", "--json-input",
                "--output-dir", outDir, "--noise-scale", "0", "--noise-w", "0",
                "--length-scale", "1", "--no-warmup", "--quiet");
            Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");

            byte[][] wavs = Enumerable.Range(0, 4)
                .Select(i => File.ReadAllBytes(Path.Join(outDir, $"{i}.wav")))
                .ToArray();
            Assert.Equal(wavs[0], wavs[1]);
            Assert.Equal(wavs[0], wavs[2]);
            Assert.NotEqual(wavs[0], wavs[3]);
        }
        finally
        {
            Directory.Delete(outDir, recursive: true);
        }
    }

    [Fact]
    public void Cli_InvalidProsody_FailsWithCode()
    {
        string model = RepoPath(Model);
        JsonElement c = Case("invalid", "length_mismatch");

        string outDir = Path.Join(Path.GetTempPath(), "piper-jsonl-prosody-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(outDir);
        try
        {
            (int exit, string stderr) = RunCli(
                [c.GetProperty("line").GetString()!],
                "--model", model, "--config", model + ".json", "--json-input",
                "--output-dir", outDir, "--no-warmup", "--quiet");

            Assert.NotEqual(0, exit);
            Assert.Contains(
                stderr.Split(Environment.NewLine),
                l => l.StartsWith(JsonlProsodyParser.ErrorPrefix + "wrong-shape-time-dim", StringComparison.Ordinal));
            Assert.False(File.Exists(Path.Join(outDir, "0.wav")));
        }
        finally
        {
            Directory.Delete(outDir, recursive: true);
        }
    }

    private static JsonlUtterance Deserialize(string line) =>
        JsonSerializer.Deserialize(line, CliJsonContext.Default.JsonlUtterance)!;

    private static TheoryData<string> Names(string group)
    {
        var data = new TheoryData<string>();
        foreach (JsonElement c in S_cases.Value.RootElement.GetProperty(group).EnumerateArray())
        {
            data.Add(c.GetProperty("name").GetString()!);
        }

        return data;
    }

    private static JsonElement Case(string group, string name) =>
        S_cases.Value.RootElement.GetProperty(group).EnumerateArray()
            .Single(c => c.GetProperty("name").GetString() == name);

    private static (int Exit, string Stderr) RunCli(IEnumerable<string> stdinLines, params string[] args)
    {
        // The CLI is a ProjectReference, so its assembly sits next to ours.
        string cliDll = Path.Join(AppContext.BaseDirectory, "PiperPlus.Cli.dll");
        string dotnet = Environment.GetEnvironmentVariable("DOTNET_HOST_PATH") is { Length: > 0 } host
            ? host
            : "dotnet";

        var psi = new ProcessStartInfo(dotnet)
        {
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        psi.ArgumentList.Add("exec");
        psi.ArgumentList.Add(cliDll);
        foreach (string a in args)
        {
            psi.ArgumentList.Add(a);
        }

        using Process p = Process.Start(psi)!;
        System.Threading.Tasks.Task<string> stderr = p.StandardError.ReadToEndAsync();
        System.Threading.Tasks.Task<string> stdout = p.StandardOutput.ReadToEndAsync();
        foreach (string line in stdinLines)
        {
            p.StandardInput.WriteLine(line);
        }

        p.StandardInput.Close();
        if (!p.WaitForExit(TimeSpan.FromMinutes(2)))
        {
            p.Kill(entireProcessTree: true);
            throw new TimeoutException("CLI did not exit within 2 minutes");
        }

        _ = stdout.Result;
        return (p.ExitCode, stderr.Result);
    }

    private static string RepoPath(string relative)
    {
        DirectoryInfo? d = new(AppContext.BaseDirectory);
        while (d is not null)
        {
            string path = Path.Join(d.FullName, relative.Replace('/', Path.DirectorySeparatorChar));
            if (File.Exists(path))
            {
                return path;
            }

            d = d.Parent;
        }

        throw new FileNotFoundException($"Could not locate {relative} from {AppContext.BaseDirectory}");
    }
}
