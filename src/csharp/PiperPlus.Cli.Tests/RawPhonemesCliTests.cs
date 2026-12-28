using System;
using System.IO;
using Xunit;

namespace PiperPlus.Cli.Tests;

/// <summary>
/// <c>--raw-phonemes</c> end to end: one stdin line is one utterance, read
/// like <c>[[ line ]]</c> (<c>rules.raw</c> of
/// <c>tests/fixtures/phoneme_input/inline_cases.json</c>).
/// </summary>
public sealed class RawPhonemesCliTests
{
    private const string Model = "test/models/multilingual-test-medium.onnx";

    /// <summary>
    /// A line with no token of the model's map is still an utterance: the
    /// frame alone (BOS, PAD, <c>$</c>), as <c>PiperVoice</c> synthesizes
    /// <c>[[ Q ]]</c>. The CLI used to skip it and write no file.
    /// </summary>
    [Fact]
    public void Cli_LineWithNoKnownToken_IsSynthesized()
    {
        string model = CliRunner.RepoPath(Model);
        string outDir = Path.Join(Path.GetTempPath(), "piper-raw-phonemes-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(outDir);
        try
        {
            (int exit, string stderr) = CliRunner.Run(
                ["Q"],
                "--model", model, "--config", model + ".json", "--raw-phonemes",
                "--output-dir", outDir, "--no-warmup", "--quiet");

            Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
            Assert.True(File.Exists(Path.Join(outDir, "0.wav")), $"no 0.wav: {stderr}");
        }
        finally
        {
            Directory.Delete(outDir, recursive: true);
        }
    }

    /// <summary>
    /// Blank lines are no utterance: only the line with a phoneme is
    /// numbered and printed (<c>rules.raw</c>, <c>raw_blank_lines</c>).
    /// </summary>
    [Fact]
    public void Cli_TestMode_SkipsBlankLines()
    {
        string model = CliRunner.RepoPath(Model);

        (int exit, string stderr) = CliRunner.Run(
            [string.Empty, "   ", "a", "\t"],
            "--test-mode", "--raw-phonemes", "--config", model + ".json");

        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        Assert.Contains("raw-phonemes line 1: phoneme_ids(5): [1, 0, 10, 0, 2]", stderr, StringComparison.Ordinal);
        Assert.DoesNotContain("raw-phonemes line 2", stderr, StringComparison.Ordinal);
    }

    /// <summary>
    /// <c>--test-mode</c> prints the IDs inference gets: the line's own
    /// <c>^</c> / <c>$</c> are not doubled by the multilingual frame.
    /// </summary>
    [Theory]
    [InlineData("Q", "phoneme_ids(3): [1, 0, 2]")]
    [InlineData("^ a $", "phoneme_ids(5): [1, 0, 10, 0, 2]")]
    public void Cli_TestMode_PrintsFramedIds(string line, string expected)
    {
        string model = CliRunner.RepoPath(Model);

        (int exit, string stderr) = CliRunner.Run(
            [line], "--test-mode", "--raw-phonemes", "--config", model + ".json");

        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        Assert.Contains(expected, stderr, StringComparison.Ordinal);
    }

    /// <summary>
    /// <c>--test-mode</c> with JSONL: a line that is not JSON exits 1 with
    /// the line the JSONL inference path prints,
    /// <c>piper-plus: jsonl: invalid-json (...) [JSONL line N]</c>, N the
    /// physical stdin line (the blank line counts). It used to log the error
    /// and exit 0.
    /// </summary>
    [Fact]
    public void Cli_TestMode_InvalidJson_ExitsOne()
    {
        (int exit, string stderr) = CliRunner.Run(
            ["{\"phoneme_ids\": [1, 2]}", string.Empty, "not json"], "--test-mode");

        Assert.True(exit == 1, $"CLI exited {exit}: {stderr}");
        string error = Assert.Single(
            stderr.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries),
            l => l.StartsWith("piper-plus: ", StringComparison.Ordinal));
        Assert.StartsWith("piper-plus: jsonl: invalid-json (", error, StringComparison.Ordinal);
        Assert.EndsWith("[JSONL line 3]", error, StringComparison.Ordinal);
    }
}
