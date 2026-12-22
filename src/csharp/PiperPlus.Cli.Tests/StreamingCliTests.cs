using System;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using Xunit;

namespace PiperPlus.Cli.Tests;

/// <summary>
/// <c>--text --streaming</c> end to end (issue #1089): the CLI synthesizes one
/// sentence at a time and writes each sentence's raw PCM int16 (no WAV
/// header) to stdout. <c>--output-raw</c> writes the same format from the
/// ordinary whole-input path; <c>--output-timing</c> is refused with
/// <c>--streaming</c>.
/// </summary>
public sealed partial class StreamingCliTests
{
    private const string Model = "test/models/multilingual-test-medium.onnx";

    private const string ThreeSentences = "Hello there. How are you? Fine.";

    [GeneratedRegex(@"Streamed sentence: ""(?<text>[^""]*)"" \((?<samples>\d+) samples\)")]
    private static partial Regex StreamedSentence();

    private static (int Exit, byte[] Stdout, string Stderr) RunText(params string[] extra)
    {
        string model = CliRunner.RepoPath(Model);
        return CliRunner.RunCapturingStdout(
            [],
            ["--model", model, "--config", model + ".json", "--text", ThreeSentences,
             "--language", "en", "--no-warmup", "--debug", .. extra]);
    }

    private static void AssertSentenceBySentenceRawPcm(int exit, byte[] stdout, string stderr)
    {
        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");

        // One chunk per sentence, in order, and stdout is exactly their
        // samples as int16: raw PCM, no WAV header.
        Match[] chunks = StreamedSentence().Matches(stderr).ToArray();
        Assert.Equal(
            ["Hello there.", "How are you?", "Fine."],
            chunks.Select(m => m.Groups["text"].Value));
        Assert.Contains("Streamed 3 sentence(s).", stderr, StringComparison.Ordinal);
        long samples = chunks.Sum(m => long.Parse(m.Groups["samples"].Value, System.Globalization.CultureInfo.InvariantCulture));
        Assert.True(samples > 0);
        Assert.Equal(samples * 2, stdout.LongLength);
        Assert.False(stdout.AsSpan(0, 4).SequenceEqual("RIFF"u8), "stdout starts with a WAV header");
    }

    [Fact]
    public void Streaming_WritesEachSentenceAsRawPcmToStdout()
    {
        (int exit, byte[] stdout, string stderr) = RunText("--streaming");

        AssertSentenceBySentenceRawPcm(exit, stdout, stderr);
    }

    [Fact]
    public void Streaming_WithOutputRaw_StillStreamsSentenceBySentence()
    {
        // --streaming selects raw stdout itself; --output-raw adds nothing.
        (int exit, byte[] stdout, string stderr) = RunText("--streaming", "--output-raw");

        AssertSentenceBySentenceRawPcm(exit, stdout, stderr);
    }

    [Fact]
    public void OutputRaw_WithoutStreaming_SynthesizesTheWholeInputOnce()
    {
        (int exit, byte[] stdout, string stderr) = RunText("--output-raw");

        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        Assert.DoesNotContain("Streamed", stderr, StringComparison.Ordinal);
        Assert.NotEmpty(stdout);
        Assert.Equal(0, stdout.Length % 2);
        Assert.False(stdout.AsSpan(0, 4).SequenceEqual("RIFF"u8), "stdout starts with a WAV header");
    }

    [Fact]
    public void Streaming_WithOutputTiming_IsRefused()
    {
        string timing = Path.Join(Path.GetTempPath(), "piper-streaming-timing-" + Guid.NewGuid().ToString("N") + ".json");
        try
        {
            (int exit, byte[] stdout, string stderr) = RunText("--streaming", "--output-timing", timing);

            Assert.NotEqual(0, exit);
            Assert.Contains("--output-timing cannot be combined with --streaming", stderr, StringComparison.Ordinal);
            Assert.Empty(stdout);
            Assert.False(File.Exists(timing));
        }
        finally
        {
            File.Delete(timing);
        }
    }

    [Fact]
    public void Streaming_JsonlTextEntry_StreamsSentenceBySentence()
    {
        // A stdin JSONL "text" entry under --streaming is split into
        // sentences too; it used to be synthesized whole (Issue #1089).
        string model = CliRunner.RepoPath(Model);
        (int exit, byte[] stdout, string stderr) = CliRunner.RunCapturingStdout(
            ["{\"text\": \"" + ThreeSentences + "\"}"],
            "--model", model, "--config", model + ".json", "--language", "en",
            "--no-warmup", "--debug", "--streaming");

        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        Match[] chunks = StreamedSentence().Matches(stderr).ToArray();
        Assert.Equal(
            ["Hello there.", "How are you?", "Fine."],
            chunks.Select(m => m.Groups["text"].Value));
        long samples = chunks.Sum(m => long.Parse(m.Groups["samples"].Value, System.Globalization.CultureInfo.InvariantCulture));
        Assert.True(samples > 0);
        Assert.Equal(samples * 2, stdout.LongLength);
    }
}
