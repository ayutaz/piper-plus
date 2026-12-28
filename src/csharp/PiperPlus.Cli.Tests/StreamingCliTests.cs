using System;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using Xunit;

namespace PiperPlus.Cli.Tests;

/// <summary>
/// <c>--text --streaming</c> end to end (issue #1089): the CLI synthesizes one
/// sentence at a time and writes each sentence's raw PCM int16 (no WAV
/// header) to stdout, each chunk followed by <c>--sentence-silence</c>.
/// <c>--output-raw</c> writes the same format from the non-streaming path, in
/// one piece (Issue #1503: also one inference per sentence); an explicit <c>--output-file</c>, <c>--output-dir</c>,
/// <c>--output-timing</c> or <c>--test-mode</c> is refused before the model
/// is loaded.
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
    public void OutputRaw_WithoutStreaming_WritesRawPcmInOnePiece()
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
            Assert.StartsWith("--streaming cannot be combined with --output-timing", stderr, StringComparison.Ordinal);
            Assert.DoesNotContain("Exception", stderr, StringComparison.Ordinal);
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

    [GeneratedRegex(@"Streamed utterance (?<line>\d+) \((?<samples>\d+) samples\)")]
    private static partial Regex StreamedLine();

    private static int ModelSampleRate()
    {
        string config = CliRunner.RepoPath(Model + ".json");
        using System.Text.Json.JsonDocument doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(config));
        return doc.RootElement.GetProperty("audio").GetProperty("sample_rate").GetInt32();
    }

    private static long[] ChunkSampleCounts(Regex log, string stderr)
        => log.Matches(stderr)
            .Select(m => long.Parse(m.Groups["samples"].Value, System.Globalization.CultureInfo.InvariantCulture))
            .ToArray();

    /// <summary>
    /// stdout is the chunks one after another; each chunk ends with at least
    /// <paramref name="silenceSamples"/> zero samples.
    /// </summary>
    private static void AssertEveryChunkEndsWithSilence(byte[] stdout, long[] chunkSamples, int silenceSamples)
    {
        Assert.NotEmpty(chunkSamples);
        Assert.Equal(chunkSamples.Sum() * 2, stdout.LongLength);
        short[] pcm = new short[stdout.Length / 2];
        Buffer.BlockCopy(stdout, 0, pcm, 0, stdout.Length);
        long end = 0;
        foreach (long n in chunkSamples)
        {
            end += n;
            Assert.True(n > silenceSamples, $"chunk of {n} samples is no longer than its silence");
            int start = (int)(end - silenceSamples);
            Assert.True(
                pcm.AsSpan(start, silenceSamples).IndexOfAnyExcept((short)0) < 0,
                $"chunk ending at sample {end} does not end with {silenceSamples} zero samples");
        }
    }

    [Fact]
    public void Streaming_EverySentenceEndsWithTheSentenceSilence()
    {
        // Rule 2 (Issue #1089): each sentence, the last one too, is followed
        // by --sentence-silence seconds of silence.
        (int exit, byte[] stdout, string stderr) = RunText("--streaming", "--sentence-silence", "0.5");

        AssertSentenceBySentenceRawPcm(exit, stdout, stderr);
        AssertEveryChunkEndsWithSilence(
            stdout, ChunkSampleCounts(StreamedSentence(), stderr), (int)(ModelSampleRate() * 0.5f));
    }

    [Fact]
    public void Streaming_DefaultSentenceSilence_IsThatOfTheNonStreamingPath()
    {
        // The default --sentence-silence (0.2 s) applies to every chunk.
        (int exit, byte[] stdout, string stderr) = RunText("--streaming");

        AssertSentenceBySentenceRawPcm(exit, stdout, stderr);
        AssertEveryChunkEndsWithSilence(
            stdout, ChunkSampleCounts(StreamedSentence(), stderr), (int)(ModelSampleRate() * 0.2f));
    }

    [Fact]
    public void Streaming_RawPhonemes_OneChunkPerLine_EachEndingWithSilence()
    {
        string model = CliRunner.RepoPath(Model);
        (int exit, byte[] stdout, string stderr) = CliRunner.RunCapturingStdout(
            ["k o N n i ch i w a", string.Empty, "a r i g a t o o"],
            "--model", model, "--config", model + ".json", "--raw-phonemes",
            "--no-warmup", "--debug", "--streaming", "--sentence-silence", "0.5");

        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");

        // The blank line is no utterance.
        Assert.Equal(["1", "2"], StreamedLine().Matches(stderr).Select(m => m.Groups["line"].Value));
        AssertEveryChunkEndsWithSilence(
            stdout, ChunkSampleCounts(StreamedLine(), stderr), (int)(ModelSampleRate() * 0.5f));
    }

    [Fact]
    public void Streaming_JsonlPhonemeIdsLines_OneChunkPerLine_EachEndingWithSilence()
    {
        string model = CliRunner.RepoPath(Model);
        (int exit, byte[] stdout, string stderr) = CliRunner.RunCapturingStdout(
            ["{\"phoneme_ids\": [1, 0, 10, 0, 11, 0, 10, 0, 2]}", "{\"phoneme_ids\": [1, 0, 11, 0, 10, 0, 11, 0, 2]}"],
            "--model", model, "--config", model + ".json", "--language", "en",
            "--no-warmup", "--debug", "--streaming", "--sentence-silence", "0.5");

        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        Assert.Equal(["1", "2"], StreamedLine().Matches(stderr).Select(m => m.Groups["line"].Value));
        AssertEveryChunkEndsWithSilence(
            stdout, ChunkSampleCounts(StreamedLine(), stderr), (int)(ModelSampleRate() * 0.5f));
    }

    [Fact]
    public void Streaming_JsonlTextEntry_EverySentenceEndsWithTheSentenceSilence()
    {
        string model = CliRunner.RepoPath(Model);
        (int exit, byte[] stdout, string stderr) = CliRunner.RunCapturingStdout(
            ["{\"text\": \"" + ThreeSentences + "\"}"],
            "--model", model, "--config", model + ".json", "--language", "en",
            "--no-warmup", "--debug", "--streaming", "--sentence-silence", "0.5");

        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        AssertEveryChunkEndsWithSilence(
            stdout, ChunkSampleCounts(StreamedSentence(), stderr), (int)(ModelSampleRate() * 0.5f));
    }

    /// <summary>
    /// Rule 5 (Issue #1089): an explicit output file, output directory,
    /// timing file or --test-mode is refused with --streaming before the
    /// model is loaded (the model path here does not exist).
    /// </summary>
    [Theory]
    [InlineData("--output-file", "--output-file", "out.wav")]
    [InlineData("--output-file", "-f", "out.wav")]
    [InlineData("--output-file", "--output_file", "-")]
    [InlineData("--output-dir", "--output-dir", "outdir")]
    [InlineData("--output-dir", "-d", "outdir")]
    [InlineData("--output-timing", "--output-timing", "timing.json")]
    [InlineData("--test-mode", "--test-mode", null)]
    public void Streaming_WithExplicitOutputOrTestMode_IsRefusedBeforeTheModelIsLoaded(
        string flag, string typed, string? value)
    {
        string dir = Path.Join(Path.GetTempPath(), "piper-streaming-refuse-" + Guid.NewGuid().ToString("N"));
        string missingModel = Path.Join(dir, "missing.onnx");
        try
        {
            string[] option = [typed];
            if (value is not null)
            {
                option = [typed, value == "-" ? value : Path.Join(dir, value)];
            }

            (int exit, byte[] stdout, string stderr) = CliRunner.RunCapturingStdout(
                [],
                ["--model", missingModel, "--text", ThreeSentences, "--streaming", .. option]);

            Assert.NotEqual(0, exit);
            Assert.StartsWith($"--streaming cannot be combined with {flag}", stderr, StringComparison.Ordinal);
            Assert.DoesNotContain("Exception", stderr, StringComparison.Ordinal);
            Assert.Empty(stdout);
            Assert.False(Directory.Exists(dir), "the refused run created output");
        }
        finally
        {
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, recursive: true);
            }
        }
    }

    [Fact]
    public void Streaming_WithStdinJsonlAndExplicitOutputFile_IsRefused()
    {
        string model = CliRunner.RepoPath(Model);
        string file = Path.Join(Path.GetTempPath(), "piper-streaming-" + Guid.NewGuid().ToString("N") + ".wav");
        (int exit, byte[] stdout, string stderr) = CliRunner.RunCapturingStdout(
            ["{\"text\": \"" + ThreeSentences + "\"}"],
            "--model", model, "--config", model + ".json", "--language", "en",
            "--no-warmup", "--streaming", "--output-file", file);

        Assert.NotEqual(0, exit);
        Assert.StartsWith("--streaming cannot be combined with --output-file", stderr, StringComparison.Ordinal);
        Assert.Empty(stdout);
        Assert.False(File.Exists(file));
    }

    [Fact]
    public void Streaming_RefusedBeforeReadingLargeStdin_ReportsTheRefusal()
    {
        // The CLI refuses --streaming with --output-file before it reads
        // stdin, so it exits with most of this input unread. ~2 MB is past
        // any pipe buffer: the runner's write fails with "Broken pipe" every
        // time, which it must absorb so the exit code and stderr reach the
        // test (Streaming_WithStdinJsonlAndExplicitOutputFile_IsRefused hit
        // the same race on one line, now and then).
        string model = CliRunner.RepoPath(Model);
        string file = Path.Join(Path.GetTempPath(), "piper-streaming-" + Guid.NewGuid().ToString("N") + ".wav");
        string line = "{\"text\": \"" + new string('a', 1000) + "\"}";
        (int exit, byte[] stdout, string stderr) = CliRunner.RunCapturingStdout(
            Enumerable.Repeat(line, 2000),
            "--model", model, "--config", model + ".json", "--language", "en",
            "--no-warmup", "--streaming", "--output-file", file);

        Assert.NotEqual(0, exit);
        Assert.StartsWith("--streaming cannot be combined with --output-file", stderr, StringComparison.Ordinal);
        Assert.Empty(stdout);
        Assert.False(File.Exists(file));
    }

    [Fact]
    public void Streaming_TextWithoutOutputOptions_IsNotRefusedForTheImplicitOutputWav()
    {
        // --text alone defaults to output.wav without --streaming; that
        // default is no reason to refuse, and nothing is written there.
        (int exit, byte[] stdout, string stderr) = RunText("--streaming");

        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        Assert.DoesNotContain("cannot be combined", stderr, StringComparison.Ordinal);
        Assert.NotEmpty(stdout);
    }

    [Fact]
    public void Streaming_SsmlEnvelope_IsOneChunk()
    {
        // Rule 7: an SSML envelope is one unit, as the non-streaming path
        // synthesizes it; the sentences inside and after it are not split.
        const string ssml = "<speak>Hello there. How are you?</speak> Fine. Good.";
        string model = CliRunner.RepoPath(Model);
        (int exit, byte[] stdout, string stderr) = CliRunner.RunCapturingStdout(
            [],
            "--model", model, "--config", model + ".json", "--text", ssml,
            "--language", "en", "--no-warmup", "--debug", "--streaming");

        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        Match[] chunks = StreamedSentence().Matches(stderr).ToArray();
        Assert.Equal([ssml], chunks.Select(m => m.Groups["text"].Value));
        Assert.Contains("Streamed 1 sentence(s).", stderr, StringComparison.Ordinal);
        Assert.Equal(ChunkSampleCounts(StreamedSentence(), stderr).Sum() * 2, stdout.LongLength);
    }

    [Fact]
    public void Streaming_WhitespaceOnlyText_IsZeroChunks()
    {
        // Rule 8: "   " has no sentence, so no inference and no audio, and
        // the run succeeds.
        string model = CliRunner.RepoPath(Model);
        (int exit, byte[] stdout, string stderr) = CliRunner.RunCapturingStdout(
            [],
            "--model", model, "--config", model + ".json", "--text", "   ",
            "--language", "en", "--no-warmup", "--debug", "--streaming");

        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        Assert.Empty(stdout);
        Assert.Empty(StreamedSentence().Matches(stderr));
        Assert.Contains("Streamed 0 sentence(s).", stderr, StringComparison.Ordinal);
    }

    [Fact]
    public void Streaming_WhitespaceOnlyJsonlText_IsZeroChunks()
    {
        string model = CliRunner.RepoPath(Model);
        (int exit, byte[] stdout, string stderr) = CliRunner.RunCapturingStdout(
            ["{\"text\": \"   \"}"],
            "--model", model, "--config", model + ".json", "--language", "en",
            "--no-warmup", "--debug", "--streaming");

        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        Assert.Empty(stdout);
        Assert.Empty(StreamedSentence().Matches(stderr));
    }

    [Fact]
    public void Streaming_AppliesTheCustomDictionary_ToTextAndJsonlText()
    {
        // Rule 2: the custom dictionary applies to the streamed text, as
        // without --streaming.
        string dict = Path.Join(Path.GetTempPath(), "piper-streaming-dict-" + Guid.NewGuid().ToString("N") + ".json");
        File.WriteAllText(dict, "{\"version\": \"1.0\", \"entries\": {\"Fine\": \"Wonderful\"}}");
        try
        {
            string[] expected = ["Hello there.", "How are you?", "Wonderful."];

            (int exit, byte[] stdout, string stderr) = RunText("--streaming", "--custom-dict", dict);
            Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
            Assert.Equal(expected, StreamedSentence().Matches(stderr).Select(m => m.Groups["text"].Value));
            Assert.Equal(ChunkSampleCounts(StreamedSentence(), stderr).Sum() * 2, stdout.LongLength);

            string model = CliRunner.RepoPath(Model);
            (exit, _, stderr) = CliRunner.RunCapturingStdout(
                ["{\"text\": \"" + ThreeSentences + "\"}"],
                "--model", model, "--config", model + ".json", "--language", "en",
                "--no-warmup", "--debug", "--streaming", "--custom-dict", dict);
            Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
            Assert.Equal(expected, StreamedSentence().Matches(stderr).Select(m => m.Groups["text"].Value));
        }
        finally
        {
            File.Delete(dict);
        }
    }
}
