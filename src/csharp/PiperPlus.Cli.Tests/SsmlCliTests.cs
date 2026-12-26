using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using Xunit;

namespace PiperPlus.Cli.Tests;

/// <summary>
/// SSML input end to end (Issue #1080): <c>--text</c> and the <c>text</c> of
/// JSONL are read as SSML when they are SSML (detection rule of
/// <c>docs/spec/ssml-contract.toml</c>), as the Go and Rust CLIs do. Each
/// segment is synthesized at length_scale × rate, a <c>&lt;break&gt;</c> is
/// silence, and the sentence silence ends the document once.
/// </summary>
public sealed class SsmlCliTests
{
    private const string Model = "test/models/multilingual-test-medium.onnx";

    // Longer than the short-text limit, so Strategy C does not pad the plain text.
    private const string Sentence = "hola mundo, esto es una prueba";

    // 22050 Hz model: 500 ms is 11025 samples.
    private const int BreakSamples = 11025;

    private static (int Exit, string Stderr, byte[]? Wav) Synthesize(
        IEnumerable<string> stdinLines, params string[] extra)
    {
        string model = CliRunner.RepoPath(Model);
        string output = Path.Join(Path.GetTempPath(), $"piper-ssml-{Guid.NewGuid():N}.wav");
        try
        {
            (int exit, string stderr) = CliRunner.Run(
                stdinLines,
                [
                    "--model", model, "--config", model + ".json", "--language", "es",
                    "--noise-scale", "0", "--noise-w", "0", "--no-warmup", "--quiet",
                    "--output_file", output, .. extra,
                ]);
            return (exit, stderr, File.Exists(output) ? File.ReadAllBytes(output) : null);
        }
        finally
        {
            File.Delete(output);
        }
    }

    private static byte[] Text(string text, params string[] extra)
    {
        (int exit, string stderr, byte[]? wav) = Synthesize([], [.. extra, "--text", text]);
        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        Assert.True(wav is not null, $"no WAV: {stderr}");
        return wav!;
    }

    private static string JsonlLine(string text) =>
        "{\"text\":\"" + JsonEncodedText.Encode(text) + "\"}";

    [Fact]
    public void Text_ProsodyRate_IsPlainTextAtTheScaledLength()
    {
        // x-slow is length_scale × 1.5: the same audio as the plain sentence
        // with --length-scale 1.5 (one segment, then the sentence silence).
        byte[] ssml = Text($"<speak><prosody rate=\"x-slow\">{Sentence}</prosody></speak>");
        byte[] plain = Text(Sentence, "--length-scale", "1.5");

        Assert.Equal(plain, ssml);
    }

    [Fact]
    public void Text_Break_AddsItsSilence()
    {
        byte[] plain = Text(Sentence);
        byte[] ssml = Text($"<speak>{Sentence}<break time=\"500ms\"/></speak>");

        Assert.Equal(plain.Length + (BreakSamples * 2), ssml.Length);
        Assert.Equal(plain.AsSpan(44, plain.Length - 44).ToArray(), ssml.AsSpan(44, plain.Length - 44).ToArray());
        Assert.All(ssml.AsSpan(plain.Length).ToArray(), b => Assert.Equal(0, b));
    }

    [Fact]
    public void Text_PlainText_IsNotReadAsSsml()
    {
        // "<speaker>" is not SSML ([detection]): read as before, as one utterance.
        byte[] audio = Text("<speaker> " + Sentence);

        Assert.True(audio.Length > 44);
    }

    [Fact]
    public void Jsonl_SsmlText_IsTheSameAsTextMode()
    {
        string ssml = $"<speak>{Sentence}<break time=\"500ms\"/></speak>";
        (int exit, string stderr, byte[]? wav) = Synthesize([JsonlLine(ssml)], "--json-input");

        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        Assert.Equal(Text(ssml), wav);
    }

    [Fact]
    public void Jsonl_SsmlOverSizeLimit_ExitsOneWithoutAudio()
    {
        // Over 100000 code points (ssml-contract.toml [size_limit]). JSONL,
        // not --text: a Windows command line is limited to 32767 characters.
        string ssml = "<speak>" + new string('a', 100_000) + "</speak>";
        (int exit, string stderr, byte[]? wav) = Synthesize([JsonlLine(ssml)], "--json-input");

        Assert.True(exit == 1, $"CLI exited {exit}: {stderr}");
        Assert.Contains("100000", stderr, StringComparison.Ordinal);
        Assert.Null(wav);
    }

    [Fact]
    public void Text_SsmlWithOutputTiming_WritesTheAudioAndNoTiming()
    {
        // Segmented SSML has no aligned durations: the audio is written, no
        // timing file, exit 0, and one "piper-plus: durations: unavailable"
        // line, also with --quiet (docs/spec/onnx-io-signature.toml
        // [runtime_feed.cli]).
        string timing = Path.Join(Path.GetTempPath(), $"piper-ssml-{Guid.NewGuid():N}.json");
        try
        {
            (int exit, string stderr, byte[]? wav) = Synthesize(
                [], "--output-timing", timing, "--text", $"<speak>{Sentence}</speak>");

            Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
            Assert.NotNull(wav);
            Assert.False(File.Exists(timing));
            string line = Assert.Single(
                stderr.Split('\n').Select(l => l.TrimEnd('\r')),
                l => l.Contains("piper-plus: durations:", StringComparison.Ordinal));
            Assert.Equal(
                "piper-plus: durations: unavailable (SSML input is synthesized segment by segment, "
                + $"so there are no aligned durations); no timing written to {timing}",
                line);
        }
        finally
        {
            File.Delete(timing);
        }
    }

    private static string EnvelopeCaseText(string id)
    {
        using JsonDocument fixture = JsonDocument.Parse(
            File.ReadAllText(CliRunner.RepoPath("tests/fixtures/ssml/contract.json")));
        foreach (JsonElement c in fixture.RootElement.GetProperty("envelope_cases").EnumerateArray())
        {
            if (c.GetProperty("id").GetString() == id)
            {
                return c.GetProperty("text").GetString()!;
            }
        }

        throw new KeyNotFoundException(id);
    }

    private static string StreamedSentences(string text)
    {
        string model = CliRunner.RepoPath(Model);
        (int exit, string stderr) = CliRunner.Run(
            [],
            "--model", model, "--config", model + ".json", "--language", "es",
            "--noise-scale", "0", "--noise-w", "0", "--no-warmup",
            "--streaming", "--text", text);
        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        int start = stderr.IndexOf("Streamed ", StringComparison.Ordinal);
        Assert.True(start >= 0, $"no stream summary: {stderr}");
        return stderr[start..stderr.IndexOf('\n', start)].TrimEnd();
    }

    /// <summary>
    /// envelope_cases <c>leading_info_separator</c> (<c>U+001C&lt;speak&gt;A. B.&lt;/speak&gt;</c>):
    /// the envelope check alone says plain text, but the CLI removes control
    /// characters before it splits sentences (input-sanitize contract), so at
    /// the entry the SSML document is one unit. The same text without the
    /// envelope is two sentences.
    /// </summary>
    [Fact]
    public void Streaming_LeadingInfoSeparator_IsOneSsmlUnitAfterSanitizing()
    {
        string text = EnvelopeCaseText("leading_info_separator");
        Assert.StartsWith("\u001c<speak>", text, StringComparison.Ordinal);

        Assert.Equal("Streamed 1 sentence(s).", StreamedSentences(text));
        Assert.Equal("Streamed 2 sentence(s).", StreamedSentences("\u001cA. B."));
    }

    private static byte[] StreamedPcm(IEnumerable<string> stdinLines, params string[] extra)
    {
        string model = CliRunner.RepoPath(Model);
        (int exit, byte[] stdout, string stderr) = CliRunner.RunCapturingStdout(
            stdinLines,
            [
                "--model", model, "--config", model + ".json", "--language", "es",
                "--noise-scale", "0", "--noise-w", "0", "--no-warmup", "--quiet",
                "--streaming", .. extra,
            ]);
        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        return stdout;
    }

    /// <summary>
    /// <c>--streaming</c> with an SSML <c>--text</c> writes the document as one
    /// chunk, synthesized as SSML (segments, breaks, rate) and ending with the
    /// sentence silence once: the same samples as the WAV without
    /// <c>--streaming</c>. Before, the sentence loop phonemized the markup as
    /// plain text.
    /// </summary>
    [Fact]
    public void Streaming_SsmlText_IsTheSsmlSynthesisAsOneChunk()
    {
        string ssml = $"<speak>{Sentence}<break time=\"500ms\"/>{Sentence}</speak>";
        byte[] wav = Text(ssml, "--sentence-silence", "0.25");
        byte[] pcm = StreamedPcm([], "--sentence-silence", "0.25", "--text", ssml);

        Assert.Equal(wav.AsSpan(44).ToArray(), pcm);
    }

    /// <summary>
    /// A JSONL <c>text</c> entry that is SSML is one chunk under
    /// <c>--streaming</c> too, the same samples as the <c>--text</c> WAV.
    /// </summary>
    [Fact]
    public void Streaming_SsmlJsonlEntry_IsTheSsmlSynthesisAsOneChunk()
    {
        string ssml = $"<speak>{Sentence}<break time=\"500ms\"/>{Sentence}</speak>";
        byte[] wav = Text(ssml, "--sentence-silence", "0.25");
        byte[] jsonl = StreamedPcm([JsonlLine(ssml)], "--sentence-silence", "0.25");

        Assert.Equal(wav.AsSpan(44).ToArray(), jsonl);
    }
}
