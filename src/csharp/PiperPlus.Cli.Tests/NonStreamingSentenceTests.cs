// Issue #1503: the non-streaming plain-text paths of the CLI (--text, and a
// JSONL "text" line, written as one WAV / raw output) synthesize one sentence
// at a time and join them, as Python's PiperVoice.synthesize does
// (docs/spec/streaming-api-contract.toml [non_streaming]). Each sentence is
// [Strategy C silence][its audio][Strategy C silence] (Strategy C decided
// once, on the whole input) followed by trunc(sentence_silence * sample_rate)
// zero samples, after the last sentence too. Phoneme timing follows
// docs/spec/phoneme-timing-contract.toml [concatenation]: a sentence's
// entries are shifted by the samples already written before its audio.
//
// The unit tests drive TextStreaming.SynthesizeJoined (the loop Program.cs
// runs for both non-streaming paths) with fake G2P and inference; the end-to-
// end tests run the built CLI on test/models/multilingual-test-medium.onnx.

using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using PiperPlus.Core.Inference;
using Xunit;

namespace PiperPlus.Cli.Tests;

public sealed class NonStreamingSentenceTests
{
    private const int SampleRate = 22050;

    private const int StrategyCPad = 6615; // trunc(22050 * 300 / 1000)

    private const string SplitFixture = "tests/fixtures/text_splitter/contract.json";

    private const string Model = "test/models/multilingual-test-medium.onnx";

    public static TheoryData<string, string[]> SplitCases()
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(CliRunner.RepoPath(SplitFixture)));
        var data = new TheoryData<string, string[]>();
        foreach (JsonElement c in doc.RootElement.GetProperty("split_cases").EnumerateArray())
        {
            data.Add(
                c.GetProperty("input").GetString()!,
                c.GetProperty("expected").EnumerateArray().Select(e => e.GetString()!).ToArray());
        }

        return data;
    }

    /// <summary>
    /// Fake G2P and inference: inference n (1-based) returns
    /// <see cref="AudioLength"/> samples of value n, and one timing entry
    /// from 0 to 10 ms.
    /// </summary>
    private sealed class Recorder
    {
        public const int AudioLength = 1000;

        public List<string> Encoded { get; } = new();

        public int Inferences { get; private set; }

        public (long[] PhonemeIds, long[]? Prosody) Encode(string text)
        {
            lock (Encoded)
            {
                Encoded.Add(text);
            }

            return (Enumerable.Repeat(1L, 50).ToArray(), null);
        }

        public short[] Infer(long[] phonemeIds, long[]? prosody, Action<List<TimingWriter.PhonemeTimingEntry>>? timing)
        {
            Assert.NotEmpty(phonemeIds);
            Assert.Null(prosody);
            Inferences++;
            timing?.Invoke([new TimingWriter.PhonemeTimingEntry($"p{Inferences}", 0f, 10f, 10f)]);
            return Enumerable.Repeat((short)Inferences, AudioLength).ToArray();
        }
    }

    private static short[] ExpectedJoined(int sentences, int pad, int silence)
    {
        var expected = new List<short>();
        for (int n = 1; n <= sentences; n++)
        {
            expected.AddRange(new short[pad]);
            expected.AddRange(Enumerable.Repeat((short)n, Recorder.AudioLength));
            expected.AddRange(new short[pad]);
            expected.AddRange(new short[silence]);
        }

        return [.. expected];
    }

    [Theory]
    [MemberData(nameof(SplitCases))]
    public void SplitCase_OneInferencePerSentence_InOrder_SilenceAfterEach(string input, string[] expected)
    {
        var rec = new Recorder();

        short[] audio = TextStreaming.SynthesizeJoined(input, rec.Encode, rec.Infer, SampleRate, 0.2f);

        Assert.Equal(expected.Length, rec.Inferences);
        Assert.Equal(expected.Order(StringComparer.Ordinal), rec.Encoded.Order(StringComparer.Ordinal));
        if (expected.Length > 1 || (expected.Length == 1 && expected[0] != input))
        {
            Assert.DoesNotContain(input, rec.Encoded);
        }

        // Inference n's audio is the n-th sentence's: the order is the input's.
        int pad = TextStreaming.IsShortText(input) ? StrategyCPad : 0;
        Assert.Equal(ExpectedJoined(expected.Length, pad, 4410), audio);
    }

    [Theory]
    [InlineData(0f, 0)]
    [InlineData(0.05f, 1102)]
    [InlineData(1.001f, 22072)] // the product in binary64, as Python int(...)
    public void SentenceSilence_FollowsEverySentence_TheLastIncluded(float seconds, int silence)
    {
        var rec = new Recorder();

        short[] audio = TextStreaming.SynthesizeJoined(
            "This is the first sentence. And here is the second one!", rec.Encode, rec.Infer, SampleRate, seconds);

        Assert.Equal(2, rec.Inferences);
        Assert.Equal(ExpectedJoined(2, 0, silence), audio);
    }

    [Fact]
    public void ShortInput_StrategyCAroundEverySentence_ThenTheSentenceSilence()
    {
        // "Hi. Yo." is short as a whole, so every sentence gets the padding.
        var rec = new Recorder();

        short[] audio = TextStreaming.SynthesizeJoined("Hi. Yo.", rec.Encode, rec.Infer, SampleRate, 0.1f);

        Assert.Equal(2, rec.Inferences);
        Assert.Equal(ExpectedJoined(2, StrategyCPad, 2205), audio);
    }

    [Fact]
    public void WhitespaceOnly_IsNoInferenceAndNoAudio()
    {
        var rec = new Recorder();

        short[] audio = TextStreaming.SynthesizeJoined(" \u3000\t", rec.Encode, rec.Infer, SampleRate, 0.2f);

        Assert.Equal(0, rec.Inferences);
        Assert.Empty(audio);
    }

    [Fact]
    public void Timing_EachSentenceShiftedByTheSamplesWrittenBeforeIt()
    {
        // [concatenation]: offset = samples already written (audio, Strategy C
        // and sentence silence of the earlier sentences), plus this
        // sentence's leading Strategy C silence.
        var rec = new Recorder();
        var timing = new List<TimingWriter.PhonemeTimingEntry>();

        short[] audio = TextStreaming.SynthesizeJoined(
            "Hi. Yo. Ok.", rec.Encode, rec.Infer, SampleRate, 0.2f, timing);

        int unit = StrategyCPad + Recorder.AudioLength + StrategyCPad + 4410;
        Assert.Equal(3 * unit, audio.Length);
        Assert.Equal(["p1", "p2", "p3"], timing.Select(e => e.Phoneme));
        for (int i = 0; i < 3; i++)
        {
            float offset = (float)((double)((i * unit) + StrategyCPad) / SampleRate * 1000.0);
            Assert.Equal(offset, timing[i].StartMs);
            Assert.Equal(offset + 10f, timing[i].EndMs);
            Assert.Equal(10f, timing[i].DurationMs);
        }
    }

    [Fact]
    public void Timing_LongInput_NoStrategyCOffset()
    {
        var rec = new Recorder();
        var timing = new List<TimingWriter.PhonemeTimingEntry>();

        TextStreaming.SynthesizeJoined(
            "This is the first sentence. And here is the second one!", rec.Encode, rec.Infer, SampleRate, 0.5f, timing);

        Assert.Equal(0f, timing[0].StartMs);
        Assert.Equal((float)((double)(Recorder.AudioLength + 11025) / SampleRate * 1000.0), timing[1].StartMs);
    }

    // End to end: the built CLI on the test model. Noise 0 makes the audio
    // deterministic, so the non-streaming output can be compared with the
    // sentence-by-sentence --streaming output of the same text.
    private const string Text = "Hello there, my friend. How are you today? I am fine.";

    private static string[] ModelArgs()
    {
        string model = CliRunner.RepoPath(Model);
        return ["--model", model, "--config", model + ".json", "--language", "en", "--no-warmup",
                "--noise-scale", "0", "--noise-w", "0"];
    }

    private static byte[] RunRaw(IEnumerable<string> stdin, params string[] extra)
    {
        (int exit, byte[] stdout, string stderr) = CliRunner.RunCapturingStdout(stdin, [.. ModelArgs(), .. extra]);
        Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
        Assert.NotEmpty(stdout);
        return stdout;
    }

    [Theory]
    [InlineData("0.2")]
    [InlineData("0")]
    [InlineData("0.35")]
    public void Text_NonStreaming_IsTheStreamedSentencesJoined(string silence)
    {
        byte[] whole = RunRaw([], "--text", Text, "--output-raw", "--sentence-silence", silence);
        byte[] streamed = RunRaw([], "--text", Text, "--streaming", "--sentence-silence", silence);

        Assert.Equal(streamed, whole);
    }

    [Fact]
    public void JsonlText_NonStreaming_IsTheStreamedSentencesJoined()
    {
        string line = "{\"text\": \"" + Text + "\"}";
        byte[] whole = RunRaw([line], "--output-raw");
        byte[] streamed = RunRaw([line], "--streaming");

        Assert.Equal(streamed, whole);
    }

    [Fact]
    public void Text_SentenceSilence_IsAddedOncePerSentence()
    {
        // Three sentences: 0.5 s more sentence silence is 3 * 11025 samples more.
        byte[] none = RunRaw([], "--text", Text, "--output-raw", "--sentence-silence", "0");
        byte[] half = RunRaw([], "--text", Text, "--output-raw", "--sentence-silence", "0.5");

        Assert.Equal(none.Length + (3 * 11025 * 2), half.Length);
    }

    [Fact]
    public void Text_WithPhonemeSilence_SentenceSilenceStaysOncePerSentence()
    {
        // --phoneme-silence splits a sentence into phrases (here after the
        // "ð" of "there"); the sentence silence still follows each sentence once, not
        // each phrase (Python has no --phoneme-silence: sentences first, then
        // the phrases of each sentence).
        string[] phonemeSilence = ["--phoneme-silence", "ð:0.1"];
        byte[] none = RunRaw([], ["--text", Text, "--output-raw", "--sentence-silence", "0", .. phonemeSilence]);
        byte[] half = RunRaw([], ["--text", Text, "--output-raw", "--sentence-silence", "0.5", .. phonemeSilence]);
        byte[] noPhonemeSilence = RunRaw([], "--text", Text, "--output-raw", "--sentence-silence", "0");

        // The phoneme silence did split a sentence.
        Assert.NotEqual(noPhonemeSilence.Length, none.Length);
        Assert.Equal(none.Length + (3 * 11025 * 2), half.Length);
    }

    [Fact]
    public void Text_Timing_SecondSentenceStartsAfterTheFirstAndItsSilence()
    {
        string dir = Path.Join(Path.GetTempPath(), "piper-1503-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            const string first = "Hello there, my friend.";
            const string second = "How are you today?";
            string timingBoth = Path.Join(dir, "both.json");
            string timingSecond = Path.Join(dir, "second.json");
            (int exit, _, string stderr) = CliRunner.RunCapturingStdout(
                [], [.. ModelArgs(), "--text", first + " " + second, "--output-file", Path.Join(dir, "both.wav"),
                     "--output-timing", timingBoth]);
            Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
            (exit, _, stderr) = CliRunner.RunCapturingStdout(
                [], [.. ModelArgs(), "--text", second, "--output-file", Path.Join(dir, "second.wav"),
                     "--output-timing", timingSecond]);
            Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
            byte[] firstRaw = RunRaw([], "--text", first, "--output-raw");

            double[] both = StartTimes(timingBoth);
            double[] alone = StartTimes(timingSecond);
            double offset = (double)(firstRaw.Length / 2) / SampleRate * 1000.0;

            // The second sentence's entries are its own, shifted by the first
            // sentence's audio and its 0.2 s silence.
            Assert.True(both.Length > alone.Length);
            double[] tail = both[^alone.Length..];
            for (int i = 0; i < alone.Length; i++)
            {
                Assert.InRange(tail[i] - (alone[i] + offset), -0.01, 0.01);
            }
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static double[] StartTimes(string timingJson)
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(timingJson));
        return doc.RootElement.GetProperty("phonemes").EnumerateArray()
            .Select(p => p.GetProperty("start_ms").GetDouble())
            .ToArray();
    }
}
