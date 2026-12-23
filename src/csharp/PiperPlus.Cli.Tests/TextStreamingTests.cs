// Issue #1017: with --streaming and several sentences, the CLI synthesized the
// whole input once, threw that audio away and then synthesized each sentence.
// TextStreaming is the sentence loop --streaming runs; the delegates stand in
// for the G2P and the ONNX session, so the tests count the calls.

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using PiperPlus.Core.Inference;
using PiperPlus.Core.Phonemize;
using Xunit;

namespace PiperPlus.Cli.Tests;

public class TextStreamingTests
{
    private const int SampleRate = 22050;

    private sealed class Recorder
    {
        public List<string> Encoded { get; } = new();

        public int Inferences { get; private set; }

        public (long[] PhonemeIds, long[]? Prosody) Encode(string text)
        {
            lock (Encoded)
            {
                Encoded.Add(text);
            }

            // Enough IDs that ShortTextProcessor's phoneme-count rules don't matter.
            return (Enumerable.Repeat(1L, 50).ToArray(), null);
        }

        public short[] Infer(long[] phonemeIds, long[]? prosody)
        {
            Assert.NotEmpty(phonemeIds);
            Assert.Null(prosody);
            Inferences++;
            return new short[1000];
        }
    }

    [Fact]
    public void SeveralSentences_OneInferencePerSentence_NoWholeInputSynthesis()
    {
        const string text = "今日は良い天気ですね。明日は雨が降るでしょう！本当ですか？";
        var rec = new Recorder();

        List<SentenceAudio> chunks = TextStreaming
            .SynthesizeSentences(text, rec.Encode, rec.Infer, SampleRate)
            .ToList();

        string[] sentences = ["今日は良い天気ですね。", "明日は雨が降るでしょう！", "本当ですか？"];
        Assert.Equal(3, rec.Inferences);
        Assert.Equal(sentences, chunks.Select(c => c.Text));

        // G2P may run the sentences in parallel, so compare without order.
        Assert.Equal(sentences.Order(), rec.Encoded.Order());
        Assert.DoesNotContain(text, rec.Encoded);
    }

    [Fact]
    public void FirstChunk_NeedsOneInference()
    {
        var rec = new Recorder();

        using IEnumerator<SentenceAudio> e = TextStreaming
            .SynthesizeSentences("One sentence here. Another one there. And a third.", rec.Encode, rec.Infer, SampleRate)
            .GetEnumerator();

        Assert.True(e.MoveNext());
        Assert.Equal(1, rec.Inferences);
    }

    [Theory]
    [InlineData("今日は良い天気ですね。", "今日は良い天気ですね。")]
    [InlineData("  今日は良い天気ですね。  ", "今日は良い天気ですね。")]
    [InlineData("no terminator at all", "no terminator at all")]
    public void OneSentence_IsOneChunk(string text, string sentence)
    {
        // The sentence is the one TextSplitter yields (trimmed), as for any
        // other count of sentences.
        var rec = new Recorder();

        List<SentenceAudio> chunks = TextStreaming
            .SynthesizeSentences(text, rec.Encode, rec.Infer, SampleRate)
            .ToList();

        Assert.Single(chunks);
        Assert.Equal(sentence, chunks[0].Text);
        Assert.Equal([sentence], rec.Encoded);
        Assert.Equal(1, rec.Inferences);
    }

    [Theory]
    [InlineData("")]
    [InlineData("   ")]
    [InlineData(" \u3000\t\n")]
    public void NoSentence_IsZeroChunks_AndNoInference(string text)
    {
        // Issue #1089 rule 8: whitespace-only input has no sentence, so no
        // chunk and no G2P or inference; not an error.
        var rec = new Recorder();

        List<SentenceAudio> chunks = TextStreaming
            .SynthesizeSentences(text, rec.Encode, rec.Infer, SampleRate)
            .ToList();

        Assert.Empty(chunks);
        Assert.Empty(rec.Encoded);
        Assert.Equal(0, rec.Inferences);
    }

    [Theory]
    [InlineData("<speak>Hello there. How are you?</speak>")]
    [InlineData("  <speak>Hello there. How are you?</speak> Fine. Good.")]
    [InlineData("<speak><break time=\"200ms\"/>Hello. World.")]
    public void SsmlEnvelope_IsOneChunk_TheWholeInput(string text)
    {
        // Issue #1089 rule 7: an SSML input is one unit, as the non-streaming
        // path synthesizes it; nothing inside or after </speak> is split off.
        var rec = new Recorder();

        List<SentenceAudio> chunks = TextStreaming
            .SynthesizeSentences(text, rec.Encode, rec.Infer, SampleRate)
            .ToList();

        Assert.Single(chunks);
        Assert.Equal(text, chunks[0].Text);
        Assert.Equal([text], rec.Encoded);
        Assert.Equal(1, rec.Inferences);
    }

    public static TheoryData<string, string[]> SplitCases()
    {
        string path = CliRunner.RepoPath("tests/fixtures/text_splitter/contract.json");
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(path));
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
    /// Issue #1089: every split case of the shared text-splitter fixture runs
    /// one inference per sentence, and chunk n has needed exactly n
    /// inferences (the whole input is not synthesized first). The chunks are
    /// exactly <c>expected</c>: none for whitespace-only input, and a single
    /// sentence trimmed like any other.
    /// </summary>
    [Theory]
    [MemberData(nameof(SplitCases))]
    public void EachSplitCase_OneInferencePerSentence_Lazily(string input, string[] expected)
    {
        var rec = new Recorder();

        var chunks = new List<SentenceAudio>();
        foreach (SentenceAudio chunk in TextStreaming.SynthesizeSentences(input, rec.Encode, rec.Infer, SampleRate))
        {
            chunks.Add(chunk);
            Assert.Equal(chunks.Count, rec.Inferences);
        }

        string[] sentences = expected;
        Assert.Equal(sentences.Length, rec.Inferences);
        Assert.Equal(sentences, chunks.Select(c => c.Text).ToArray());
        Assert.Equal(sentences.Order(StringComparer.Ordinal), rec.Encoded.Order(StringComparer.Ordinal));
        if (expected.Length > 1 || (expected.Length == 1 && expected[0] != input))
        {
            Assert.DoesNotContain(input, rec.Encoded);
        }
    }

    [Fact]
    public void ShortSentence_GetsStrategyCSilencePadding()
    {
        var rec = new Recorder();

        List<SentenceAudio> chunks = TextStreaming
            .SynthesizeSentences("はい。今日は本当に良い天気ですね、散歩に行きましょう。", rec.Encode, rec.Infer, SampleRate)
            .ToList();

        Assert.Equal(2, chunks.Count);
        Assert.Equal(ShortTextProcessor.PadSilenceForShortText(new short[1000], SampleRate).Length, chunks[0].Audio.Length);
        Assert.Equal(1000, chunks[1].Audio.Length);
    }
}
