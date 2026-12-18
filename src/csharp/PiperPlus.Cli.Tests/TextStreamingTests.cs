// Issue #1017: with --streaming and several sentences, the CLI synthesized the
// whole input once, threw that audio away and then synthesized each sentence.
// TextStreaming is the sentence loop --streaming runs; the delegates stand in
// for the G2P and the ONNX session, so the tests count the calls.

using System.Collections.Generic;
using System.Linq;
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
    [InlineData("今日は良い天気ですね。")]
    [InlineData("  今日は良い天気ですね。  ")]
    [InlineData("no terminator at all")]
    [InlineData("   ")]
    public void OneOrNoSentence_TheWholeInputIsTheOneSentence(string text)
    {
        // Byte-identical to the non-streaming path: the text is encoded as
        // given (untrimmed), exactly as the whole-input synthesis did.
        var rec = new Recorder();

        List<SentenceAudio> chunks = TextStreaming
            .SynthesizeSentences(text, rec.Encode, rec.Infer, SampleRate)
            .ToList();

        Assert.Single(chunks);
        Assert.Equal(text, chunks[0].Text);
        Assert.Equal([text], rec.Encoded);
        Assert.Equal(1, rec.Inferences);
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
