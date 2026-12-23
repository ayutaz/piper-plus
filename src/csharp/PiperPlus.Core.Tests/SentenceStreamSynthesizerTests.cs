// Issue #1126 / #1017: the library streaming API synthesizes one sentence per
// chunk, runs inference once per sentence and never synthesizes the whole
// input first. The synthesize delegate stands in for the ONNX session, so the
// tests count inference calls without a model.

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using PiperPlus.Core.Inference;
using PiperPlus.Core.Phonemize;
using Xunit;

namespace PiperPlus.Core.Tests;

public class SentenceStreamSynthesizerTests
{
    private static string FindFixturePath()
    {
        string here = Path.GetDirectoryName(typeof(SentenceStreamSynthesizerTests).Assembly.Location)!;
        string local = Path.Join(here, "TestData", "text_splitter_contract.json");
        if (File.Exists(local))
        {
            return local;
        }

        var dir = new DirectoryInfo(here);
        while (dir != null)
        {
            string candidate = Path.Join(dir.FullName, "tests", "fixtures", "text_splitter", "contract.json");
            if (File.Exists(candidate))
            {
                return candidate;
            }

            dir = dir.Parent;
        }

        throw new FileNotFoundException("tests/fixtures/text_splitter/contract.json");
    }

    public static TheoryData<string, string[]> SplitCases()
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(FindFixturePath()));
        var data = new TheoryData<string, string[]>();
        foreach (JsonElement c in doc.RootElement.GetProperty("split_cases").EnumerateArray())
        {
            data.Add(
                c.GetProperty("input").GetString()!,
                c.GetProperty("expected").EnumerateArray().Select(e => e.GetString()!).ToArray());
        }

        return data;
    }

    /// <summary>A stand-in for inference: one fake sample per character, counted.</summary>
    private sealed class CountingSynth
    {
        private int _calls;

        public int Calls => _calls;

        public List<string> Seen { get; } = new();

        public short[] Synthesize(string encoded)
        {
            Interlocked.Increment(ref _calls);
            lock (Seen)
            {
                Seen.Add(encoded);
            }

            return new short[encoded.Length];
        }
    }

    [Theory]
    [MemberData(nameof(SplitCases))]
    public void EachSplitCase_OneInferenceAndOneChunkPerSentence(string input, string[] expected)
    {
        var synth = new CountingSynth();

        var chunks = new List<SentenceAudio>();
        foreach (SentenceAudio chunk in SentenceStreamSynthesizer
            .Synthesize(TextSplitter.SplitSentences(input), s => s, synth.Synthesize))
        {
            // Lazy (issue #1089): chunk n has needed exactly n inferences.
            chunks.Add(chunk);
            Assert.Equal(chunks.Count, synth.Calls);
        }

        Assert.Equal(expected.Length, synth.Calls);
        Assert.Equal(expected.Length, chunks.Count);
        Assert.Equal(expected, chunks.Select(c => c.Text).ToArray());
        Assert.Equal(Enumerable.Range(0, expected.Length), chunks.Select(c => c.Index));
        Assert.Equal(expected.Select(s => s.Length), chunks.Select(c => c.Audio.Length));
    }

    [Theory]
    [MemberData(nameof(SplitCases))]
    public async Task EachSplitCase_AsyncOneInferenceAndOneChunkPerSentence(string input, string[] expected)
    {
        var synth = new CountingSynth();

        var chunks = new List<SentenceAudio>();
        await foreach (SentenceAudio chunk in SentenceStreamSynthesizer.SynthesizeAsync(
            TextSplitter.SplitSentences(input), s => s, synth.Synthesize, TestContext.Current.CancellationToken))
        {
            chunks.Add(chunk);
            Assert.Equal(chunks.Count, synth.Calls);
        }

        Assert.Equal(expected.Length, synth.Calls);
        Assert.Equal(expected.Length, chunks.Count);
        Assert.Equal(expected, chunks.Select(c => c.Text).ToArray());
        Assert.Equal(Enumerable.Range(0, expected.Length), chunks.Select(c => c.Index));
    }

    [Fact]
    public void FirstChunk_ComesAfterOneInference_NotTheWholeInput()
    {
        var synth = new CountingSynth();
        string[] sentences = ["One.", "Two.", "Three."];

        using IEnumerator<SentenceAudio> e = SentenceStreamSynthesizer
            .Synthesize(sentences, s => s, synth.Synthesize)
            .GetEnumerator();

        // Nothing runs before the caller asks for the first chunk.
        Assert.Equal(0, synth.Calls);

        Assert.True(e.MoveNext());
        Assert.Equal(1, synth.Calls);
        Assert.Equal("One.", e.Current.Text);

        Assert.True(e.MoveNext());
        Assert.Equal(2, synth.Calls);

        Assert.True(e.MoveNext());
        Assert.False(e.MoveNext());
        Assert.Equal(3, synth.Calls);

        // Only the sentences reached inference, never the joined input.
        Assert.Equal(sentences, synth.Seen);
    }

    [Fact]
    public async Task FirstChunk_Async_ComesAfterOneInference()
    {
        var synth = new CountingSynth();

        await using IAsyncEnumerator<SentenceAudio> e = SentenceStreamSynthesizer
            .SynthesizeAsync(["One.", "Two.", "Three."], s => s, synth.Synthesize, TestContext.Current.CancellationToken)
            .GetAsyncEnumerator(TestContext.Current.CancellationToken);

        Assert.True(await e.MoveNextAsync());
        Assert.Equal(1, synth.Calls);
    }

    [Fact]
    public void EncodeRunsForEverySentence_BeforeTheFirstInference()
    {
        // G2P for every sentence runs up front (in parallel, issue #383);
        // inference stays one sentence per chunk.
        int encoded = 0;
        var synth = new CountingSynth();

        using IEnumerator<SentenceAudio> e = SentenceStreamSynthesizer
            .Synthesize(
                ["A.", "B.", "C."],
                s =>
                {
                    Interlocked.Increment(ref encoded);
                    return s;
                },
                synth.Synthesize)
            .GetEnumerator();

        Assert.True(e.MoveNext());
        Assert.Equal(3, encoded);
        Assert.Equal(1, synth.Calls);
    }

    [Fact]
    public void NoSentences_NoChunksAndNoInference()
    {
        var synth = new CountingSynth();

        List<SentenceAudio> chunks = SentenceStreamSynthesizer
            .Synthesize(TextSplitter.SplitSentences("   "), s => s, synth.Synthesize)
            .ToList();

        Assert.Empty(chunks);
        Assert.Equal(0, synth.Calls);
    }

    [Fact]
    public void InferenceError_PropagatesAndStopsTheStream()
    {
        int calls = 0;
        IEnumerable<SentenceAudio> stream = SentenceStreamSynthesizer.Synthesize(
            ["Ok.", "Bad.", "Never."],
            s => s,
            s =>
            {
                calls++;
                return s == "Bad." ? throw new InvalidOperationException("boom") : new short[1];
            });

        var got = new List<string>();
        var ex = Assert.Throws<InvalidOperationException>(() =>
        {
            foreach (SentenceAudio chunk in stream)
            {
                got.Add(chunk.Text);
            }
        });

        Assert.Equal("boom", ex.Message);
        Assert.Equal(["Ok."], got);
        Assert.Equal(2, calls);
    }

    [Fact]
    public async Task Cancellation_StopsAtTheNextSentenceBoundary()
    {
        using var cts = new CancellationTokenSource();
        var synth = new CountingSynth();

        var got = new List<string>();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
        {
            await foreach (SentenceAudio chunk in SentenceStreamSynthesizer.SynthesizeAsync(
                ["One.", "Two.", "Three."], s => s, synth.Synthesize, cts.Token))
            {
                got.Add(chunk.Text);
                cts.Cancel();
            }
        });

        // The sentence in flight finished; no further sentence was synthesized.
        Assert.Equal(["One."], got);
        Assert.Equal(1, synth.Calls);
    }

    [Fact]
    public void NullArguments_ThrowWhenCalled()
    {
        Assert.Throws<ArgumentNullException>(() =>
            SentenceStreamSynthesizer.Synthesize<string>(null!, s => s, s => []));
        Assert.Throws<ArgumentNullException>(() =>
            SentenceStreamSynthesizer.Synthesize<string>(["A."], null!, s => []));
        Assert.Throws<ArgumentNullException>(() =>
            SentenceStreamSynthesizer.Synthesize<string>(["A."], s => s, null!));
    }
}
