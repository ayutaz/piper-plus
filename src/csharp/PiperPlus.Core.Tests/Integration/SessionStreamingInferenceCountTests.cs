// Issue #1089 (after #1017 / #1126): PiperSession.SynthesizeStream and
// SynthesizeStreamAsync, the public streaming entry points, run the real model
// once per sentence of tests/fixtures/text_splitter/contract.json split_cases
// and never synthesize the whole input first. InferenceObserver counts the
// ONNX runs.
//
// Fixture: test/models/multilingual-test-medium.onnx (in git) +
//          tests/fixtures/audio-corpus/parity/deterministic_phoneme_ids.jsonl.

using System.Text.Json;
using System.Threading;
using Microsoft.ML.OnnxRuntime;
using PiperPlus.Core.Config;
using PiperPlus.Core.Inference;
using Xunit;

namespace PiperPlus.Core.Tests.Integration;

/// <summary>The test model, loaded once for every case.</summary>
public sealed class StreamingModelFixture : IDisposable
{
    public StreamingModelFixture()
    {
        string modelPath = FindRepoFile("test", "models", "multilingual-test-medium.onnx");
        PiperConfig config = PiperConfig.LoadFromFile(modelPath + ".json");
        Model = new PiperModel(new InferenceSession(modelPath, new SessionOptions()), config);

        string idsPath = FindRepoFile(
            "tests", "fixtures", "audio-corpus", "parity", "deterministic_phoneme_ids.jsonl");
        string line = File.ReadLines(idsPath).First(l => !string.IsNullOrWhiteSpace(l));
        using JsonDocument doc = JsonDocument.Parse(line);
        LanguageId = doc.RootElement.GetProperty("language_id").GetInt32();
        PhonemeIds = doc.RootElement.GetProperty("phoneme_ids")
            .EnumerateArray().Select(e => e.GetInt64()).ToArray();
    }

    public PiperModel Model { get; }

    public long[] PhonemeIds { get; }

    public int LanguageId { get; }

    public void Dispose() => Model.Dispose();

    private static string FindRepoFile(params string[] segments)
    {
        string? dir = AppContext.BaseDirectory;
        while (!string.IsNullOrEmpty(dir))
        {
            string candidate = Path.Join([dir, .. segments]);
            if (File.Exists(candidate))
            {
                return candidate;
            }

            string? parent = Directory.GetParent(dir)?.FullName;
            if (parent == dir)
            {
                break;
            }

            dir = parent;
        }

        throw new FileNotFoundException(string.Join('/', segments));
    }
}

public class SessionStreamingInferenceCountTests : IClassFixture<StreamingModelFixture>
{
    private readonly StreamingModelFixture _fixture;

    public SessionStreamingInferenceCountTests(StreamingModelFixture fixture)
    {
        _fixture = fixture;
    }

    /// <summary>
    /// A session over the shared model whose every ONNX run is counted, and an
    /// encoder that records the text G2P was asked for.
    /// </summary>
    private (PiperSession Session, Func<int> Inferences, List<string> Encoded, Func<string, SynthesisInput> Encode) Counted()
    {
        int inferences = 0;
        var session = new PiperSession(_fixture.Model)
        {
            InferenceObserver = _ => Interlocked.Increment(ref inferences),
        };
        var encoded = new List<string>();
        SynthesisInput Encode(string sentence)
        {
            lock (encoded)
            {
                encoded.Add(sentence);
            }

            return new SynthesisInput(
                PhonemeIds: _fixture.PhonemeIds,
                LanguageId: _fixture.LanguageId,
                NoiseScale: 0f,
                NoiseW: 0f);
        }

        return (session, () => Volatile.Read(ref inferences), encoded, Encode);
    }

    [Theory]
    [MemberData(nameof(SentenceStreamSynthesizerTests.SplitCases), MemberType = typeof(SentenceStreamSynthesizerTests))]
    public void SynthesizeStream_SplitCase_OneInferencePerSentence_FirstChunkAfterOne(string input, string[] expected)
    {
        (PiperSession session, Func<int> inferences, List<string> encoded, Func<string, SynthesisInput> encode) = Counted();

        using IEnumerator<SentenceAudio> e = session.SynthesizeStream(input, encode).GetEnumerator();
        var chunks = new List<SentenceAudio>();
        while (e.MoveNext())
        {
            // Inference runs only as the caller advances: chunk n needs n runs.
            chunks.Add(e.Current);
            Assert.Equal(chunks.Count, inferences());
        }

        Assert.Equal(expected.Length, inferences());
        Assert.Equal(expected.Length, chunks.Count);
        Assert.Equal(expected, chunks.Select(c => c.Text).ToArray());
        Assert.All(chunks, c => Assert.NotEmpty(c.Audio));

        // G2P saw the sentences, never the joined input.
        Assert.Equal(expected.Order(StringComparer.Ordinal), encoded.Order(StringComparer.Ordinal));
    }

    [Theory]
    [MemberData(nameof(SentenceStreamSynthesizerTests.SplitCases), MemberType = typeof(SentenceStreamSynthesizerTests))]
    public async Task SynthesizeStreamAsync_SplitCase_OneInferencePerSentence_FirstChunkAfterOne(string input, string[] expected)
    {
        (PiperSession session, Func<int> inferences, List<string> encoded, Func<string, SynthesisInput> encode) = Counted();

        var chunks = new List<SentenceAudio>();
        await foreach (SentenceAudio chunk in session.SynthesizeStreamAsync(
            input, encode, TestContext.Current.CancellationToken))
        {
            chunks.Add(chunk);
            Assert.Equal(chunks.Count, inferences());
        }

        Assert.Equal(expected.Length, inferences());
        Assert.Equal(expected.Length, chunks.Count);
        Assert.Equal(expected, chunks.Select(c => c.Text).ToArray());
        Assert.Equal(expected.Order(StringComparer.Ordinal), encoded.Order(StringComparer.Ordinal));
    }
}
