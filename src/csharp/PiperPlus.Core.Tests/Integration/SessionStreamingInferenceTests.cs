// Issue #1126: PiperSession.SynthesizeStream / SynthesizeStreamAsync split the
// text with TextSplitter and run the real model once per sentence. Each chunk
// equals Synthesize() of that sentence's input, sentence silence included.
//
// Fixture: test/models/multilingual-test-medium.onnx (in git) +
//          tests/fixtures/audio-corpus/parity/deterministic_phoneme_ids.jsonl.

using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using PiperPlus.Core.Config;
using PiperPlus.Core.Inference;
using Xunit;

namespace PiperPlus.Core.Tests.Integration;

public class SessionStreamingInferenceTests
{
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

    private static long[] LoadParityIds(out int languageId)
    {
        string path = FindRepoFile(
            "tests", "fixtures", "audio-corpus", "parity", "deterministic_phoneme_ids.jsonl");
        string line = File.ReadLines(path).First(l => !string.IsNullOrWhiteSpace(l));
        using JsonDocument doc = JsonDocument.Parse(line);
        languageId = doc.RootElement.GetProperty("language_id").GetInt32();
        return doc.RootElement.GetProperty("phoneme_ids")
            .EnumerateArray().Select(e => e.GetInt64()).ToArray();
    }

    [Fact]
    public async Task SynthesizeStream_OneChunkPerSentence_EqualToSynthesize()
    {
        string modelPath = FindRepoFile("test", "models", "multilingual-test-medium.onnx");
        PiperConfig config = PiperConfig.LoadFromFile(modelPath + ".json");
        using var model = new PiperModel(new InferenceSession(modelPath, new SessionOptions()), config);
        var session = new PiperSession(model);

        long[] ids = LoadParityIds(out int languageId);

        // Each sentence gets a different length scale, so a chunk that came
        // from the wrong sentence (or from the joined text) would differ.
        var scales = new Dictionary<string, float> { ["One."] = 0.9f, ["Two."] = 1.0f, ["Three."] = 1.1f };
        var encoded = new List<string>();
        SynthesisInput Encode(string sentence)
        {
            lock (encoded)
            {
                encoded.Add(sentence);
            }

            return new SynthesisInput(
                PhonemeIds: ids,
                LanguageId: languageId,
                NoiseScale: 0f,
                LengthScale: scales[sentence],
                NoiseW: 0f);
        }

        List<SentenceAudio> chunks = session.SynthesizeStream("One. Two. Three.", Encode).ToList();

        Assert.Equal(["One.", "Two.", "Three."], chunks.Select(c => c.Text));
        Assert.Equal([0, 1, 2], chunks.Select(c => c.Index));
        Assert.Equal(["One.", "Three.", "Two."], encoded.Order());
        foreach (SentenceAudio chunk in chunks)
        {
            Assert.Equal(session.Synthesize(Encode(chunk.Text)), chunk.Audio);
        }

        var asyncChunks = new List<SentenceAudio>();
        await foreach (SentenceAudio chunk in session.SynthesizeStreamAsync(
            "One. Two. Three.", Encode, TestContext.Current.CancellationToken))
        {
            asyncChunks.Add(chunk);
        }

        Assert.Equal(chunks.Select(c => c.Text), asyncChunks.Select(c => c.Text));
        for (int i = 0; i < chunks.Count; i++)
        {
            Assert.Equal(chunks[i].Audio, asyncChunks[i].Audio);
        }
    }
}
