// Issue #1503: PiperSession.SynthesizeText, the non-streaming plain-text entry
// point, synthesizes one sentence at a time and joins them, as Python's
// PiperVoice.synthesize does (docs/spec/streaming-api-contract.toml
// [non_streaming]). For every split case of tests/fixtures/text_splitter/contract.json
// the real model runs len(expected) times, G2P sees the sentences and never
// the joined input, and the audio is, per sentence, the sentence's own audio
// followed by trunc(sentence_silence * sample_rate) zero samples (after the
// last sentence too).
//
// Fixture: test/models/multilingual-test-medium.onnx (in git) +
//          tests/fixtures/audio-corpus/parity/deterministic_phoneme_ids.jsonl.

using System.Text.Json;
using System.Threading;
using PiperPlus.Core.Inference;
using Xunit;

namespace PiperPlus.Core.Tests.Integration;

public class NonStreamingSentenceTests : IClassFixture<StreamingModelFixture>
{
    private const string SplitFixture = "tests/fixtures/text_splitter/contract.json";

    private readonly StreamingModelFixture _fixture;

    public NonStreamingSentenceTests(StreamingModelFixture fixture)
    {
        _fixture = fixture;
    }

    public static TheoryData<string, string[]> SplitCases()
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(FindRepoFile(SplitFixture)));
        var data = new TheoryData<string, string[]>();
        foreach (JsonElement c in doc.RootElement.GetProperty("split_cases").EnumerateArray())
        {
            data.Add(
                c.GetProperty("input").GetString()!,
                c.GetProperty("expected").EnumerateArray().Select(e => e.GetString()!).ToArray());
        }

        return data;
    }

    private static string FindRepoFile(string relative)
    {
        string? dir = AppContext.BaseDirectory;
        while (!string.IsNullOrEmpty(dir))
        {
            string candidate = Path.Join([dir, .. relative.Split('/')]);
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

        throw new FileNotFoundException(relative);
    }

    // Noise 0: every sentence encodes to the same IDs, so each sentence's
    // audio is the same deterministic utterance.
    private SynthesisInput Input() => new(
        PhonemeIds: _fixture.PhonemeIds,
        LanguageId: _fixture.LanguageId,
        NoiseScale: 0f,
        NoiseW: 0f);

    /// <summary>One sentence's audio without any sentence silence.</summary>
    private short[] OneSentence() =>
        new PiperSession(_fixture.Model) { SentenceSilenceSeconds = 0f }.Synthesize(Input());

    private static short[] Expected(short[] sentence, int count, int silenceSamples)
    {
        var expected = new List<short>();
        for (int i = 0; i < count; i++)
        {
            expected.AddRange(sentence);
            expected.AddRange(new short[silenceSamples]);
        }

        return [.. expected];
    }

    [Theory]
    [MemberData(nameof(SplitCases))]
    public void SynthesizeText_SplitCase_OneInferencePerSentence_SilenceAfterEach(string input, string[] expected)
    {
        int inferences = 0;
        var encoded = new List<string>();
        var session = new PiperSession(_fixture.Model)
        {
            InferenceObserver = _ => Interlocked.Increment(ref inferences),
        };

        short[] audio = session.SynthesizeText(input, sentence =>
        {
            lock (encoded)
            {
                encoded.Add(sentence);
            }

            return Input();
        });

        Assert.Equal(expected.Length, Volatile.Read(ref inferences));

        // G2P saw the sentences (possibly in parallel), never the joined input.
        Assert.Equal(expected.Order(StringComparer.Ordinal), encoded.Order(StringComparer.Ordinal));

        // The default sentence silence is 0.2 s, after every sentence.
        Assert.Equal(0.2f, session.SentenceSilenceSeconds);
        int silence = (int)Math.Truncate(0.2 * _fixture.Model.SampleRate);
        Assert.Equal(Expected(OneSentence(), expected.Length, silence), audio);
    }

    [Theory]
    [InlineData(0f, 0)]
    [InlineData(0.05f, 1102)] // trunc(0.05 * 22050) = 1102
    [InlineData(1.001f, 22072)] // trunc(1.001 * 22050) = 22072, as Python int(...)
    public void SynthesizeText_SentenceSilence_FollowsEverySentence(float seconds, int silenceSamples)
    {
        Assert.Equal(22050, _fixture.Model.SampleRate);
        var session = new PiperSession(_fixture.Model) { SentenceSilenceSeconds = seconds };

        short[] audio = session.SynthesizeText("Hello. World! Again?", _ => Input());

        Assert.Equal(Expected(OneSentence(), 3, silenceSamples), audio);
    }

    [Fact]
    public void SynthesizeText_IsTheStreamChunksJoined()
    {
        // The non-streaming audio is SynthesizeStream's chunks, joined.
        const string text = "今日は晴れ。明日は雨。あさっては？";
        var session = new PiperSession(_fixture.Model) { SentenceSilenceSeconds = 0.1f };

        short[] joined = [.. session.SynthesizeStream(text, _ => Input()).SelectMany(c => c.Audio)];
        short[] audio = session.SynthesizeText(text, _ => Input());

        Assert.Equal(joined, audio);
    }

    [Fact]
    public void SynthesizeText_EachSentenceIsNormalizedOnItsOwn()
    {
        // Two different sentences (different IDs, so different peaks): the
        // int16 output is each sentence synthesized alone (normalized by its
        // own peak, as Python's audio_float_to_int16 per inference) plus the
        // silence zeros, not the joined float normalized once.
        long[] ids = _fixture.PhonemeIds;
        SynthesisInput first = Input();
        SynthesisInput second = Input() with { PhonemeIds = [ids[0], .. ids[1..^1].Take(12), ids[^1]] };
        var alone = new PiperSession(_fixture.Model) { SentenceSilenceSeconds = 0f };
        short[] firstAlone = alone.Synthesize(first);
        short[] secondAlone = alone.Synthesize(second);
        Assert.NotEqual(firstAlone, secondAlone);

        var session = new PiperSession(_fixture.Model) { SentenceSilenceSeconds = 0.1f };
        short[] audio = session.SynthesizeText("First one. Second one.", s => s == "First one." ? first : second);

        short[] zeros = new short[2205];
        Assert.Equal([.. firstAlone, .. zeros, .. secondAlone, .. zeros], audio);
    }

    [Fact]
    public void SynthesizeText_Ssml_IsStillOneUnit()
    {
        // SSML is not split into sentences: one segment, one inference.
        int inferences = 0;
        var session = new PiperSession(_fixture.Model)
        {
            InferenceObserver = _ => Interlocked.Increment(ref inferences),
        };

        session.SynthesizeText("<speak>Hello. World!</speak>", _ => Input());

        Assert.Equal(1, Volatile.Read(ref inferences));
    }
}
