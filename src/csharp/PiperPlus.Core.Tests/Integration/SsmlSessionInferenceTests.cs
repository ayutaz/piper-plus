// Issue #1080: PiperSession.SynthesizeText reads an SSML document segment by
// segment with the real model, as Go Voice.Synthesize, Rust
// PiperVoice::synthesize_with_params and Python
// PiperVoice._synthesize_ssml_segments do. Plain text is one Synthesize call
// per sentence (Issue #1503, NonStreamingSentenceTests).
//
// Fixture: test/models/multilingual-test-medium.onnx (in git) +
//          tests/fixtures/audio-corpus/parity/deterministic_phoneme_ids.jsonl.

using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using PiperPlus.Core.Config;
using PiperPlus.Core.Inference;
using Xunit;

namespace PiperPlus.Core.Tests.Integration;

public sealed class SsmlSessionInferenceTests : IDisposable
{
    private readonly PiperModel _model;
    private readonly PiperSession _session;
    private readonly long[] _ids;
    private readonly int _languageId;

    public SsmlSessionInferenceTests()
    {
        string modelPath = FindRepoFile("test", "models", "multilingual-test-medium.onnx");
        PiperConfig config = PiperConfig.LoadFromFile(modelPath + ".json");
        _model = new PiperModel(new InferenceSession(modelPath, new SessionOptions()), config);
        _session = new PiperSession(_model);
        _ids = LoadParityIds(out _languageId);
    }

    public void Dispose() => _model.Dispose();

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

    // Noise 0: the model output is deterministic, so audio can be compared.
    private SynthesisInput Input(float lengthScale) => new(
        PhonemeIds: _ids,
        LanguageId: _languageId,
        NoiseScale: 0f,
        LengthScale: lengthScale,
        NoiseW: 0f);

    // One segment: Synthesize without the sentence silence, the int16 path
    // that normalises the whole model output before it trims (#1084).
    private short[] Segment(float lengthScale) =>
        new PiperSession(_model) { SentenceSilenceSeconds = 0f }.Synthesize(Input(lengthScale));

    private int Samples(double seconds) =>
        (int)Math.Round(_model.SampleRate * seconds, MidpointRounding.ToEven);

    [Fact]
    public void SynthesizeText_PlainText_IsSynthesizeOfTheEncodedText()
    {
        var encoded = new List<string>();

        short[] audio = _session.SynthesizeText("uno dos", text =>
        {
            encoded.Add(text);
            return Input(1.0f);
        });

        Assert.Equal(["uno dos"], encoded);
        Assert.Equal(_session.Synthesize(Input(1.0f)), audio);
    }

    [Fact]
    public void SynthesizeText_ProsodyRate_MultipliesTheLengthScale()
    {
        var encoded = new List<string>();

        short[] audio = _session.SynthesizeText(
            "<speak><prosody rate=\"x-slow\">uno</prosody></speak>",
            text =>
            {
                encoded.Add(text);
                return Input(0.9f);
            });

        Assert.Equal(["uno"], encoded);
        short[] expected = [.. Segment(0.9f * 1.5f), .. new short[Samples(0.2)]];
        Assert.Equal(expected, audio);
        Assert.NotEqual(Segment(0.9f).Length + Samples(0.2), audio.Length);
    }

    [Fact]
    public void SynthesizeText_ProsodyRate_MultipliesTheConfigLengthScale_WhenUnset()
    {
        // #1071 x #1080: an encode that leaves LengthScale unset takes the
        // config.json inference value, and the segment's rate multiplies
        // that value (null * rate must not drop the rate).
        string modelPath = FindRepoFile("test", "models", "multilingual-test-medium.onnx");
        PiperConfig config = PiperConfig.LoadFromFile(modelPath + ".json");
        config.Inference.LengthScale = 0.8f;
        using var model = new PiperModel(new InferenceSession(modelPath, new SessionOptions()), config);
        var session = new PiperSession(model);

        short[] audio = session.SynthesizeText(
            "<speak><prosody rate=\"x-slow\">uno</prosody></speak>",
            _ => Input(0.9f) with { LengthScale = null });

        short[] expected =
        [
            .. PiperSession.ConvertToInt16(session.SynthesizeToFloat(Input(0.8f * 1.5f))),
            .. new short[(int)Math.Round(model.SampleRate * 0.2, MidpointRounding.ToEven)],
        ];
        Assert.Equal(expected, audio);
    }

    [Fact]
    public void SynthesizeText_Break_InsertsSilenceBetweenSegments()
    {
        var encoded = new List<string>();

        short[] audio = _session.SynthesizeText(
            "<speak>uno<break time=\"500ms\"/>dos</speak>",
            text =>
            {
                encoded.Add(text);
                return Input(1.0f);
            });

        Assert.Equal(["uno", "dos"], encoded);
        short[] segment = Segment(1.0f);
        short[] expected = [.. segment, .. new short[Samples(0.5)], .. segment, .. new short[Samples(0.2)]];
        Assert.Equal(expected, audio);
    }

    [Fact]
    public void SynthesizeText_SentenceSilenceZero_HasNoTrailingSilence()
    {
        _session.SentenceSilenceSeconds = 0f;

        short[] audio = _session.SynthesizeText(
            "<speak>uno<break time=\"10ms\"/></speak>",
            _ => Input(1.0f));

        // 22050 * 10 / 1000 = 220.5 -> 220 (Python's round, half to even).
        short[] expected = [.. Segment(1.0f), .. new short[220]];
        Assert.Equal(expected, audio);
    }

    [Fact]
    public void SynthesizeText_SsmlOverSizeLimit_ThrowsArgumentException()
    {
        int calls = 0;
        string ssml = "<speak>" + new string('a', 100_000) + "</speak>";

        Assert.Throws<ArgumentException>(() => _session.SynthesizeText(ssml, _ =>
        {
            calls++;
            return Input(1.0f);
        }));
        Assert.Equal(0, calls);
    }

    [Fact]
    public void SynthesizeText_ControlCharacters_AreStrippedBeforeSsmlDetection()
    {
        // docs/spec/input-sanitize-contract.toml: control characters go before
        // the SSML check, so "\u0007<speak>" is SSML, as in Go and Python.
        var encoded = new List<string>();

        _session.SynthesizeText("\u0007<speak>u\u0001no</speak>", text =>
        {
            encoded.Add(text);
            return Input(1.0f);
        });

        Assert.Equal(["uno"], encoded);
    }

    [Fact]
    public void SynthesizeText_NullArguments_Throw()
    {
        Assert.Throws<ArgumentNullException>(() => _session.SynthesizeText(null!, _ => Input(1.0f)));
        Assert.Throws<ArgumentNullException>(() => _session.SynthesizeText("uno", null!));
    }

    /// <summary>
    /// plain_sentence_silence_cases of tests/fixtures/ssml/contract.json at
    /// this model's sample rate, through <see cref="PiperSession.Synthesize"/>:
    /// the audio is the model's audio and then exactly
    /// <c>silence_samples</c> zeros (trunc, binary64; Issue #1080).
    /// </summary>
    [Fact]
    public void Synthesize_PlainSentenceSilence_MatchesContract()
    {
        string fixturePath = FindRepoFile("tests", "fixtures", "ssml", "contract.json");
        using JsonDocument fixture = JsonDocument.Parse(File.ReadAllText(fixturePath));
        short[] speech = Segment(1.0f);
        var checkedCases = 0;
        foreach (JsonElement c in fixture.RootElement.GetProperty("plain_sentence_silence_cases").EnumerateArray())
        {
            if (c.GetProperty("sample_rate").GetInt32() != _model.SampleRate)
            {
                continue;
            }

            _session.SentenceSilenceSeconds = (float)c.GetProperty("sentence_silence").GetDouble();
            short[] audio = _session.Synthesize(Input(1.0f));

            Assert.Equal(speech, audio[..speech.Length]);
            Assert.True(
                c.GetProperty("silence_samples").GetInt32() == audio.Length - speech.Length,
                $"[{c.GetProperty("id").GetString()}] silence {audio.Length - speech.Length}");
            checkedCases++;
        }

        Assert.True(checkedCases > 0, "no plain_sentence_silence_cases at the model's sample rate");
    }

    private static string EnvelopeCaseText(string id)
    {
        string fixturePath = FindRepoFile("tests", "fixtures", "ssml", "contract.json");
        using JsonDocument fixture = JsonDocument.Parse(File.ReadAllText(fixturePath));
        return fixture.RootElement.GetProperty("envelope_cases").EnumerateArray()
            .Single(c => c.GetProperty("id").GetString() == id)
            .GetProperty("text").GetString()!;
    }

    /// <summary>
    /// envelope_cases <c>leading_info_separator</c> (<c>U+001C&lt;speak&gt;A. B.&lt;/speak&gt;</c>)
    /// through the library's sentence streaming: the control character is
    /// removed before sentence splitting (input-sanitize contract), so the
    /// SSML document is one chunk, encoded once. It used to be split into two
    /// sentences because only the per-sentence G2P removed it (Issue #1080).
    /// </summary>
    [Fact]
    public void SynthesizeStream_LeadingInfoSeparator_IsOneChunk()
    {
        string text = EnvelopeCaseText("leading_info_separator");
        Assert.StartsWith("\u001c<speak>", text, StringComparison.Ordinal);
        var encoded = new List<string>();

        List<SentenceAudio> chunks = _session.SynthesizeStream(text, sentence =>
        {
            encoded.Add(sentence);
            return Input(1.0f);
        }).ToList();

        Assert.Single(chunks);
        Assert.Equal(["<speak>A. B.</speak>"], encoded);
    }

    [Fact]
    public async Task SynthesizeStreamAsync_LeadingInfoSeparator_IsOneChunk()
    {
        string text = EnvelopeCaseText("leading_info_separator");
        var encoded = new List<string>();
        var chunks = new List<SentenceAudio>();

        await foreach (SentenceAudio chunk in _session.SynthesizeStreamAsync(text, sentence =>
        {
            lock (encoded)
            {
                encoded.Add(sentence);
            }

            return Input(1.0f);
        }, TestContext.Current.CancellationToken))
        {
            chunks.Add(chunk);
        }

        Assert.Single(chunks);
        Assert.Equal(["<speak>A. B.</speak>"], encoded);
    }
}
