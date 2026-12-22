// Issue #1080: SsmlSynthesizer.Synthesize, the segment loop behind
// PiperSession.SynthesizeText and the CLI's SSML input. Mirrors Python
// PiperVoice._synthesize_ssml_segments: a <break> is
// round(sample_rate * ms / 1000) samples (round half to even), and the
// document ends with round(sentence_silence * sample_rate) samples when
// anything was emitted (docs/spec/ssml-contract.toml).
//
// SynthesisCases_MatchContract reads the synthesis_cases of the shared ssml
// fixture tests/fixtures/ssml/contract.json ([synthesis] in the contract).
// PlainSentenceSilenceCases_MatchContract reads its plain_sentence_silence_cases:
// the silence after plain text is trunc(sentence_silence * sample_rate).

using System.Globalization;
using System.Text.Json;
using PiperPlus.Core.Inference;

namespace PiperPlus.Core.Tests;

public class SsmlSynthesizerTests
{
    private static short[] Marker(short value, int length)
    {
        var audio = new short[length];
        Array.Fill(audio, value);
        return audio;
    }

    [Fact]
    public void Synthesize_BreakOnly_IsBreakThenSentenceSilence()
    {
        int calls = 0;

        short[] audio = SsmlSynthesizer.Synthesize(
            "<speak><break time=\"500ms\"/></speak>",
            22050,
            0.2f,
            (_, _) =>
            {
                calls++;
                return [1];
            });

        Assert.Equal(0, calls);
        Assert.Equal(11025 + 4410, audio.Length);
        Assert.All(audio, s => Assert.Equal(0, s));
    }

    [Theory]
    [InlineData(22050, 10, 220)] // 220.5 -> 220 (half to even)
    [InlineData(22050, 30, 662)] // 661.5 -> 662 (half to even)
    [InlineData(22050, 50, 1102)] // 1102.5 -> 1102 (half to even)
    [InlineData(22050, 500, 11025)]
    [InlineData(16000, 1, 16)]
    [InlineData(22050, 60000, 1323000)]
    public void Synthesize_BreakSamples_RoundHalfToEven(int sampleRate, int breakMs, int expected)
    {
        short[] audio = SsmlSynthesizer.Synthesize(
            $"<speak><break time=\"{breakMs}ms\"/></speak>",
            sampleRate,
            0f,
            (_, _) => throw new InvalidOperationException("no text to synthesize"));

        Assert.Equal(expected, audio.Length);
    }

    [Fact]
    public void Synthesize_TextAndBreaks_AreJoinedInOrder()
    {
        var calls = new List<(string Text, float Rate)>();

        short[] audio = SsmlSynthesizer.Synthesize(
            "<speak>Hello<break time=\"100ms\"/>world</speak>",
            1000,
            0.01f,
            (text, rate) =>
            {
                calls.Add((text, rate));
                return text == "Hello" ? Marker(1, 3) : Marker(2, 4);
            });

        Assert.Equal([("Hello", 1.0f), ("world", 1.0f)], calls);
        short[] expected = [.. Marker(1, 3), .. new short[100], .. Marker(2, 4), .. new short[10]];
        Assert.Equal(expected, audio);
    }

    [Theory]
    [InlineData("x-slow", 1.5f)]
    [InlineData("fast", 0.8f)]
    [InlineData("200%", 0.5f)]
    public void Synthesize_ProsodyRate_IsPassedToTheSegment(string rate, float expected)
    {
        float seen = 0f;

        SsmlSynthesizer.Synthesize(
            $"<speak><prosody rate=\"{rate}\">Hello</prosody></speak>",
            1000,
            0f,
            (_, r) =>
            {
                seen = r;
                return [1];
            });

        Assert.Equal(expected, seen);
    }

    [Fact]
    public void Synthesize_NothingEmitted_HasNoSentenceSilence()
    {
        short[] audio = SsmlSynthesizer.Synthesize(
            "<speak></speak>",
            22050,
            0.2f,
            (_, _) => throw new InvalidOperationException("no text to synthesize"));

        Assert.Empty(audio);
    }

    [Fact]
    public void Synthesize_EmptySegmentAudio_StillGetsSentenceSilence()
    {
        // Python appends the sentence silence when a segment was synthesized,
        // even when the segment produced no samples.
        short[] audio = SsmlSynthesizer.Synthesize("<speak>Hello</speak>", 1000, 0.5f, (_, _) => []);

        Assert.Equal(500, audio.Length);
    }

    [Fact]
    public void Synthesize_OverSizeLimit_ThrowsBeforeAnySynthesis()
    {
        int calls = 0;
        string ssml = "<speak>" + new string('a', 100_000) + "</speak>";

        Assert.Throws<ArgumentException>(() => SsmlSynthesizer.Synthesize(
            ssml,
            22050,
            0.2f,
            (_, _) =>
            {
                calls++;
                return [1];
            }));
        Assert.Equal(0, calls);
    }

    [Fact]
    public void Synthesize_NullArguments_Throw()
    {
        Assert.Throws<ArgumentNullException>(() => SsmlSynthesizer.Synthesize(null!, 22050, 0f, (_, _) => []));
        Assert.Throws<ArgumentNullException>(() => SsmlSynthesizer.Synthesize("<speak>a</speak>", 22050, 0f, null!));
    }

    // ------------------------------------------------------------------
    // synthesis_cases of tests/fixtures/ssml/contract.json (Issue #1080)
    // ------------------------------------------------------------------
    private static readonly JsonElement SsmlFixture = LoadSsmlFixture();

    private static JsonElement LoadSsmlFixture()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null)
        {
            var candidate = Path.Join(dir.FullName, "tests", "fixtures", "ssml", "contract.json");
            if (File.Exists(candidate))
            {
                using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(candidate));
                return doc.RootElement.Clone();
            }

            dir = dir.Parent;
        }

        throw new FileNotFoundException("Could not locate tests/fixtures/ssml/contract.json");
    }

    public static TheoryData<string> SynthesisCaseIds()
    {
        var ids = new TheoryData<string>();
        foreach (JsonElement c in SsmlFixture.GetProperty("synthesis_cases").EnumerateArray())
        {
            ids.Add(c.GetProperty("id").GetString()!);
        }

        return ids;
    }

    [Fact]
    public void SynthesisContract_MatchesFixture()
    {
        JsonElement synthesis = SsmlFixture.GetProperty("synthesis");
        Assert.Equal("library", synthesis.GetProperty("sentence_silence_added_by").GetString());
        Assert.Equal("any_output", synthesis.GetProperty("sentence_silence_when").GetString());
        Assert.False(synthesis.GetProperty("short_text_padding_per_segment").GetBoolean());
        Assert.True(SsmlFixture.GetProperty("synthesis_cases").GetArrayLength() > 0);
    }

    /// <summary>
    /// Run each synthesis case through the production SSML synthesis loop
    /// with a fake model: it records (text, rate) and returns one marker
    /// sample per call (1, 2, ...). The output must be the expected steps:
    /// each speech step is its marker, each silence step that many zeros.
    /// </summary>
    [Theory]
    [MemberData(nameof(SynthesisCaseIds))]
    public void SynthesisCases_MatchContract(string id)
    {
        JsonElement c = SsmlFixture.GetProperty("synthesis_cases").EnumerateArray()
            .Single(e => e.GetProperty("id").GetString() == id);
        var ssml = c.GetProperty("ssml").GetString()!;
        var sampleRate = c.GetProperty("sample_rate").GetInt32();
        var sentenceSilence = (float)c.GetProperty("sentence_silence").GetDouble();

        var calls = new List<(string Text, float Rate)>();
        short[] audio = SsmlSynthesizer.Synthesize(ssml, sampleRate, sentenceSilence, (text, rate) =>
        {
            calls.Add((text, rate));
            return [(short)calls.Count];
        });

        var expectedSpeech = new List<(string Text, double Rate)>();
        var expectedAudio = new List<short>();
        foreach (JsonElement step in c.GetProperty("expected").EnumerateArray())
        {
            if (step.TryGetProperty("speech", out JsonElement speech))
            {
                expectedSpeech.Add((speech.GetString()!, step.GetProperty("rate").GetDouble()));
                expectedAudio.Add((short)expectedSpeech.Count);
            }
            else
            {
                expectedAudio.AddRange(new short[step.GetProperty("silence").GetInt32()]);
            }
        }

        Assert.Equal(expectedSpeech.Select(e => e.Text), calls.Select(e => e.Text));
        for (var i = 0; i < calls.Count; i++)
        {
            Assert.Equal(expectedSpeech[i].Rate, calls[i].Rate, 1e-5);
        }

        Assert.True(
            expectedAudio.SequenceEqual(audio),
            string.Create(
                CultureInfo.InvariantCulture,
                $"[{id}] expected {expectedAudio.Count} samples, got {audio.Length}"));
    }

    public static TheoryData<string> PlainSentenceSilenceCaseIds()
    {
        var ids = new TheoryData<string>();
        foreach (JsonElement c in SsmlFixture.GetProperty("plain_sentence_silence_cases").EnumerateArray())
        {
            ids.Add(c.GetProperty("id").GetString()!);
        }

        return ids;
    }

    /// <summary>
    /// The sentence silence that <see cref="PiperSession.Synthesize"/> and
    /// <see cref="PiperSession.SynthesizeWithDurations"/> append after plain
    /// text (<see cref="PiperSession.AppendSentenceSilence"/>): exactly
    /// <c>silence_samples</c> zeros after the audio. The seconds go in as the
    /// float the session and the CLI hold.
    /// </summary>
    [Theory]
    [MemberData(nameof(PlainSentenceSilenceCaseIds))]
    public void PlainSentenceSilenceCases_MatchContract(string id)
    {
        Assert.Equal(
            "trunc(sentence_silence * sample_rate)",
            SsmlFixture.GetProperty("synthesis").GetProperty("plain_sentence_silence_samples").GetString());
        JsonElement c = SsmlFixture.GetProperty("plain_sentence_silence_cases").EnumerateArray()
            .Single(e => e.GetProperty("id").GetString() == id);
        var sampleRate = c.GetProperty("sample_rate").GetInt32();
        var seconds = (float)c.GetProperty("sentence_silence").GetDouble();
        var expected = c.GetProperty("silence_samples").GetInt32();
        short[] speech = [7, 7, 7];

        short[] audio = PiperSession.AppendSentenceSilence(speech, seconds, sampleRate);

        Assert.Equal(speech, audio[..speech.Length]);
        Assert.Equal(expected, audio.Length - speech.Length);
        Assert.All(audio[speech.Length..], sample => Assert.Equal(0, sample));
    }
}
