using System.Text.Json;
using PiperPlus.Core.Inference;

namespace PiperPlus.Core.Tests;

/// <summary>
/// Shared RMS silence-trim cases (Strategy A fallback without durations,
/// issue #1084). Loads <c>tests/fixtures/short_text/rms_trim_cases.json</c>,
/// which is generated from <c>_trim_silence</c> in
/// <c>src/python_run/piper_plus/voice.py</c>.
/// </summary>
/// <remarks>
/// The fixture audio is peak-normalised int16. The float entry point is fed
/// <c>value * 0.01f / 32767f</c>: the peak stays at or below 0.01, so
/// <see cref="PiperSession.ConvertToInt16"/> scales by 32767 / 0.01 and the
/// int16 values it judges come back to (almost exactly) the fixture values.
/// </remarks>
public sealed class RmsTrimFixtureTests
{
    private static readonly JsonElement Fixture = LoadFixture();

    private static JsonElement LoadFixture()
    {
        // Walk up from the test bin directory until we find tests/fixtures.
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null)
        {
            string candidate = Path.Join(
                dir.FullName, "tests", "fixtures", "short_text", "rms_trim_cases.json");
            if (File.Exists(candidate))
            {
                return JsonDocument.Parse(File.ReadAllText(candidate)).RootElement.Clone();
            }

            dir = dir.Parent;
        }

        throw new FileNotFoundException(
            "Could not locate tests/fixtures/short_text/rms_trim_cases.json");
    }

    public static TheoryData<string> CaseNames()
    {
        var data = new TheoryData<string>();
        foreach (JsonElement c in Fixture.GetProperty("cases").EnumerateArray())
        {
            data.Add(c.GetProperty("name").GetString()!);
        }

        return data;
    }

    private static (short[] Pcm, int Start, int End) LoadCase(string name)
    {
        foreach (JsonElement c in Fixture.GetProperty("cases").EnumerateArray())
        {
            if (c.GetProperty("name").GetString() != name)
            {
                continue;
            }

            var pcm = new List<short>();
            foreach (JsonElement run in c.GetProperty("runs").EnumerateArray())
            {
                int count = run[0].GetInt32();
                short value = run[1].GetInt16();
                for (int i = 0; i < count; i++)
                {
                    pcm.Add(value);
                }
            }

            Assert.Equal(c.GetProperty("length").GetInt32(), pcm.Count);
            return (
                pcm.ToArray(),
                c.GetProperty("expected_start").GetInt32(),
                c.GetProperty("expected_end").GetInt32());
        }

        throw new KeyNotFoundException($"rms_trim_cases has no case named {name}");
    }

    private static float[] ToFloatInput(short[] pcm)
    {
        var audio = new float[pcm.Length];
        for (int i = 0; i < pcm.Length; i++)
        {
            audio[i] = pcm[i] * 0.01f / 32767f;
        }

        return audio;
    }

    [Fact]
    public void Fixture_ParametersMatchCSharpConstants()
    {
        Assert.Equal(ShortTextProcessor.TrimThresholdRms, Fixture.GetProperty("threshold_rms").GetSingle());
        Assert.Equal(ShortTextProcessor.TrimWindowSize, Fixture.GetProperty("window_size").GetInt32());
        Assert.Equal(ShortTextProcessor.TrimMinSamples, Fixture.GetProperty("min_samples").GetInt32());
        Assert.Equal(32768, Fixture.GetProperty("int16_divisor").GetInt32());
        Assert.Equal("non_overlapping_drop_remainder", Fixture.GetProperty("rms_window").GetString());
    }

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void TrimSilence_FloatEntry_MatchesFixture(string name)
    {
        var (pcm, start, end) = LoadCase(name);
        float[] audio = ToFloatInput(pcm);

        float[] trimmed = ShortTextProcessor.TrimSilence(audio);

        Assert.Equal(audio[start..end], trimmed);
    }

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void FindRmsTrimRange_Int16_MatchesFixture(string name)
    {
        var (pcm, start, end) = LoadCase(name);

        (int actualStart, int actualEnd) = ShortTextProcessor.FindRmsTrimRange(pcm);

        Assert.Equal((start, end), (actualStart, actualEnd));
    }

    // Production entry: RunInferenceCore hands raw model output to
    // ApplyPostTrim; padded input without durations takes the RMS path.
    [Theory]
    [MemberData(nameof(CaseNames))]
    public void ApplyPostTrim_PaddedWithoutDurations_MatchesFixture(string name)
    {
        var (pcm, start, end) = LoadCase(name);
        float[] audio = ToFloatInput(pcm);

        float[] trimmed = ShortTextProcessor.ApplyPostTrim(
            audio,
            paddedDurations: null,
            wasPadded: true,
            frontPad: 3,
            backPad: 3,
            hopSize: ShortTextProcessor.DefaultHopSize);

        Assert.Equal(audio[start..end], trimmed);
    }

    [Fact]
    public void ApplyPostTrim_NotPaddedWithoutDurations_ReturnsInput()
    {
        var (pcm, _, _) = LoadCase("leading_and_trailing_silence");
        float[] audio = ToFloatInput(pcm);

        float[] result = ShortTextProcessor.ApplyPostTrim(
            audio, paddedDurations: null, wasPadded: false, frontPad: 0, backPad: 0,
            hopSize: ShortTextProcessor.DefaultHopSize);

        Assert.Same(audio, result);
    }

    [Fact]
    public void ApplyPostTrim_PaddedWithDurations_UsesDurationTrim()
    {
        int hop = ShortTextProcessor.DefaultHopSize;
        float[] durations = [2f, 1f, 3f, 4f, 1f, 2f];
        var audio = new float[20 * hop];
        for (int i = 0; i < audio.Length; i++)
        {
            audio[i] = i;
        }

        float[] expected = ShortTextProcessor.TrimPaddingByDurations(
            audio, durations, frontPad: 1, backPad: 1, hop);
        float[] actual = ShortTextProcessor.ApplyPostTrim(
            audio, durations, wasPadded: true, frontPad: 1, backPad: 1, hop);

        Assert.True(expected.Length < audio.Length, "duration trim must cut something");
        Assert.Equal(expected, actual);
    }

    [Fact]
    public void ApplyPostTrim_NotPaddedWithDurations_UsesEosTrim()
    {
        int hop = ShortTextProcessor.DefaultHopSize;
        float[] durations = [2f, 1f, 3f, 4f, 1f, 2f];
        var audio = new float[20 * hop];
        for (int i = 0; i < audio.Length; i++)
        {
            audio[i] = i;
        }

        float[] expected = ShortTextProcessor.TrimEosRegion(audio, durations, hop);
        float[] actual = ShortTextProcessor.ApplyPostTrim(
            audio, durations, wasPadded: false, frontPad: 0, backPad: 0, hop);

        Assert.True(expected.Length < audio.Length, "EOS trim must cut something");
        Assert.Equal(expected, actual);
    }
}
