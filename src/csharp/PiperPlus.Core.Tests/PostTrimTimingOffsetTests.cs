// docs/spec/phoneme-timing-contract.toml [calculation.post_trim_offset]
// (Issue #1447): the timing of one inference points into the audio the caller
// receives, after the post-trim. The walk pairs the ids the model was fed
// (Strategy A pads included) with its durations, and every entry is shifted
// by (unit_offset_samples - front_trim_samples) / sample_rate * 1000 ms.
//
// Every case of tests/fixtures/phoneme_timing/post_trim_offset_cases.json goes
// through the public entry point (PiperSession.SynthesizeWithDurations, then
// TimingWriter.CalculateTimingFromConfig of its result) on a model that returns
// the case's audio length and durations (PostTrimTimingFixture.ModelBytes).

using Microsoft.ML.OnnxRuntime;
using PiperPlus.Core.Config;
using PiperPlus.Core.Inference;

namespace PiperPlus.Core.Tests;

public sealed class PostTrimTimingOffsetTests
{
    public static TheoryData<string> CaseNames() => new(PostTrimTimingFixture.Cases.Select(c => c.Name));

    [Fact]
    public void Fixture_HasPaddedAndUnpaddedCases()
    {
        Assert.Contains(PostTrimTimingFixture.Cases, c => c.WasPadded && c.FrontTrimSamples > 0);
        Assert.Contains(PostTrimTimingFixture.Cases, c => !c.WasPadded && c.FrontTrimSamples == 0);
        Assert.Contains(PostTrimTimingFixture.Cases, c => c.UnitOffsetSamples > 0);
    }

    /// <summary>
    /// The result carries what the model was fed and the durations of it,
    /// the delivered audio is the trimmed length, and the timing entries
    /// (shifted by the unit's offset, as <c>[concatenation]</c> does) are the
    /// fixture's.
    /// </summary>
    [Theory]
    [MemberData(nameof(CaseNames))]
    public void SynthesizeWithDurations_TimingPointsIntoTheDeliveredAudio(string name)
    {
        PostTrimTimingCase c = PostTrimTimingFixture.Case(name);
        string configPath = Path.Join(Path.GetTempPath(), "piper-post-trim-" + Guid.NewGuid().ToString("N") + ".json");
        File.WriteAllText(configPath, PostTrimTimingFixture.ConfigJson(c));
        try
        {
            PiperConfig config = PiperConfig.LoadFromFile(configPath);
            using var session = new InferenceSession(PostTrimTimingFixture.ModelBytes(c));
            var model = new PiperModel(session, config);
            var piperSession = new PiperSession(model) { SentenceSilenceSeconds = 0f };

            SynthesisResult result = piperSession.SynthesizeWithDurations(new SynthesisInput(c.PhonemeIds));

            Assert.Equal(c.UnitAudioSamples, result.Audio.Length);
            Assert.Equal(c.PhonemeIdsFed, result.PhonemeIdsFed);
            Assert.Equal(c.Durations, result.Durations);
            Assert.Equal(c.FrontTrimSamples, result.FrontTrimSamples);

            List<TimingWriter.PhonemeTimingEntry> entries = TimingWriter.CalculateTimingFromConfig(
                result, config, model.SampleRate, model.HopSize);
            AssertEntries(c, entries, c.UnitOffsetMs);

            // Every entry lies inside the unit's delivered audio.
            double lengthMs = (double)result.Audio.Length / model.SampleRate * 1000.0;
            Assert.All(entries, e => Assert.InRange(e.StartMs, 0f, e.EndMs));
            Assert.All(entries, e => Assert.True(e.EndMs <= lengthMs + 1e-3, $"{e.EndMs} > {lengthMs}"));
        }
        finally
        {
            File.Delete(configPath);
        }
    }

    /// <summary>
    /// Compares <paramref name="entries"/> plus <paramref name="offsetMs"/>
    /// with the case's entries. The entries are float32, so the tolerance is
    /// the fixture's plus one float32 ulp of the expected value.
    /// </summary>
    internal static void AssertEntries(PostTrimTimingCase c, IReadOnlyList<TimingWriter.PhonemeTimingEntry> entries, double offsetMs)
    {
        Assert.Equal(
            c.Entries.Select(e => PostTrimTimingFixture.PhonemeName(e.PhonemeId)),
            entries.Select(e => e.Phoneme));
        for (int i = 0; i < entries.Count; i++)
        {
            PostTrimTimingEntry exp = c.Entries[i];
            TimingWriter.PhonemeTimingEntry got = entries[i];
            AssertMs(exp.StartMs, got.StartMs + offsetMs, $"{c.Name}[{i}] start_ms");
            AssertMs(exp.EndMs, got.EndMs + offsetMs, $"{c.Name}[{i}] end_ms");
            AssertMs(exp.DurationMs, got.DurationMs, $"{c.Name}[{i}] duration_ms");
        }
    }

    private static void AssertMs(double expected, double actual, string label)
    {
        double ulp = MathF.BitIncrement((float)Math.Abs(expected)) - (float)Math.Abs(expected);
        double tolerance = PostTrimTimingFixture.ToleranceMs + ulp;
        Assert.True(
            Math.Abs(expected - actual) <= tolerance,
            $"{label}: expected {expected}, got {actual} (tolerance {tolerance})");
    }
}
