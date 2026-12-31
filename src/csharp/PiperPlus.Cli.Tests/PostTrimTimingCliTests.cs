// docs/spec/phoneme-timing-contract.toml [calculation.post_trim_offset]
// (Issue #1447) through the built CLI: a JSONL phoneme_ids line with
// --output-timing, on a model that returns the case's audio length and
// durations (tests/fixtures/phoneme_timing/post_trim_offset_cases.json).
//
// A phoneme_ids line is one unit with nothing emitted before it (no earlier
// sentence, no Strategy C pad), so the file's entries are the case's entries
// minus the case's unit offset. The cases whose offset is the Strategy C pad
// also go through TextStreaming.SynthesizeJoined (the --text sentence loop),
// whose offset then adds to the unit's own shift.

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using PiperPlus.Core.Config;
using PiperPlus.Core.Inference;
using PiperPlus.Core.Tests;
using Xunit;

namespace PiperPlus.Cli.Tests;

public sealed class PostTrimTimingCliTests
{
    /// <summary>The timing file rounds to 3 decimals (<c>[output_formats.json_pretty]</c>).</summary>
    private const double JsonRoundingMs = 0.0005;

    public static TheoryData<string> CaseNames() => new(PostTrimTimingFixture.Cases.Select(c => c.Name));

    /// <summary>The cases whose unit offset is exactly one Strategy C pad (300 ms).</summary>
    public static TheoryData<string> StrategyCCaseNames() => new(PostTrimTimingFixture.Cases
        .Where(c => c.UnitOffsetSamples == (long)c.SampleRate * ShortTextProcessor.SilencePadMs / 1000)
        .Select(c => c.Name));

    /// <summary>
    /// A short --text input of one sentence: the Strategy C pad before the
    /// sentence plus the unit's front-trim shift put every entry where the
    /// fixture has it, inside the sentence's audio in the joined output.
    /// </summary>
    [Theory]
    [MemberData(nameof(StrategyCCaseNames))]
    public void ShortText_StrategyCPadAndFrontTrim_Compose(string name)
    {
        PostTrimTimingCase c = PostTrimTimingFixture.Case(name);
        Assert.True(TextStreaming.IsShortText("はい。"));
        string configPath = Path.Join(Path.GetTempPath(), "piper-post-trim-text-" + Guid.NewGuid().ToString("N") + ".json");
        File.WriteAllText(configPath, PostTrimTimingFixture.ConfigJson(c));
        try
        {
            PiperConfig config = PiperConfig.LoadFromFile(configPath);
            using var session = new InferenceSession(PostTrimTimingFixture.ModelBytes(c));
            var model = new PiperModel(session, config);
            var piperSession = new PiperSession(model) { SentenceSilenceSeconds = 0f };
            var timing = new List<TimingWriter.PhonemeTimingEntry>();

            short[] audio = TextStreaming.SynthesizeJoined(
                "はい。",
                _ => (c.PhonemeIds, null),
                (ids, prosody, sink) =>
                {
                    // As Program.SynthesizeWithPhonemeSilence without --phoneme-silence.
                    SynthesisResult r = piperSession.SynthesizeWithDurations(new SynthesisInput(ids));
                    sink?.Invoke(TimingWriter.CalculateTimingFromConfig(r, config, model.SampleRate, model.HopSize));
                    return r.Audio;
                },
                model.SampleRate,
                sentenceSilence: 0f,
                timing);

            Assert.Equal((2 * c.UnitOffsetSamples) + c.UnitAudioSamples, audio.Length);
            Assert.Equal(
                c.Entries.Select(e => PostTrimTimingFixture.PhonemeName(e.PhonemeId)),
                timing.Select(e => e.Phoneme));
            for (int i = 0; i < timing.Count; i++)
            {
                PostTrimTimingEntry exp = c.Entries[i];
                AssertMs(exp.StartMs, timing[i].StartMs, $"{name}[{i}] start_ms", Ulp(exp.StartMs));
                AssertMs(exp.EndMs, timing[i].EndMs, $"{name}[{i}] end_ms", Ulp(exp.EndMs));
                AssertMs(exp.DurationMs, timing[i].DurationMs, $"{name}[{i}] duration_ms", Ulp(exp.DurationMs));
            }
        }
        finally
        {
            File.Delete(configPath);
        }
    }

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void JsonlPhonemeIds_TimingFilePointsIntoTheWrittenAudio(string name)
    {
        PostTrimTimingCase c = PostTrimTimingFixture.Case(name);
        string root = Path.Join(Path.GetTempPath(), "piper-post-trim-cli-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            string modelPath = Path.Join(root, "model.onnx");
            File.WriteAllBytes(modelPath, PostTrimTimingFixture.ModelBytes(c));
            File.WriteAllText(modelPath + ".json", PostTrimTimingFixture.ConfigJson(c));
            string outDir = Path.Join(root, "out");
            Directory.CreateDirectory(outDir);
            string timingPath = Path.Join(root, "timing.json");

            string line = "{\"phoneme_ids\": [" + string.Join(", ", c.PhonemeIds) + "]}";
            (int exit, string stderr) = CliRunner.Run(
                [line],
                "--model", modelPath, "--config", modelPath + ".json", "--json-input",
                "--output-dir", outDir, "--sentence-silence", "0",
                "--output-timing", timingPath, "--timing-format", "json");

            Assert.True(exit == 0, $"CLI exited {exit}: {stderr}");
            Assert.Equal(c.UnitAudioSamples, WavSamples(Path.Join(outDir, "0.wav")));

            // One file per stdin line (Program.TimingPathForUtterance).
            using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(Program.TimingPathForUtterance(timingPath, 1)!));
            List<JsonElement> got = [.. doc.RootElement.GetProperty("phonemes").EnumerateArray()];
            Assert.Equal(
                c.Entries.Select(e => PostTrimTimingFixture.PhonemeName(e.PhonemeId)),
                got.Select(e => e.GetProperty("phoneme").GetString()));
            for (int i = 0; i < got.Count; i++)
            {
                PostTrimTimingEntry exp = c.Entries[i];
                AssertMs(exp.StartMs - c.UnitOffsetMs, got[i].GetProperty("start_ms").GetDouble(), $"{name}[{i}] start_ms");
                AssertMs(exp.EndMs - c.UnitOffsetMs, got[i].GetProperty("end_ms").GetDouble(), $"{name}[{i}] end_ms");
                AssertMs(exp.DurationMs, got[i].GetProperty("duration_ms").GetDouble(), $"{name}[{i}] duration_ms");
            }
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    /// <summary>
    /// Two float32 ulps of <paramref name="ms"/>: the unit's entry is rounded
    /// to float32 once, and adding the float32 offset rounds it again.
    /// </summary>
    private static double Ulp(double ms)
    {
        float f = (float)Math.Abs(ms);
        return 2.0 * (MathF.BitIncrement(f) - f);
    }

    private static void AssertMs(double expected, double actual, string label, double rounding = JsonRoundingMs + 1e-4)
    {
        double tolerance = PostTrimTimingFixture.ToleranceMs + rounding;
        Assert.True(
            Math.Abs(expected - actual) <= tolerance,
            $"{label}: expected {expected}, got {actual} (tolerance {tolerance})");
    }

    /// <summary>Samples of a mono 16-bit WAV: the size of its <c>data</c> chunk / 2.</summary>
    private static int WavSamples(string path)
    {
        byte[] wav = File.ReadAllBytes(path);
        int pos = 12;
        while (pos + 8 <= wav.Length)
        {
            string id = System.Text.Encoding.ASCII.GetString(wav, pos, 4);
            int size = BitConverter.ToInt32(wav, pos + 4);
            if (id == "data")
            {
                return size / 2;
            }

            pos += 8 + size + (size & 1);
        }

        throw new InvalidDataException($"{path} has no data chunk");
    }
}
