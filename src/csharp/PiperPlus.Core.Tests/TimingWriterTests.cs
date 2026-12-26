using System.Text;
using System.Text.Json;
using PiperPlus.Core.Inference;

namespace PiperPlus.Core.Tests;

/// <summary>
/// Unit tests for <see cref="TimingWriter"/>.
/// Covers timing calculation, special-token skipping, PUA reverse mapping,
/// JSON/TSV/SRT serialization, and edge cases. Conforms to
/// <c>docs/spec/phoneme-timing-contract.toml</c> v1.0 (millisecond units,
/// snake_case JSON keys, 3 output formats).
/// </summary>
public sealed class TimingWriterTests
{
    // ================================================================
    // Shared phoneme_id_map
    // ================================================================

    /// <summary>
    /// Minimal map for timing tests.
    /// PAD=0, BOS=1, EOS=2 are special and skipped by CalculateTiming.
    /// </summary>
    private static Dictionary<string, int[]> MakeMap() => new()
    {
        ["_"] = [0],   // PAD
        ["^"] = [1],   // BOS
        ["$"] = [2],   // EOS
        ["a"] = [10],
        ["k"] = [12],
        [""] = [17], // PUA for "a:"
        [""] = [40], // PUA for "N_m"
    };

    private const int SampleRate = 22050;
    private const int HopSize = ShortTextProcessor.DefaultHopSize;

    // ================================================================
    // 1. CalculateTiming_BasicDurations
    // ================================================================
    [Fact]
    public void CalculateTiming_BasicDurations()
    {
        Dictionary<string, int[]> map = MakeMap();

        // frame_time_ms = (hop_size / sample_rate) * 1000 (spec)
        float frameLengthMs = (float)HopSize / SampleRate * 1000f;

        // Two regular phonemes: a (10 frames), k (5 frames)
        long[] phonemeIds = [10, 12];
        float[] durations = [10f, 5f];

        List<TimingWriter.PhonemeTimingEntry> entries = TimingWriter.CalculateTiming(phonemeIds, durations, map, SampleRate, HopSize);

        Assert.Equal(2, entries.Count);

        // First entry: "a", starts at 0, ends at 10 * frameLengthMs
        Assert.Equal("a", entries[0].Phoneme);
        Assert.Equal(0f, entries[0].StartMs, precision: 3);
        Assert.Equal(10f * frameLengthMs, entries[0].EndMs, precision: 3);
        Assert.Equal(10f * frameLengthMs, entries[0].DurationMs, precision: 3);

        // Second entry: "k", starts where "a" ended
        Assert.Equal("k", entries[1].Phoneme);
        Assert.Equal(10f * frameLengthMs, entries[1].StartMs, precision: 3);
        Assert.Equal(15f * frameLengthMs, entries[1].EndMs, precision: 3);
        Assert.Equal(5f * frameLengthMs, entries[1].DurationMs, precision: 3);
    }

    // ================================================================
    // 2. CalculateTiming_SkipsSpecialTokens
    // ================================================================
    [Fact]
    public void CalculateTiming_SkipsSpecialTokens()
    {
        Dictionary<string, int[]> map = MakeMap();
        float frameLengthMs = (float)HopSize / SampleRate * 1000f;

        // Sequence: PAD(0), BOS(1), a(10), EOS(2)
        long[] phonemeIds = [0, 1, 10, 2];
        float[] durations = [2f, 3f, 4f, 1f];

        List<TimingWriter.PhonemeTimingEntry> entries = TimingWriter.CalculateTiming(phonemeIds, durations, map, SampleRate, HopSize);

        // Only "a" should appear -- PAD, BOS, EOS are skipped.
        Assert.Single(entries);
        Assert.Equal("a", entries[0].Phoneme);

        // "a" starts after PAD (2 frames) + BOS (3 frames) = 5 frames
        float expectedStartMs = 5f * frameLengthMs;
        Assert.Equal(expectedStartMs, entries[0].StartMs, precision: 3);
        Assert.Equal(expectedStartMs + (4f * frameLengthMs), entries[0].EndMs, precision: 3);
    }

    // ================================================================
    // 3. CalculateTiming_PuaReverseMapping
    // ================================================================
    [Fact]
    public void CalculateTiming_PuaReverseMapping()
    {
        Dictionary<string, int[]> map = MakeMap();

        // PUA phoneme ID 17 (U+E000) should resolve to "a:" via CharToToken.
        long[] phonemeIds = [17, 40];
        float[] durations = [3f, 2f];

        List<TimingWriter.PhonemeTimingEntry> entries = TimingWriter.CalculateTiming(phonemeIds, durations, map, SampleRate, HopSize);

        Assert.Equal(2, entries.Count);
        Assert.Equal("a:", entries[0].Phoneme);
        Assert.Equal("N_m", entries[1].Phoneme);
    }

    // ================================================================
    // 4. WriteJson_ValidOutput (spec-conforming object shape)
    // ================================================================
    [Fact]
    public void WriteJson_ValidOutput()
    {
        Dictionary<string, int[]> map = MakeMap();
        long[] phonemeIds = [10, 12];
        float[] durations = [10f, 5f];

        List<TimingWriter.PhonemeTimingEntry> entries = TimingWriter.CalculateTiming(phonemeIds, durations, map, SampleRate, HopSize);

        using var ms = new MemoryStream();
        TimingWriter.WriteJson(ms, entries, SampleRate);

        ms.Position = 0;
        using var doc = JsonDocument.Parse(ms);
        JsonElement root = doc.RootElement;

        // Spec shape: top-level object {phonemes, total_duration_ms, sample_rate}.
        Assert.Equal(JsonValueKind.Object, root.ValueKind);
        Assert.True(root.TryGetProperty("phonemes", out JsonElement phonemes));
        Assert.True(root.TryGetProperty("total_duration_ms", out _));
        Assert.True(root.TryGetProperty("sample_rate", out JsonElement sampleRateProp));
        Assert.Equal(SampleRate, sampleRateProp.GetInt32());

        Assert.Equal(JsonValueKind.Array, phonemes.ValueKind);
        Assert.Equal(2, phonemes.GetArrayLength());

        // First element — spec per-phoneme field names.
        JsonElement first = phonemes[0];
        Assert.Equal("a", first.GetProperty("phoneme").GetString());
        Assert.True(first.TryGetProperty("start_ms", out _));
        Assert.True(first.TryGetProperty("end_ms", out _));
        Assert.True(first.TryGetProperty("duration_ms", out _));

        // Legacy field names must NOT appear (spec compliance).
        Assert.False(first.TryGetProperty("start", out _));
        Assert.False(first.TryGetProperty("end", out _));
        Assert.False(first.TryGetProperty("duration", out _));

        // Second element
        JsonElement second = phonemes[1];
        Assert.Equal("k", second.GetProperty("phoneme").GetString());
        Assert.True(second.GetProperty("end_ms").GetSingle() > second.GetProperty("start_ms").GetSingle());
    }

    // ================================================================
    // 5. WriteTsv_ValidOutput (snake_case ms header per spec)
    // ================================================================
    [Fact]
    public void WriteTsv_ValidOutput()
    {
        Dictionary<string, int[]> map = MakeMap();
        long[] phonemeIds = [10, 12];
        float[] durations = [10f, 5f];

        List<TimingWriter.PhonemeTimingEntry> entries = TimingWriter.CalculateTiming(phonemeIds, durations, map, SampleRate, HopSize);

        using var ms = new MemoryStream();
        TimingWriter.WriteTsv(ms, entries);

        ms.Position = 0;
        using var reader = new StreamReader(ms, Encoding.UTF8);
        string tsv = reader.ReadToEnd();

        var lines = tsv.Split('\n', StringSplitOptions.RemoveEmptyEntries);

        // Header + 2 data lines
        Assert.True(lines.Length >= 3, $"Expected at least 3 lines, got {lines.Length}");

        // Spec column header
        Assert.Equal("start_ms\tend_ms\tduration_ms\tphoneme", lines[0]);

        // First data row
        var cols1 = lines[1].Split('\t');
        Assert.Equal(4, cols1.Length);
        Assert.Equal("a", cols1[3]);

        // Second data row
        var cols2 = lines[2].Split('\t');
        Assert.Equal(4, cols2.Length);
        Assert.Equal("k", cols2[3]);

        // Verify numeric values parse correctly
        Assert.True(float.TryParse(cols1[0], System.Globalization.NumberStyles.Float,
            System.Globalization.CultureInfo.InvariantCulture, out float start1));
        Assert.True(float.TryParse(cols1[1], System.Globalization.NumberStyles.Float,
            System.Globalization.CultureInfo.InvariantCulture, out float end1));
        Assert.True(end1 > start1 || (start1 == 0f && end1 > 0f));
    }

    // ================================================================
    // 6. CalculateTiming_EmptyInput
    // ================================================================
    [Fact]
    public void CalculateTiming_EmptyInput()
    {
        Dictionary<string, int[]> map = MakeMap();

        List<TimingWriter.PhonemeTimingEntry> entries = TimingWriter.CalculateTiming([], [], map, SampleRate, HopSize);

        Assert.Empty(entries);
    }

    // ================================================================
    // 7. WriteJson_ToStream
    // ================================================================
    [Fact]
    public void WriteJson_ToStream()
    {
        Dictionary<string, int[]> map = MakeMap();
        long[] phonemeIds = [1, 10, 2]; // BOS, a, EOS
        float[] durations = [2f, 8f, 1f];

        List<TimingWriter.PhonemeTimingEntry> entries = TimingWriter.CalculateTiming(phonemeIds, durations, map, SampleRate, HopSize);

        // Only "a" should be in the output (BOS/EOS skipped).
        Assert.Single(entries);
        Assert.Equal("a", entries[0].Phoneme);

        using var ms = new MemoryStream();
        TimingWriter.WriteJson(ms, entries, SampleRate);

        // Verify valid JSON was written to the stream.
        Assert.True(ms.Length > 0, "Stream should contain JSON data");

        ms.Position = 0;
        using var doc = JsonDocument.Parse(ms);
        JsonElement root = doc.RootElement;

        // Spec shape — top-level object with `phonemes` array.
        Assert.Equal(JsonValueKind.Object, root.ValueKind);
        JsonElement phonemes = root.GetProperty("phonemes");
        Assert.Equal(1, phonemes.GetArrayLength());
        Assert.Equal("a", phonemes[0].GetProperty("phoneme").GetString());
        Assert.Equal(SampleRate, root.GetProperty("sample_rate").GetInt32());
    }

    // ================================================================
    // 8. WriteSrt_ValidOutput (HH:MM:SS,mmm cue format per spec)
    // ================================================================
    [Fact]
    public void WriteSrt_ValidOutput()
    {
        Dictionary<string, int[]> map = MakeMap();
        long[] phonemeIds = [10, 12];
        float[] durations = [10f, 5f];

        List<TimingWriter.PhonemeTimingEntry> entries = TimingWriter.CalculateTiming(phonemeIds, durations, map, SampleRate, HopSize);

        using var ms = new MemoryStream();
        TimingWriter.WriteSrt(ms, entries);

        ms.Position = 0;
        using var reader = new StreamReader(ms, Encoding.UTF8);
        string srt = reader.ReadToEnd();

        // Cue 1: index "1" + timestamp + phoneme + blank line
        Assert.Contains("1\n", srt);
        Assert.Contains("2\n", srt);

        // Timestamp format: HH:MM:SS,mmm with " --> " separator (spec).
        Assert.Matches(@"\d{2}:\d{2}:\d{2},\d{3} --> \d{2}:\d{2}:\d{2},\d{3}", srt);

        // First cue starts at 00:00:00,000.
        Assert.Contains("00:00:00,000 --> ", srt);

        // Phonemes appear after their timestamp lines.
        Assert.Contains("\na\n", srt);
        Assert.Contains("\nk\n", srt);
    }

    // ================================================================
    // 9. WriteSrt_EmptyEntriesEmitsNothing
    // ================================================================
    [Fact]
    public void WriteSrt_EmptyEntriesEmitsNothing()
    {
        using var ms = new MemoryStream();
        TimingWriter.WriteSrt(ms, []);
        Assert.Equal(0, ms.Length);
    }

    // ================================================================
    // 10. SrtTimestampRollsOverHoursMinutesSeconds
    // ================================================================
    [Fact]
    public void SrtTimestamp_RollsOverHoursMinutesSeconds()
    {
        // Synthesize entries with very long durations to force HH:MM:SS rollover.
        var entries = new List<TimingWriter.PhonemeTimingEntry>
        {
            new("a", 0f, 3_661_500f, 3_661_500f), // 1h 01m 01.500s
        };

        using var ms = new MemoryStream();
        TimingWriter.WriteSrt(ms, entries);

        ms.Position = 0;
        using var reader = new StreamReader(ms, Encoding.UTF8);
        string srt = reader.ReadToEnd();

        Assert.Contains("00:00:00,000 --> 01:01:01,500", srt);
    }

    // ================================================================
    // 10c. Reverse map conformance (issue #656)
    // ================================================================

    /// <summary>
    /// Every ID of a phoneme key must resolve, not just the first. The
    /// contract's example maps {"b": [6, 7]} to {6: 'b', 7: 'b'}; this writer
    /// only registered ids[0], so the remaining IDs fell back to "?".
    /// </summary>
    [Fact]
    public void ReverseMap_ResolvesEveryIdOfAKey()
    {
        var idMap = new Dictionary<string, int[]>
        {
            ["a"] = [5],
            ["b"] = [6, 7],
        };

        // One entry per id, each with a 1-frame duration.
        var entries = TimingWriter.CalculateTiming(
            [5L, 6L, 7L],
            [1f, 1f, 1f],
            idMap,
            22050);

        Assert.Equal(3, entries.Count);
        Assert.Equal("a", entries[0].Phoneme);
        Assert.Equal("b", entries[1].Phoneme);
        Assert.Equal("b", entries[2].Phoneme);
    }

    /// <summary>
    /// A PUA character with no entry in CharToToken must render as U+XXXX per
    /// [reverse_map.pua_handling], the same as Python / Rust / Go / JS / C++.
    /// It used to be emitted raw, which is unreadable and disagrees with every
    /// other runtime.
    /// </summary>
    [Fact]
    public void ReverseMap_RendersUnmappedPuaAsCodepoint()
    {
        // U+F8FF is the last PUA codepoint and is not an OpenJTalk token.
        var idMap = new Dictionary<string, int[]> { ["\uF8FF"] = [11] };
        var entries = TimingWriter.CalculateTiming([11L], [1f], idMap, 22050);

        Assert.Single(entries);
        Assert.Equal("U+F8FF", entries[0].Phoneme);
    }

    /// <summary>
    /// Characters outside U+E000..U+F8FF must pass through unchanged, so the
    /// fallback cannot swallow ordinary phonemes.
    /// </summary>
    [Fact]
    public void ReverseMap_LeavesNonPuaCharactersAlone()
    {
        var idMap = new Dictionary<string, int[]> { ["\uF900"] = [12], ["k"] = [13] };
        var entries = TimingWriter.CalculateTiming([12L, 13L], [1f, 1f], idMap, 22050);

        Assert.Equal("\uF900", entries[0].Phoneme);
        Assert.Equal("k", entries[1].Phoneme);
    }

    // ================================================================
    // 10b. SrtTimestamp rounding parity (issue #681)
    // ================================================================

    /// <summary>
    /// SRT millisecond rounding must be half-away-from-zero, per
    /// docs/spec/phoneme-timing-contract.toml [output_formats.srt].rounding.
    ///
    /// Math.Round(double) defaults to MidpointRounding.ToEven, so this writer
    /// used to emit a timestamp 1 ms earlier than the Rust, Go, C++ and JS
    /// runtimes on every .5 boundary. Every case below has an EVEN integer
    /// part, which is exactly where the two rules disagree -- a case such as
    /// 1.5 rounds to 2 under both and would prove nothing.
    ///
    /// The values mirror the contract's `rounding_cases` table;
    /// scripts/check_srt_rounding_parity.py fails if this file drifts from it.
    /// </summary>
    [Theory]
    [InlineData(0.5f, "00:00:00,001")]
    [InlineData(1234.5f, "00:00:01,235")]
    [InlineData(2500.5f, "00:00:02,501")]
    [InlineData(0f, "00:00:00,000")]
    [InlineData(3_661_500f, "01:01:01,500")]
    public void SrtTimestamp_RoundsHalfAwayFromZero(float ms, string expected)
    {
        var entries = new List<TimingWriter.PhonemeTimingEntry>
        {
            new("a", ms, ms, 0f),
        };

        using var stream = new MemoryStream();
        TimingWriter.WriteSrt(stream, entries);

        stream.Position = 0;
        using var reader = new StreamReader(stream, Encoding.UTF8);
        string srt = reader.ReadToEnd();

        Assert.Contains($"{expected} --> {expected}", srt);
    }

    // ================================================================
    // Spec-conformance tests for WriteJson
    // (docs/spec/phoneme-timing-contract.toml v1.0)
    // ================================================================

    /// <summary>
    /// Helper: synthesize 2 simple entries (a=10 frames, k=5 frames at 22050/256).
    /// </summary>
    private static List<TimingWriter.PhonemeTimingEntry> SampleEntries()
    {
        Dictionary<string, int[]> map = MakeMap();
        long[] phonemeIds = [10, 12];
        float[] durations = [10f, 5f];
        return TimingWriter.CalculateTiming(phonemeIds, durations, map, SampleRate, HopSize);
    }

    /// <summary>
    /// Spec key 1: top-level <c>phonemes</c> field is present and an array.
    /// </summary>
    [Fact]
    public void WriteJson_OutputHasPhonemesField()
    {
        List<TimingWriter.PhonemeTimingEntry> entries = SampleEntries();

        using var ms = new MemoryStream();
        TimingWriter.WriteJson(ms, entries, SampleRate);

        ms.Position = 0;
        using var doc = JsonDocument.Parse(ms);
        JsonElement root = doc.RootElement;

        Assert.Equal(JsonValueKind.Object, root.ValueKind);
        Assert.True(
            root.TryGetProperty("phonemes", out JsonElement phonemes),
            "spec field 'phonemes' must be present");
        Assert.Equal(JsonValueKind.Array, phonemes.ValueKind);
        Assert.Equal(entries.Count, phonemes.GetArrayLength());
    }

    /// <summary>
    /// Spec key 2: top-level <c>total_duration_ms</c> field is present and numeric.
    /// </summary>
    [Fact]
    public void WriteJson_OutputHasTotalDurationMs()
    {
        List<TimingWriter.PhonemeTimingEntry> entries = SampleEntries();

        using var ms = new MemoryStream();
        TimingWriter.WriteJson(ms, entries, SampleRate);

        ms.Position = 0;
        using var doc = JsonDocument.Parse(ms);
        JsonElement root = doc.RootElement;

        Assert.True(
            root.TryGetProperty("total_duration_ms", out JsonElement total),
            "spec field 'total_duration_ms' must be present");
        Assert.Equal(JsonValueKind.Number, total.ValueKind);
        Assert.True(total.GetDouble() > 0d, "non-empty entries should yield positive total");
    }

    /// <summary>
    /// Spec key 3: top-level <c>sample_rate</c> field round-trips the value passed in.
    /// </summary>
    [Fact]
    public void WriteJson_OutputHasSampleRate()
    {
        List<TimingWriter.PhonemeTimingEntry> entries = SampleEntries();

        using var ms = new MemoryStream();
        TimingWriter.WriteJson(ms, entries, SampleRate);

        ms.Position = 0;
        using var doc = JsonDocument.Parse(ms);
        JsonElement root = doc.RootElement;

        Assert.True(
            root.TryGetProperty("sample_rate", out JsonElement sr),
            "spec field 'sample_rate' must be present");
        Assert.Equal(JsonValueKind.Number, sr.ValueKind);
        Assert.Equal(SampleRate, sr.GetInt32());
    }

    /// <summary>
    /// Spec key 4: each phoneme entry uses snake_case <c>start_ms / end_ms / duration_ms</c>
    /// (not <c>start / end / duration</c>).
    /// </summary>
    [Fact]
    public void WriteJson_PhonemeFieldsAreStartMsEndMsDurationMs()
    {
        List<TimingWriter.PhonemeTimingEntry> entries = SampleEntries();

        using var ms = new MemoryStream();
        TimingWriter.WriteJson(ms, entries, SampleRate);

        ms.Position = 0;
        using var doc = JsonDocument.Parse(ms);
        JsonElement phonemes = doc.RootElement.GetProperty("phonemes");

        for (int i = 0; i < phonemes.GetArrayLength(); i++)
        {
            JsonElement p = phonemes[i];
            Assert.True(p.TryGetProperty("phoneme", out _), $"entry[{i}] missing 'phoneme'");
            Assert.True(p.TryGetProperty("start_ms", out _), $"entry[{i}] missing 'start_ms'");
            Assert.True(p.TryGetProperty("end_ms", out _), $"entry[{i}] missing 'end_ms'");
            Assert.True(p.TryGetProperty("duration_ms", out _), $"entry[{i}] missing 'duration_ms'");

            // Legacy short names must NOT be present.
            Assert.False(p.TryGetProperty("start", out _), $"entry[{i}] has legacy 'start'");
            Assert.False(p.TryGetProperty("end", out _), $"entry[{i}] has legacy 'end'");
            Assert.False(p.TryGetProperty("duration", out _), $"entry[{i}] has legacy 'duration'");
        }
    }

    /// <summary>
    /// Spec requirement: serialized millisecond fields preserve at least
    /// 3 decimal digits of precision (matches Python <c>{:.3f}</c> and Rust
    /// <c>{:.3}</c> contracts).
    /// </summary>
    [Fact]
    public void WriteJson_MillisecondPrecision()
    {
        // Hand-craft an entry with sub-millisecond fractional times so that
        // dropping precision (e.g. integer rounding) would be detectable.
        var entries = new List<TimingWriter.PhonemeTimingEntry>
        {
            new("a", 11.609f, 23.219f, 11.610f), // 22050/256 ≈ 11.6099 ms/frame
        };

        using var ms = new MemoryStream();
        TimingWriter.WriteJson(ms, entries, SampleRate);

        ms.Position = 0;
        using var doc = JsonDocument.Parse(ms);
        JsonElement first = doc.RootElement.GetProperty("phonemes")[0];

        // Each ms field must keep ≥ 3 decimals of fidelity (within 0.0005 ms).
        Assert.Equal(11.609f, first.GetProperty("start_ms").GetSingle(), precision: 3);
        Assert.Equal(23.219f, first.GetProperty("end_ms").GetSingle(), precision: 3);
        Assert.Equal(11.610f, first.GetProperty("duration_ms").GetSingle(), precision: 3);

        // The serialized text must contain a decimal point — guards against
        // any future regression that emits integer-only timestamps.
        ms.Position = 0;
        using var reader = new StreamReader(ms, Encoding.UTF8);
        string json = reader.ReadToEnd();
        Assert.Contains(".", json);
    }

    /// <summary>
    /// Spec [calculation.cursor_walk]: <c>total_duration_ms</c> equals the
    /// last (max) <c>end_ms</c> — the cursor's final position.
    /// </summary>
    [Fact]
    public void WriteJson_TotalDurationMs_EqualsLastEndMs()
    {
        List<TimingWriter.PhonemeTimingEntry> entries = SampleEntries();
        Assert.NotEmpty(entries);
        float expectedTotal = entries[^1].EndMs;

        using var ms = new MemoryStream();
        TimingWriter.WriteJson(ms, entries, SampleRate);

        ms.Position = 0;
        using var doc = JsonDocument.Parse(ms);
        JsonElement root = doc.RootElement;

        double actualTotal = root.GetProperty("total_duration_ms").GetDouble();
        Assert.Equal(expectedTotal, (float)actualTotal, precision: 3);

        // And the last phoneme's end_ms in the JSON must match.
        JsonElement phonemes = root.GetProperty("phonemes");
        double lastEndMs = phonemes[phonemes.GetArrayLength() - 1]
            .GetProperty("end_ms").GetDouble();
        Assert.Equal(expectedTotal, (float)lastEndMs, precision: 3);
        Assert.Equal(actualTotal, lastEndMs, precision: 3);
    }

    // ================================================================
    // Length-mismatch validation (spec [validation.length_consistency]):
    // phoneme_tokens.Length != durations.Length must throw, not silent
    // truncate. Cross-runtime parity with Rust/Python/Go.
    // ================================================================
    [Fact]
    public void CalculateTiming_LengthMismatch_DurationsShorter_Throws()
    {
        Dictionary<string, int[]> map = MakeMap();
        long[] phonemeIds = [10, 12, 10];
        float[] durations = [5f, 3f]; // intentionally shorter

        ArgumentException ex = Assert.Throws<ArgumentException>(() =>
            TimingWriter.CalculateTiming(phonemeIds, durations, map, SampleRate, HopSize));

        Assert.Equal("durations", ex.ParamName);
        Assert.Contains("durations length (2)", ex.Message);
        Assert.Contains("phoneme_tokens length (3)", ex.Message);
    }

    [Fact]
    public void CalculateTiming_LengthMismatch_PhonemesShorter_Throws()
    {
        Dictionary<string, int[]> map = MakeMap();
        long[] phonemeIds = [10];
        float[] durations = [5f, 3f, 2f]; // intentionally longer

        ArgumentException ex = Assert.Throws<ArgumentException>(() =>
            TimingWriter.CalculateTiming(phonemeIds, durations, map, SampleRate, HopSize));

        Assert.Equal("durations", ex.ParamName);
        Assert.Contains("durations length (3)", ex.Message);
        Assert.Contains("phoneme_tokens length (1)", ex.Message);
    }

    // ================================================================
    // Line endings: the contract pins LF, and StreamWriter defaults to
    // Environment.NewLine.
    //
    // The defect survived because the assertions normalised CRLF away
    // (srt.Replace("\r\n", "\n"), lines[N].TrimEnd('\r')) while the Windows
    // CI job stayed green. Those normalisations are gone.
    //
    // The DoesNotContain('\r') cases below are the Windows-CI net: on Linux
    // and macOS Environment.NewLine is already "\n", so they pass whether or
    // not the writer was configured. ForceLf_OverwritesACrlfNewLine is the
    // one that fails everywhere, because it hands ForceLf a writer whose
    // NewLine is already CRLF.
    // ================================================================
    [Fact]
    public void ForceLf_OverwritesACrlfNewLine()
    {
        // NewLine is pre-set to CRLF so this fails on EVERY platform if
        // ForceLf stops assigning. Asserting against a freshly constructed
        // writer would not: Environment.NewLine is already "\n" on Linux and
        // macOS, so dropping the assignment kept 44 tests green there
        // (measured).
        using var ms = new MemoryStream();
        using var raw = new StreamWriter(ms, Encoding.UTF8, leaveOpen: true)
        {
            NewLine = "\r\n",
        };

        Assert.Equal("\n", TimingWriter.ForceLf(raw).NewLine);
    }

    [Fact]
    public void WriteTsv_EmitsNoCarriageReturn()
    {
        var entries = new List<TimingWriter.PhonemeTimingEntry>
        {
            new("a", 0f, 10f, 10f),
            new("k", 10f, 25f, 15f),
        };

        using var ms = new MemoryStream();
        TimingWriter.WriteTsv(ms, entries);

        Assert.DoesNotContain((byte)'\r', ms.ToArray());
    }

    [Fact]
    public void WriteSrt_EmitsNoCarriageReturn()
    {
        var entries = new List<TimingWriter.PhonemeTimingEntry>
        {
            new("a", 0f, 10f, 10f),
            new("k", 10f, 25f, 15f),
        };

        using var ms = new MemoryStream();
        TimingWriter.WriteSrt(ms, entries);

        Assert.DoesNotContain((byte)'\r', ms.ToArray());
    }

    [Fact]
    public void WriteJson_EmitsNoCarriageReturn()
    {
        var entries = new List<TimingWriter.PhonemeTimingEntry>
        {
            new("a", 0f, 10f, 10f),
        };

        using var ms = new MemoryStream();
        TimingWriter.WriteJson(ms, entries, 22050);

        Assert.DoesNotContain((byte)'\r', ms.ToArray());
    }
}
