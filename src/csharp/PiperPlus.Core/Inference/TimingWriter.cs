using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace PiperPlus.Core.Inference;

/// <summary>
/// Computes per-phoneme timing from the ONNX <c>durations</c> output tensor and
/// writes the result as JSON, TSV, or SRT.
/// </summary>
/// <remarks>
/// <para>
/// Conforms to <c>docs/spec/phoneme-timing-contract.toml</c> v1.0:
/// fields are <c>start_ms</c>, <c>end_ms</c>, <c>duration_ms</c> (snake_case,
/// milliseconds) and three output formats — JSON, TSV, SRT.
/// </para>
/// <para>
/// Each element <c>durations[i]</c> is the number of spectrogram frames
/// assigned to <c>phonemeIds[i]</c>. <c>hopSize / sampleRate * 1000</c>
/// converts a frame count to milliseconds.
/// </para>
/// </remarks>
public static class TimingWriter
{
    // ------------------------------------------------------------------
    // Data types
    // ------------------------------------------------------------------

    /// <summary>
    /// One phoneme's start / end timing, calculated from the model's duration output.
    /// </summary>
    /// <param name="Phoneme">Human-readable phoneme string (PUA codepoints are resolved to multi-char tokens like <c>a:</c>).</param>
    /// <param name="StartMs">Start time in milliseconds from the beginning of the utterance.</param>
    /// <param name="EndMs">End time in milliseconds from the beginning of the utterance.</param>
    /// <param name="DurationMs">Duration in milliseconds (<c>EndMs - StartMs</c>).</param>
    public record PhonemeTimingEntry(
        string Phoneme,
        float StartMs,
        float EndMs,
        float DurationMs);

    // ------------------------------------------------------------------
    // Calculation
    // ------------------------------------------------------------------

    /// <summary>
    /// Converts per-phoneme frame counts into absolute timestamps.
    /// </summary>
    /// <param name="phonemeIds">
    /// Phoneme ID sequence that was fed to the model (same order as <paramref name="durations"/>).
    /// </param>
    /// <param name="durations">
    /// Frame-count array produced by the ONNX model's <c>durations</c> output tensor.
    /// <c>durations[i]</c> is the number of spectrogram frames for <c>phonemeIds[i]</c>.
    /// </param>
    /// <param name="phonemeIdMap">
    /// The <c>phoneme_id_map</c> from <c>config.json</c>.
    /// Keys are phoneme strings; values are arrays whose first element is the integer ID.
    /// </param>
    /// <param name="sampleRate">Audio sample rate in Hz (e.g. 22050).</param>
    /// <param name="hopSize">
    /// Spectrogram hop size in samples. Defaults to <see cref="ShortTextProcessor.DefaultHopSize"/>
    /// (256), matching the standard Piper config.
    /// </param>
    /// <returns>Ordered list of <see cref="PhonemeTimingEntry"/> for non-special phonemes.</returns>
    /// <remarks>
    /// Special tokens (PAD=0, BOS=1, EOS=2) are skipped — their frame durations still
    /// advance the clock but produce no output entry, matching the C++ behaviour.
    /// </remarks>
    public static List<PhonemeTimingEntry> CalculateTiming(
        long[] phonemeIds,
        float[] durations,
        Dictionary<string, int[]> phonemeIdMap,
        int sampleRate,
        int hopSize = ShortTextProcessor.DefaultHopSize) =>
        CalculateTimingCore(phonemeIds, durations, phonemeIdMap, phonemeIdAliases: null, sampleRate, hopSize, offsetMs: 0.0);

    /// <summary>
    /// <see cref="CalculateTiming(long[], float[], Dictionary{string, int[]}, int, int)"/>
    /// with the map and the <c>phoneme_id_aliases</c> of
    /// <paramref name="config"/>: an id is named by its canonical key, never by
    /// an alias key that sorts before it
    /// (<c>docs/spec/phoneme-alias-contract.toml</c> <c>[reverse_map]</c>).
    /// </summary>
    /// <param name="phonemeIds">Phoneme ID sequence that was fed to the model.</param>
    /// <param name="durations">Frame counts from the model's <c>durations</c> output.</param>
    /// <param name="config">The model's config (<see cref="Config.PiperConfig.PhonemeIdMap"/> and <see cref="Config.PiperConfig.PhonemeIdAliases"/>).</param>
    /// <param name="sampleRate">Audio sample rate in Hz.</param>
    /// <param name="hopSize">Spectrogram hop size in samples.</param>
    /// <returns>Ordered list of <see cref="PhonemeTimingEntry"/> for non-special phonemes.</returns>
    public static List<PhonemeTimingEntry> CalculateTimingFromConfig(
        long[] phonemeIds,
        float[] durations,
        Config.PiperConfig config,
        int sampleRate,
        int hopSize)
    {
        ArgumentNullException.ThrowIfNull(config);
        return CalculateTimingCore(phonemeIds, durations, config.PhonemeIdMap, config.PhonemeIdAliases, sampleRate, hopSize, offsetMs: 0.0);
    }

    /// <summary>
    /// The timing of one inference in the audio it returned
    /// (<c>docs/spec/phoneme-timing-contract.toml</c>
    /// <c>[calculation.post_trim_offset]</c>, Issue #1447): the walk pairs
    /// <see cref="SynthesisResult.PhonemeIdsFed"/> (Strategy A pads included)
    /// with <see cref="SynthesisResult.Durations"/>, and every entry is
    /// shifted by <c>-FrontTrimSamples / sampleRate * 1000</c> ms, so the
    /// entries point into <see cref="SynthesisResult.Audio"/>. The entries are
    /// 0-based in that audio; a caller that joins several inferences adds the
    /// samples emitted before each (<c>[concatenation]</c>).
    /// </summary>
    /// <param name="synthesis">A result of <see cref="PiperSession.SynthesizeWithDurations"/>.</param>
    /// <param name="config">The model's config (map and aliases).</param>
    /// <param name="sampleRate">Audio sample rate in Hz.</param>
    /// <param name="hopSize">Spectrogram hop size in samples.</param>
    /// <returns>Ordered list of <see cref="PhonemeTimingEntry"/> for non-special phonemes.</returns>
    /// <exception cref="ArgumentException">
    /// The result has no durations, or they are not as long as
    /// <see cref="SynthesisResult.PhonemeIdsFed"/>.
    /// </exception>
    public static List<PhonemeTimingEntry> CalculateTimingFromConfig(
        SynthesisResult synthesis,
        Config.PiperConfig config,
        int sampleRate,
        int hopSize)
    {
        ArgumentNullException.ThrowIfNull(synthesis);
        ArgumentNullException.ThrowIfNull(config);
        if (synthesis.Durations is null)
        {
            throw new ArgumentException("the synthesis result has no durations", nameof(synthesis));
        }

        if (sampleRate <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(sampleRate), "Sample rate must be positive.");
        }

        double offsetMs = -(double)synthesis.FrontTrimSamples / sampleRate * 1000.0;
        return CalculateTimingCore(
            synthesis.PhonemeIdsFed, synthesis.Durations, config.PhonemeIdMap, config.PhonemeIdAliases,
            sampleRate, hopSize, offsetMs);
    }

    private static List<PhonemeTimingEntry> CalculateTimingCore(
        long[] phonemeIds,
        float[] durations,
        Dictionary<string, int[]> phonemeIdMap,
        IReadOnlyDictionary<string, string>? phonemeIdAliases,
        int sampleRate,
        int hopSize,
        double offsetMs)
    {
        ArgumentNullException.ThrowIfNull(phonemeIds);
        ArgumentNullException.ThrowIfNull(durations);
        ArgumentNullException.ThrowIfNull(phonemeIdMap);

        // spec [validation.length_consistency]: phoneme_tokens (when provided)
        // and durations must have the same length. Cross-runtime parity:
        //   - Rust:   src/rust/piper-core/src/timing.rs:95-99
        //   - Python: src/python_run/piper_plus/timing.py:99-101 (ValueError)
        //   - Go:     src/go/piperplus/timing.go:33-34
        // ArgumentException is the .NET equivalent of Python ValueError.
        if (phonemeIds.Length != durations.Length)
        {
            throw new ArgumentException(
                $"durations length ({durations.Length}) != phoneme_tokens length ({phonemeIds.Length})",
                nameof(durations));
        }

        if (sampleRate <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(sampleRate), "Sample rate must be positive.");
        }

        if (hopSize <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(hopSize), "Hop size must be positive.");
        }

        // Build reverse map: phoneme ID -> human-readable string.
        Dictionary<long, string> idToString = BuildReverseIdMap(phonemeIdMap, phonemeIdAliases);

        // frame_time_ms = (hop_size / sample_rate) * 1000
        // — see docs/spec/phoneme-timing-contract.toml [calculation]. The
        // walk is binary64, as the canonical Python one, and each entry is
        // rounded to float32 once: a float32 cursor drifted by a few ulps per
        // phoneme.
        double frameLengthMs = (double)hopSize / sampleRate * 1000.0;
        double currentTimeMs = 0.0;
        int count = phonemeIds.Length;
        var entries = new List<PhonemeTimingEntry>(count);

        for (int i = 0; i < count; i++)
        {
            long id = phonemeIds[i];

            // Negative durations are clamped to 0, then quantised to whole
            // frames — matches Python canonical (durations_to_timing) and the
            // cross-runtime golden fixture. Order matters: MathF.Ceiling(-2f)
            // is -2f, so quantising before clamping would let the cursor run
            // backwards (contract: order = "clamp_then_ceil").
            double frameDuration = Math.Ceiling(Math.Max(0.0, durations[i]));

            // Skip special tokens (PAD=0, BOS=1, EOS=2) — advance clock only.
            if (id is 0 or 1 or 2)
            {
                currentTimeMs += frameDuration * frameLengthMs;
                continue;
            }

            double startMs = currentTimeMs;
            currentTimeMs += frameDuration * frameLengthMs;
            double endMs = currentTimeMs;

            string phonemeStr = ResolvePhonemeString(id, idToString);

            // offsetMs: [calculation.post_trim_offset] (0 for the id/duration overloads).
            entries.Add(new PhonemeTimingEntry(
                phonemeStr,
                (float)(startMs + offsetMs),
                (float)(endMs + offsetMs),
                (float)(endMs - startMs)));
        }

        return entries;
    }

    // ------------------------------------------------------------------
    // JSON output
    // ------------------------------------------------------------------

    /// <summary>
    /// Sentinel sample-rate value used by the legacy 2-arg
    /// <see cref="WriteJson(string, List{PhonemeTimingEntry})"/> /
    /// <see cref="WriteJson(Stream, List{PhonemeTimingEntry})"/> overloads
    /// when the caller did not supply a sample rate. Encoded as
    /// <c>"sample_rate": 0</c> in the output JSON to signal "unknown".
    /// </summary>
    public const int UnknownSampleRate = 0;

    /// <summary>
    /// Writes timing entries to the specified file path as spec-conforming JSON.
    /// </summary>
    /// <remarks>
    /// Spec-conforming object shape (<c>docs/spec/phoneme-timing-contract.toml</c>
    /// <c>[output_formats.json_pretty]</c>, snake_case, milliseconds):
    /// <code>
    /// {
    ///   "phonemes": [
    ///     {"phoneme": "^", "start_ms": 0.0, "end_ms": 58.0, "duration_ms": 58.0},
    ///     ...
    ///   ],
    ///   "total_duration_ms": 580.4988,
    ///   "sample_rate": 22050
    /// }
    /// </code>
    /// <para>
    /// <c>total_duration_ms</c> is the maximum <c>end_ms</c> across the entries
    /// (cursor-walk semantics), or <c>0</c> when the list is empty.
    /// </para>
    /// <para>
    /// Uses the source-generated <see cref="TimingJsonContext"/> for trim-safe serialization.
    /// </para>
    /// </remarks>
    public static void WriteJson(string filePath, List<PhonemeTimingEntry> entries, int sampleRate)
    {
        if (string.IsNullOrWhiteSpace(filePath))
        {
            throw new ArgumentException("File path must not be empty.", nameof(filePath));
        }

        ArgumentNullException.ThrowIfNull(entries);

        TimingResultDto result = ConvertToResultDto(entries, sampleRate);
        using var stream = new FileStream(filePath, FileMode.Create, FileAccess.Write);
        JsonSerializer.Serialize(stream, result, TimingJsonContext.Default.TimingResultDto);
    }

    /// <summary>
    /// Writes timing entries to the given stream as spec-conforming JSON
    /// (<c>{phonemes, total_duration_ms, sample_rate}</c>).
    /// </summary>
    public static void WriteJson(Stream stream, List<PhonemeTimingEntry> entries, int sampleRate)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(entries);

        TimingResultDto result = ConvertToResultDto(entries, sampleRate);
        JsonSerializer.Serialize(stream, result, TimingJsonContext.Default.TimingResultDto);
    }

    /// <summary>
    /// Backward-compatible overload: emits spec-conforming JSON with
    /// <c>sample_rate</c> set to the <see cref="UnknownSampleRate"/> sentinel.
    /// </summary>
    /// <remarks>
    /// Existing pre-spec callers used the 2-argument signature without a sample
    /// rate. To avoid a breaking change, the call still emits the canonical
    /// <c>{phonemes, total_duration_ms, sample_rate}</c> shape, but with
    /// <c>"sample_rate": 0</c>. New code should pass an explicit sample rate.
    /// </remarks>
    public static void WriteJson(string filePath, List<PhonemeTimingEntry> entries)
        => WriteJson(filePath, entries, UnknownSampleRate);

    /// <inheritdoc cref="WriteJson(string, List{PhonemeTimingEntry})"/>
    public static void WriteJson(Stream stream, List<PhonemeTimingEntry> entries)
        => WriteJson(stream, entries, UnknownSampleRate);

    // ------------------------------------------------------------------
    // TSV output
    // ------------------------------------------------------------------

    /// <summary>
    /// Writes timing entries as a TSV (tab-separated values) file.
    /// </summary>
    /// <remarks>
    /// Spec-conforming format (column header in milliseconds):
    /// <code>
    /// start_ms    end_ms  duration_ms phoneme
    /// 0.000   58.000  58.000  ^
    /// 58.000  150.800 92.800  k
    /// </code>
    /// </remarks>
    public static void WriteTsv(string filePath, List<PhonemeTimingEntry> entries)
    {
        if (string.IsNullOrWhiteSpace(filePath))
        {
            throw new ArgumentException("File path must not be empty.", nameof(filePath));
        }

        ArgumentNullException.ThrowIfNull(entries);

        using var writer = ForceLf(
            new StreamWriter(filePath, append: false, encoding: Utf8NoBom));
        WriteTsvCore(writer, entries);
    }

    /// <summary>
    /// Writes timing entries as TSV to the given stream.
    /// </summary>
    public static void WriteTsv(Stream stream, List<PhonemeTimingEntry> entries)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(entries);

        using var writer = ForceLf(
            new StreamWriter(stream, encoding: Utf8NoBom, leaveOpen: true));
        WriteTsvCore(writer, entries);
    }

    // ------------------------------------------------------------------
    // Static caches
    // ------------------------------------------------------------------
    private static readonly string[] S_asciiStrings = InitAsciiStrings();

    private static string[] InitAsciiStrings()
    {
        var arr = new string[128];
        for (int i = 0; i < 128; i++)
        {
            arr[i] = ((char)i).ToString();
        }

        return arr;
    }

    // ------------------------------------------------------------------
    // Private helpers
    // ------------------------------------------------------------------

    /// <summary>
    /// Builds a reverse lookup from integer phoneme ID to display string, per
    /// docs/spec/phoneme-timing-contract.toml [reverse_map]:
    /// first-wins on collision, PUA codepoints (U+E000..U+F8FF) resolved to
    /// their multi-character names via
    /// <see cref="Mapping.OpenJTalkToPiperMapping.CharToToken"/> when known and
    /// rendered as <c>U+XXXX</c> otherwise.
    ///
    /// Two deviations were fixed here (issue #656): only <c>ids[0]</c> of each
    /// key was mapped, so a phoneme owning several IDs resolved for one of them
    /// and fell back to <c>"?"</c> for the rest; and a PUA character absent from
    /// CharToToken was emitted raw instead of as <c>U+XXXX</c>, which the
    /// contract requires and which Python, Rust, Go, JS and C++ all produce.
    /// </summary>
    /// <remarks>
    /// <c>internal</c>, not <c>private</c>, so TimingWriterParityTests can
    /// compare it against the cross-runtime fixture's reverse_map_cases
    /// (issue #698). Internal members are absent from PublicAPI.Shipped.txt,
    /// so the public API surface is unchanged.
    /// </remarks>
    internal static Dictionary<long, string> BuildReverseIdMap(
        Dictionary<string, int[]> phonemeIdMap,
        IReadOnlyDictionary<string, string>? phonemeIdAliases = null)
    {
        var reverse = new Dictionary<long, string>(phonemeIdMap.Count);

        // Keys listed in phoneme_id_aliases are skipped, so an id shows its
        // canonical key (docs/spec/phoneme-alias-contract.toml [reverse_map]):
        // the alias keys `!`, ` ` and `ã` sort before `_`, `#` and `ɐ̃`.
        HashSet<string>? aliasKeys = phonemeIdAliases is { Count: > 0 }
            ? new HashSet<string>(phonemeIdAliases.Keys, StringComparer.Ordinal)
            : null;

        // Keys are SORTED, not taken in insertion order, so that "first" in
        // first-wins means the same thing in all six runtimes
        // (contract [reverse_map.collision_resolution] key_order, issue #698).
        // StringComparer.Ordinal sorts by UTF-16 code unit, which agrees with
        // the code point order Python/C++ use and the UTF-8 byte order
        // Rust/Go use for every key that can occur (ASCII .. PUA, all inside
        // the BMP). CurrentCulture would NOT: it is locale-dependent and
        // treats punctuation as ignorable.
        foreach ((string? phonemeStr, int[]? ids) in
                 phonemeIdMap.OrderBy(kv => kv.Key, StringComparer.Ordinal))
        {
            if (ids is { Length: > 0 } && aliasKeys?.Contains(phonemeStr) != true)
            {
                // Resolve PUA single-char keys to human-readable multi-char tokens.
                string display = phonemeStr;
                if (phonemeStr.Length == 1)
                {
                    char ch = phonemeStr[0];
                    if (Mapping.OpenJTalkToPiperMapping.CharToToken.TryGetValue(ch, out var token))
                    {
                        display = token;
                    }
                    else if (ch >= '\uE000' && ch <= '\uF8FF')
                    {
                        display = string.Format(
                            System.Globalization.CultureInfo.InvariantCulture,
                            "U+{0:X4}",
                            (int)ch);
                    }
                }

                // EVERY id of this key, not just the first: the contract's
                // example maps {"b": [6, 7]} to {6: 'b', 7: 'b'}.
                foreach (int id in ids)
                {
                    reverse.TryAdd(id, display);
                }
            }
        }

        return reverse;
    }

    /// <summary>
    /// Resolves a phoneme ID to its display string.
    /// Falls back to <c>"?"</c> for unknown IDs, matching the C++ <c>UNKNOWN_PHONEME</c>.
    /// </summary>
    private static string ResolvePhonemeString(long id, Dictionary<long, string> idToString)
    {
        if (idToString.TryGetValue(id, out var str))
        {
            return str;
        }

        // Fallback: printable ASCII characters (cached to avoid per-call allocation).
        return id is > 2 and < 128 ? S_asciiStrings[id] : "?";
    }

    private static List<TimingDto> ConvertToDtos(List<PhonemeTimingEntry> entries)
    {
        var dtos = new List<TimingDto>(entries.Count);
        foreach (PhonemeTimingEntry e in entries)
        {
            dtos.Add(new TimingDto
            {
                Phoneme = e.Phoneme,
                StartMs = MathF.Round(e.StartMs, 3),
                EndMs = MathF.Round(e.EndMs, 3),
                DurationMs = MathF.Round(e.DurationMs, 3),
            });
        }

        return dtos;
    }

    /// <summary>
    /// Builds the spec-conforming <see cref="TimingResultDto"/>:
    /// <c>{phonemes:[…], total_duration_ms, sample_rate}</c>.
    /// </summary>
    /// <remarks>
    /// <c>total_duration_ms</c> is the maximum <c>end_ms</c> over the
    /// entries (matching the cursor-walk algorithm in
    /// <see cref="CalculateTiming"/> where each phoneme's <c>end_ms</c> is
    /// the running cursor). For an empty list the value is <c>0</c>.
    /// The <c>double</c> field type preserves sub-millisecond precision
    /// (≥ 3 decimal digits) without the <c>float</c> rounding that the
    /// per-phoneme entries undergo.
    /// </remarks>
    private static TimingResultDto ConvertToResultDto(
        List<PhonemeTimingEntry> entries,
        int sampleRate)
    {
        List<TimingDto> phonemes = ConvertToDtos(entries);

        double totalDurationMs = 0d;
        foreach (PhonemeTimingEntry e in entries)
        {
            // cursor-walk: total = max end_ms (the last non-empty entry's end).
            // Use double to keep sub-ms precision intact.
            double endMs = e.EndMs;
            if (endMs > totalDurationMs)
            {
                totalDurationMs = endMs;
            }
        }

        return new TimingResultDto
        {
            Phonemes = phonemes,
            TotalDurationMs = Math.Round(totalDurationMs, 3),
            SampleRate = sampleRate,
        };
    }

    /// <summary>
    /// BOM-less UTF-8 for every timing output format.
    /// </summary>
    /// <remarks>
    /// <see cref="System.Text.Encoding.UTF8"/> emits a byte-order mark, and
    /// the TSV writers used it while the SRT writers already opted out. The
    /// result was a BOM on C# TSV output that no other runtime produces —
    /// invisible until the golden fixture started pinning the rendered bytes,
    /// because every assertion compared parsed values.
    /// </remarks>
    private static readonly System.Text.UTF8Encoding Utf8NoBom =
        new(encoderShouldEmitUTF8Identifier: false);

    /// <summary>
    /// Forces LF line endings on a writer used for timing output.
    /// </summary>
    /// <remarks>
    /// <see cref="StreamWriter.NewLine"/> defaults to
    /// <see cref="Environment.NewLine"/>, which is CRLF on Windows. The
    /// contract pins LF —
    /// <c>[output_formats.tsv].row_separator = "\n"</c> and
    /// <c>[output_formats.srt].cue_format</c> — and the other five runtimes
    /// embed <c>"\n"</c> as a literal, so leaving the default made Windows
    /// output byte-differ from every other platform and runtime.
    ///
    /// Applied through one factory rather than at each of the four writer
    /// creation sites: three of four would have been an easy miss, and a
    /// missed site only shows up on Windows.
    /// </remarks>
    internal static StreamWriter ForceLf(StreamWriter writer)
    {
        writer.NewLine = "\n";
        return writer;
    }

    private static void WriteTsvCore(StreamWriter writer, List<PhonemeTimingEntry> entries)
    {
        // Spec column header (docs/spec/phoneme-timing-contract.toml [output_formats.tsv]).
        writer.WriteLine("start_ms\tend_ms\tduration_ms\tphoneme");

        foreach (PhonemeTimingEntry e in entries)
        {
            writer.Write(e.StartMs.ToString("F3", System.Globalization.CultureInfo.InvariantCulture));
            writer.Write('\t');
            writer.Write(e.EndMs.ToString("F3", System.Globalization.CultureInfo.InvariantCulture));
            writer.Write('\t');
            writer.Write(e.DurationMs.ToString("F3", System.Globalization.CultureInfo.InvariantCulture));
            writer.Write('\t');
            writer.WriteLine(EscapeForTsv(e.Phoneme));
        }
    }

    private static string EscapeForTsv(string phoneme)
    {
        if (string.IsNullOrEmpty(phoneme))
        {
            return phoneme;
        }

        // Spec [output_formats.tsv].escape_tab/newline_in_phoneme.
        if (phoneme.IndexOf('\t') < 0 && phoneme.IndexOf('\n') < 0)
        {
            return phoneme;
        }

        return phoneme.Replace("\t", "\\t").Replace("\n", "\\n");
    }

    // ------------------------------------------------------------------
    // SRT output (docs/spec/phoneme-timing-contract.toml [output_formats.srt])
    // ------------------------------------------------------------------

    /// <summary>
    /// Writes timing entries as SubRip (SRT) subtitle text to the given file.
    /// </summary>
    /// <remarks>
    /// Format (1-indexed cues, <c>HH:MM:SS,mmm</c> timestamps):
    /// <code>
    /// 1
    /// 00:00:00,000 --> 00:00:00,058
    /// ^
    ///
    /// 2
    /// 00:00:00,058 --> 00:00:00,151
    /// k
    /// </code>
    /// </remarks>
    public static void WriteSrt(string filePath, List<PhonemeTimingEntry> entries)
    {
        if (string.IsNullOrWhiteSpace(filePath))
        {
            throw new ArgumentException("File path must not be empty.", nameof(filePath));
        }

        ArgumentNullException.ThrowIfNull(entries);

        // Use BOM-less UTF-8 — SRT players often choke on the BOM and the
        // spec output examples are byte-clean.
        using var writer = ForceLf(new StreamWriter(
            filePath,
            append: false,
            encoding: Utf8NoBom));
        WriteSrtCore(writer, entries);
    }

    /// <summary>
    /// Writes timing entries as SRT subtitle text to the given stream.
    /// </summary>
    public static void WriteSrt(Stream stream, List<PhonemeTimingEntry> entries)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(entries);

        using var writer = ForceLf(new StreamWriter(
            stream,
            encoding: Utf8NoBom,
            leaveOpen: true));
        WriteSrtCore(writer, entries);
    }

    private static void WriteSrtCore(StreamWriter writer, List<PhonemeTimingEntry> entries)
    {
        for (int i = 0; i < entries.Count; i++)
        {
            PhonemeTimingEntry e = entries[i];
            writer.WriteLine((i + 1).ToString(System.Globalization.CultureInfo.InvariantCulture));
            writer.Write(FormatSrtTimestamp(e.StartMs));
            writer.Write(" --> ");
            writer.WriteLine(FormatSrtTimestamp(e.EndMs));
            writer.WriteLine(e.Phoneme);
            writer.WriteLine();
        }
    }

    private static string FormatSrtTimestamp(float ms)
    {
        // Clamp negatives that may have leaked through.
        if (ms < 0f)
        {
            ms = 0f;
        }

        // Half-away-from-zero per docs/spec/phoneme-timing-contract.toml
        // [output_formats.srt].rounding. Math.Round(double) without an explicit
        // mode is MidpointRounding.ToEven, which made this writer emit a
        // timestamp 1 ms earlier than the Rust / Go / C++ / JS runtimes on
        // every .5 boundary (issue #681).
        long total_ms = (long)Math.Round(ms, MidpointRounding.AwayFromZero);
        long hours = total_ms / 3_600_000L;
        long remainder = total_ms % 3_600_000L;
        long minutes = remainder / 60_000L;
        remainder %= 60_000L;
        long seconds = remainder / 1_000L;
        long millis = remainder % 1_000L;
        return string.Format(
            System.Globalization.CultureInfo.InvariantCulture,
            "{0:D2}:{1:D2}:{2:D2},{3:D3}",
            hours, minutes, seconds, millis);
    }
}

// ------------------------------------------------------------------
// JSON serialization support (source-generated, trim-safe)
// ------------------------------------------------------------------

/// <summary>
/// DTO for a single phoneme entry. Snake_case property names match
/// <c>docs/spec/phoneme-timing-contract.toml</c> v1.0
/// (<c>[types.phoneme_timing_info]</c>).
/// </summary>
internal sealed class TimingDto
{
    [JsonPropertyName("phoneme")]
    public string Phoneme { get; set; } = string.Empty;

    [JsonPropertyName("start_ms")]
    public float StartMs { get; set; }

    [JsonPropertyName("end_ms")]
    public float EndMs { get; set; }

    [JsonPropertyName("duration_ms")]
    public float DurationMs { get; set; }
}

/// <summary>
/// DTO for the top-level timing result, matching the spec
/// <c>{phonemes, total_duration_ms, sample_rate}</c>
/// (<c>docs/spec/phoneme-timing-contract.toml [types.timing_result]</c>).
/// </summary>
internal sealed class TimingResultDto
{
    [JsonPropertyName("phonemes")]
    public List<TimingDto> Phonemes { get; set; } = [];

    [JsonPropertyName("total_duration_ms")]
    public double TotalDurationMs { get; set; }

    [JsonPropertyName("sample_rate")]
    public int SampleRate { get; set; }
}

/// <summary>
/// Source-generated JSON serializer context for <see cref="TimingDto"/>
/// and <see cref="TimingResultDto"/>. Ensures trim-safe / AOT-safe
/// serialization without reflection.
/// </summary>
[JsonSerializable(typeof(List<TimingDto>))]
[JsonSerializable(typeof(TimingResultDto))]

// NewLine is pinned to LF. `WriteIndented` writes Environment.NewLine, so on
// Windows the JSON came out CRLF while the contract pins LF and the other five
// runtimes emit LF — measured: WriteJson_EmitsNoCarriageReturn failed on
// windows-latest and passed on macOS, which is why a local run never saw it.
[JsonSourceGenerationOptions(WriteIndented = true, NewLine = "\n")]
internal partial class TimingJsonContext : JsonSerializerContext;
