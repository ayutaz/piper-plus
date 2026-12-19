// Assembles the phoneme IDs of --text input that mixes text and [[ phonemes ]].
//
// In its own file, not in Program.cs, so PiperPlus.Cli.Tests can call it
// directly (Issue #1014). Program.cs cannot be source-linked: its Main would
// collide with the test host's entry point.

using System.Collections.Generic;
using System.Linq;
using PiperPlus.Core.Phonemize;

namespace PiperPlus.Cli;

/// <summary>
/// Encodes the segments of <see cref="InlinePhonemeParser.Parse"/> into one
/// phoneme-ID sequence for a single inference.
/// <para>
/// Each segment is framed the way the phonemizer frames text: a text segment
/// through <see cref="PhonemeEncoder.EncodeDirect"/>, a <c>[[ ]]</c> segment
/// through <see cref="RawPhonemeParser.Parse"/> and then the phonemizer's
/// <see cref="IPhonemizer.PostProcessIds"/> (the inter-phoneme PAD of
/// multilingual models). The joined sequence keeps one BOS and one EOS: a
/// segment loses its BOS or EOS at a join only when it has one, and the
/// utterance gets "^" / "$" when no segment supplied them (Issue #1014).
/// </para>
/// </summary>
internal static class InlinePhonemeAssembler
{
    /// <summary>EOS tokens a phonemizer may end a segment with.</summary>
    private static readonly string[] EosTokens =
        ["$", "?", "?!", "?.", "?~", "\uE016", "\uE017", "\uE018"];

    /// <summary>
    /// Encode one --text utterance (or one --streaming sentence): through
    /// <see cref="Encode"/> when it has <c>[[ ]]</c> phonemes, otherwise
    /// <see cref="PhonemeEncoder.EncodeDirect"/>.
    /// </summary>
    /// <param name="text">The text, possibly with <c>[[ ]]</c> phonemes.</param>
    /// <param name="phonemizer">The phonemizer of the text.</param>
    /// <param name="phonemeIdMap">The model's phoneme-ID map.</param>
    /// <returns>The phoneme IDs and the flat prosody array (or <c>null</c>).</returns>
    internal static (long[] PhonemeIds, long[]? ProsodyFlat) EncodeText(
        string text,
        IPhonemizer phonemizer,
        Dictionary<string, int[]> phonemeIdMap)
    {
        List<TextOrPhonemes> segments = InlinePhonemeParser.Parse(text);
        return segments.Any(s => s.IsPhonemes)
            ? Encode(segments, phonemizer, phonemeIdMap)
            : PhonemeEncoder.EncodeDirect(phonemizer, text, phonemeIdMap);
    }

    /// <summary>
    /// Encode text segments with <paramref name="phonemizer"/> and
    /// <c>[[ ]]</c> segments with <see cref="RawPhonemeParser"/>, then join them.
    /// </summary>
    /// <param name="segments">Segments from <see cref="InlinePhonemeParser.Parse"/>.</param>
    /// <param name="phonemizer">The phonemizer of the text segments.</param>
    /// <param name="phonemeIdMap">The model's phoneme-ID map.</param>
    /// <returns>
    /// The phoneme IDs and a flat prosody array (<c>[a1, a2, a3]</c> per ID),
    /// or <c>null</c> prosody when no text segment produced prosody.
    /// </returns>
    internal static (long[] PhonemeIds, long[]? ProsodyFlat) Encode(
        IReadOnlyList<TextOrPhonemes> segments,
        IPhonemizer phonemizer,
        Dictionary<string, int[]> phonemeIdMap)
    {
        long? bos = SingleId(phonemeIdMap, "^");
        long? plainEos = SingleId(phonemeIdMap, "$");
        long? pad = SingleId(phonemeIdMap, "_");
        HashSet<long> eosSet = EosIds(phonemeIdMap);

        var allIds = new List<long>();
        var allProsody = new List<long>();
        bool hasAnyProsody = false;

        // The segments that add phonemes: a whitespace-only text adds none.
        int firstContent = -1;
        int lastContent = -1;
        for (int i = 0; i < segments.Count; i++)
        {
            if (segments[i].IsPhonemes || !string.IsNullOrWhiteSpace(segments[i].Text))
            {
                firstContent = firstContent < 0 ? i : firstContent;
                lastContent = i;
            }
        }

        for (int segIndex = 0; segIndex < segments.Count; segIndex++)
        {
            TextOrPhonemes seg = segments[segIndex];
            bool isFirst = segIndex == 0;
            bool isLast = segIndex == segments.Count - 1;

            long[] segIds;
            long[]? segProsody = null;

            if (seg.IsPhonemes)
            {
                segIds = FrameRawSegment(
                    seg.Text, phonemizer, phonemeIdMap, eosSet, bos, plainEos,
                    atStart: segIndex == firstContent, atEnd: segIndex == lastContent);
            }
            else
            {
                (long[]? ids, long[]? prosody) = PhonemeEncoder.EncodeDirect(
                    phonemizer, seg.Text, phonemeIdMap);
                segIds = ids;
                segProsody = prosody;
                if (prosody != null)
                {
                    hasAnyProsody = true;
                }
            }

            int start = 0;
            int end = segIds.Length;

            // Drop a BOS only where this segment has one; with it goes the PAD
            // after it when the sequence already ends in PAD, so that a
            // multilingual join keeps a single PAD between phonemes.
            if (!isFirst && start < end && segIds[start] == bos)
            {
                start++;
                if (start < end && segIds[start] == pad && allIds.Count > 0 && allIds[^1] == pad)
                {
                    start++;
                }
            }

            // Drop an EOS only where this segment has one.
            if (!isLast && start < end && eosSet.Contains(segIds[end - 1]))
            {
                end--;
            }

            for (int i = start; i < end; i++)
            {
                allIds.Add(segIds[i]);
                if (segProsody != null && (i * 3) + 2 < segProsody.Length)
                {
                    allProsody.Add(segProsody[i * 3]);
                    allProsody.Add(segProsody[(i * 3) + 1]);
                    allProsody.Add(segProsody[(i * 3) + 2]);
                }
                else
                {
                    allProsody.Add(0);
                    allProsody.Add(0);
                    allProsody.Add(0);
                }
            }
        }

        // A [[ ]] segment at either end of a phonemizer that adds no BOS/EOS
        // at the ID level (Japanese) leaves the utterance without one.
        if (bos is long b && (allIds.Count == 0 || allIds[0] != b))
        {
            allIds.Insert(0, b);
            allProsody.InsertRange(0, [0, 0, 0]);
        }

        if (plainEos is long e && (allIds.Count == 0 || !eosSet.Contains(allIds[^1])))
        {
            allIds.Add(e);
            allProsody.AddRange([0, 0, 0]);
        }

        return (allIds.ToArray(), hasAnyProsody ? allProsody.ToArray() : null);
    }

    /// <summary>
    /// Whether a <c>--raw-phonemes</c> line is empty or only white space.
    /// Such a line is no utterance: the CLI skips it and writes nothing, as
    /// the C++ and Python CLIs skip a blank input line (<c>rules.raw</c> and
    /// <c>raw_blank_lines</c> of <c>tests/fixtures/phoneme_input/inline_cases.json</c>).
    /// A line with characters but no known token is not blank: it is the
    /// frame alone (<see cref="EncodeRawLine"/>).
    /// </summary>
    /// <param name="line">One stdin line.</param>
    /// <returns><see langword="true"/> when the line is skipped.</returns>
    internal static bool IsBlankRawLine(string? line) => string.IsNullOrWhiteSpace(line);

    /// <summary>
    /// Encode one <c>--raw-phonemes</c> line as one utterance in the model's
    /// layout, the IDs an input that is only <c>[[ line ]]</c> gets
    /// (<c>rules.raw</c> of <c>tests/fixtures/phoneme_input/inline_cases.json</c>,
    /// Issues #1015, #1088):
    /// <list type="bullet">
    ///   <item>training layout (multilingual): BOS, PAD, (id, PAD)..., <c>$</c>,
    ///         with no extra PAD after an ID that is PAD, as the C++
    ///         <c>phonemes_to_ids</c> writes it. A line's leading <c>^</c> and
    ///         trailing <c>$</c> are dropped first, so the frame does not
    ///         double them (<c>PiperVoice.phonemes_to_ids</c>); a trailing
    ///         <c>?</c> is a phoneme there and stays.</item>
    ///   <item>openjtalk: BOS, ids..., EOS with no PAD. A line that starts
    ///         with <c>^</c> gets no extra BOS, and a line that ends with an
    ///         EOS (<c>$</c>, <c>?</c>, <c>?!</c>, <c>?.</c>, <c>?~</c>) gets
    ///         no extra <c>$</c>.</item>
    /// </list>
    /// A line with no token the map knows is the frame alone, as
    /// <c>PiperVoice</c> gives for <c>[[ line ]]</c>: the CLI synthesizes it.
    /// </summary>
    /// <param name="line">Space-separated phoneme tokens.</param>
    /// <param name="phonemeIdMap">The model's phoneme-ID map.</param>
    /// <param name="trainingLayout">
    /// <see cref="Program.UsesTrainingLayout"/> of the model's config.
    /// </param>
    /// <returns>
    /// The framed IDs; empty only when the map has none of <c>^</c>,
    /// <c>$</c> and a known token.
    /// </returns>
    internal static long[] EncodeRawLine(
        string line,
        Dictionary<string, int[]> phonemeIdMap,
        bool trainingLayout)
    {
        long[] raw = RawPhonemeParser.Parse(line, phonemeIdMap);
        long? bos = SingleId(phonemeIdMap, "^");
        long? plainEos = SingleId(phonemeIdMap, "$");
        var ids = new List<long>((raw.Length * 2) + 3);

        if (trainingLayout)
        {
            raw = TrimUserBosEos(raw, bos, plainEos, atStart: true, atEnd: true);
            long? pad = SingleId(phonemeIdMap, "_");
            if (bos is long b)
            {
                ids.Add(b);
                if (pad is long p)
                {
                    ids.Add(p);
                }
            }

            foreach (long id in raw)
            {
                ids.Add(id);
                if (pad is long p && id != p)
                {
                    ids.Add(p);
                }
            }

            if (plainEos is long e)
            {
                ids.Add(e);
            }

            return ids.ToArray();
        }

        if (bos is long ob && (raw.Length == 0 || raw[0] != ob))
        {
            ids.Add(ob);
        }

        ids.AddRange(raw);

        if (plainEos is long oe && (raw.Length == 0 || !EosIds(phonemeIdMap).Contains(raw[^1])))
        {
            ids.Add(oe);
        }

        return ids.ToArray();
    }

    /// <summary>
    /// Drop a written <c>^</c> at the start and a written <c>$</c> at the end
    /// of phonemes a training-layout frame will wrap in its own BOS / <c>$</c>.
    /// </summary>
    private static long[] TrimUserBosEos(long[] raw, long? bos, long? plainEos, bool atStart, bool atEnd)
    {
        int start = 0;
        int end = raw.Length;
        if (atStart && start < end && raw[start] == bos)
        {
            start++;
        }

        if (atEnd && start < end && raw[end - 1] == plainEos)
        {
            end--;
        }

        return start == 0 && end == raw.Length ? raw : raw[start..end];
    }

    private static long? SingleId(Dictionary<string, int[]> phonemeIdMap, string symbol) =>
        phonemeIdMap.TryGetValue(symbol, out int[]? ids) && ids.Length == 1 ? ids[0] : null;

    private static HashSet<long> EosIds(Dictionary<string, int[]> phonemeIdMap) =>
        new(EosTokens
            .Where(t => phonemeIdMap.TryGetValue(t, out int[]? ids) && ids.Length == 1)
            .Select(t => (long)phonemeIdMap[t][0]));

    /// <summary>
    /// Parse a <c>[[ ]]</c> segment and frame it like a text segment of
    /// <paramref name="phonemizer"/>.
    /// <para>
    /// When the phonemizer frames IDs (BOS, PAD, EOS: the multilingual
    /// training layout), a <c>^</c> that starts the utterance and a <c>$</c>
    /// that ends it are dropped before framing, as
    /// <c>PiperVoice.phonemes_to_ids</c> drops them, so the frame does not
    /// double them.
    /// </para>
    /// </summary>
    private static long[] FrameRawSegment(
        string text,
        IPhonemizer phonemizer,
        Dictionary<string, int[]> phonemeIdMap,
        HashSet<long> eosSet,
        long? bos,
        long? plainEos,
        bool atStart,
        bool atEnd)
    {
        long[] raw = RawPhonemeParser.Parse(text, phonemeIdMap);
        long[] framed = PostProcess(raw, phonemizer, phonemeIdMap);
        if (framed.Length > raw.Length)
        {
            long[] trimmed = TrimUserBosEos(raw, bos, plainEos, atStart, atEnd);
            if (trimmed.Length != raw.Length)
            {
                raw = trimmed;
                framed = PostProcess(raw, phonemizer, phonemeIdMap);
            }
        }

        // MultilingualPhonemizer picks its EOS from the last text it
        // phonemized ("?" after a question). An EOS the framing appended to
        // a [[ ]] segment is the plain one: the segment asks no question,
        // also when its last phoneme is a written "?" (PiperVoice ends
        // "ka? [[ o ? ]]" with "$").
        bool appended = framed.Length > raw.Length;
        if (appended && plainEos is long e && eosSet.Contains(framed[^1]))
        {
            framed[^1] = e;
        }

        return framed;
    }

    private static long[] PostProcess(long[] raw, IPhonemizer phonemizer, Dictionary<string, int[]> phonemeIdMap)
    {
        var rawIds = raw.Select(id => (int)id).ToList();
        var nullProsody = new List<ProsodyInfo?>(new ProsodyInfo?[rawIds.Count]);
        (List<int> framedIds, List<ProsodyInfo?> _) =
            phonemizer.PostProcessIds(rawIds, nullProsody, phonemeIdMap);
        return framedIds.Select(id => (long)id).ToArray();
    }
}
