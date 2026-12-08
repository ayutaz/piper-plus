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
        long? bos = phonemeIdMap.TryGetValue("^", out int[]? bosIds) && bosIds.Length == 1
            ? bosIds[0] : null;
        long? plainEos = phonemeIdMap.TryGetValue("$", out int[]? eosIds) && eosIds.Length == 1
            ? eosIds[0] : null;
        long? pad = phonemeIdMap.TryGetValue("_", out int[]? padIds) && padIds.Length == 1
            ? padIds[0] : null;
        var eosSet = new HashSet<long>(
            EosTokens
                .Where(t => phonemeIdMap.TryGetValue(t, out int[]? ids) && ids.Length == 1)
                .Select(t => (long)phonemeIdMap[t][0]));

        var allIds = new List<long>();
        var allProsody = new List<long>();
        bool hasAnyProsody = false;

        for (int segIndex = 0; segIndex < segments.Count; segIndex++)
        {
            TextOrPhonemes seg = segments[segIndex];
            bool isFirst = segIndex == 0;
            bool isLast = segIndex == segments.Count - 1;

            long[] segIds;
            long[]? segProsody = null;

            if (seg.IsPhonemes)
            {
                segIds = FrameRawSegment(seg.Text, phonemizer, phonemeIdMap, eosSet, plainEos);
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
    /// Parse a <c>[[ ]]</c> segment and frame it like a text segment of
    /// <paramref name="phonemizer"/>.
    /// </summary>
    private static long[] FrameRawSegment(
        string text,
        IPhonemizer phonemizer,
        Dictionary<string, int[]> phonemeIdMap,
        HashSet<long> eosSet,
        long? plainEos)
    {
        long[] raw = RawPhonemeParser.Parse(text, phonemeIdMap);
        var rawIds = raw.Select(id => (int)id).ToList();
        var nullProsody = new List<ProsodyInfo?>(new ProsodyInfo?[rawIds.Count]);

        (List<int> framedIds, List<ProsodyInfo?> _) =
            phonemizer.PostProcessIds(rawIds, nullProsody, phonemeIdMap);
        long[] framed = framedIds.Select(id => (long)id).ToArray();

        // MultilingualPhonemizer picks its EOS from the last text it
        // phonemized ("?" after a question). An EOS the framing appended to
        // a [[ ]] segment is the plain one: the segment asks no question.
        bool appended = framed.Length > raw.Length;
        bool userEnded = raw.Length > 0 && eosSet.Contains(raw[^1]);
        if (appended && !userEnded && plainEos is long e && eosSet.Contains(framed[^1]))
        {
            framed[^1] = e;
        }

        return framed;
    }
}
