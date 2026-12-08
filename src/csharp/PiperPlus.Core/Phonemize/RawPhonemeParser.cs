using System.Text;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using PiperPlus.Core.Mapping;

namespace PiperPlus.Core.Phonemize;

/// <summary>
/// Parses raw phoneme strings (from <c>--raw-phonemes</c> mode) into phoneme IDs
/// using the model's <c>phoneme_id_map</c>.
/// <para>
/// Input format: space-separated phoneme tokens, e.g. <c>"^ k o N_m p o $"</c>.
/// Supports both single-character tokens (looked up directly in the map) and
/// multi-character tokens such as PUA names (<c>a:</c>, <c>N_m</c>, etc.) which
/// are resolved via <see cref="OpenJTalkToPiperMapping"/>.
/// </para>
/// <para>
/// Mirrors the C++ <c>parsePhonemeString()</c> in <c>phoneme_parser.cpp</c>
/// combined with <c>phonemes_to_ids()</c> in <c>phoneme_ids.cpp</c>.
/// </para>
/// </summary>
public static class RawPhonemeParser
{
    private static ILogger logger = NullLogger.Instance;

    /// <summary>
    /// Replace the default (no-op) logger used for unknown-token warnings.
    /// Call once at application startup; not required for correct operation.
    /// </summary>
    public static void SetLogger(ILogger logger)
    {
        RawPhonemeParser.logger = logger ?? NullLogger.Instance;
    }

    /// <summary>
    /// Convert a space-separated phoneme string to an array of phoneme IDs.
    /// <para>
    /// Resolution order for each token:
    /// <list type="number">
    ///   <item>Direct lookup in <paramref name="phonemeIdMap"/> (handles single-char
    ///         tokens and pre-mapped PUA characters).</item>
    ///   <item><c>"pau"</c> (OpenJTalk's pause) is read as <c>"_"</c>.</item>
    ///   <item>PUA mapping via <see cref="OpenJTalkToPiperMapping.TokenToChar"/>
    ///         (handles multi-character names such as <c>"a:"</c> or <c>"N_ng"</c>),
    ///         when the model has that PUA symbol.</item>
    ///   <item>Otherwise a token of several codepoints is split, with a warning,
    ///         and each codepoint is looked up on its own; a codepoint the
    ///         model lacks is skipped with a warning. The PUA table holds every
    ///         language's tokens, so a 6lang model given <c>"iː"</c> (the Swedish
    ///         U+E059) reads <c>"i"</c> and <c>"ː"</c>, as its English G2P emits
    ///         them. Same rule as the C++ <c>parsePhonemeString()</c> (Issue #1011,
    ///         #1014).</item>
    /// </list>
    /// </para>
    /// </summary>
    /// <param name="phonemeString">
    /// Space-separated phoneme tokens.
    /// May be empty or <c>null</c>, in which case an empty array is returned.
    /// </param>
    /// <param name="phonemeIdMap">
    /// Mapping from phoneme token strings to integer ID arrays, typically from
    /// <c>config.json</c>.
    /// </param>
    /// <returns>Flat array of phoneme IDs suitable for ONNX inference input.</returns>
    public static long[] Parse(string? phonemeString, Dictionary<string, int[]> phonemeIdMap)
    {
        ArgumentNullException.ThrowIfNull(phonemeIdMap);

        if (string.IsNullOrWhiteSpace(phonemeString))
        {
            return [];
        }

        var tokens = phonemeString.Split(' ', StringSplitOptions.RemoveEmptyEntries);

        // Estimate: each space-separated token maps to ~1-2 IDs
        var result = new List<long>(tokens.Length * 2);

        foreach (var token in tokens)
        {
            // 1. Direct lookup -- covers single-char phonemes ("a", "k", "^", "$", etc.)
            //    and pre-encoded PUA characters ("\uE000" etc.) passed directly.
            if (phonemeIdMap.TryGetValue(token, out var ids))
            {
                AddAll(result, ids);
                continue;
            }

            // 2. OpenJTalk's pause marker.
            if (token == "pau" && phonemeIdMap.TryGetValue("_", out var padIds))
            {
                AddAll(result, padIds);
                continue;
            }

            // 3. Multi-char token -> PUA mapping (e.g. "a:" -> '\uE000', "N_m" -> '\uE019'),
            //    when the model has that PUA symbol.
            //    MapToken returns a cached string (no allocation) when the token is known.
            var mapped = OpenJTalkToPiperMapping.MapToken(token);
            bool isPuaToken = !ReferenceEquals(mapped, token);
            if (isPuaToken && phonemeIdMap.TryGetValue(mapped, out var puaIds))
            {
                AddAll(result, puaIds);
                continue;
            }

            // 4. Split into codepoints and look each up, rather than drop the token.
            //    pua.json matches tokens of every language ("iː" is the Swedish
            //    U+E059), so a model without that symbol gets the characters.
            int codepointCount = CountCodepoints(token);
            if (codepointCount == 1)
            {
                logger.LogWarning("Raw phoneme parser: unknown token '{Token}' (skipped)", token);
                continue;
            }

            if (isPuaToken)
            {
                logger.LogWarning(
                    "Raw phoneme parser: phoneme '{Token}' (U+{Codepoint:X4}) is not in the model's " +
                    "phoneme_id_map; reading it as {Count} separate symbols",
                    token,
                    (int)mapped[0],
                    codepointCount);
            }
            else
            {
                logger.LogWarning(
                    "Raw phoneme parser: phoneme '{Token}' is not a known multi-character phoneme; " +
                    "reading it as {Count} separate symbols",
                    token,
                    codepointCount);
            }

            foreach (Rune rune in token.EnumerateRunes())
            {
                string symbol = rune.ToString();
                if (phonemeIdMap.TryGetValue(symbol, out var runeIds))
                {
                    AddAll(result, runeIds);
                }
                else
                {
                    logger.LogWarning(
                        "Raw phoneme parser: unknown symbol '{Symbol}' in '{Token}' (skipped)",
                        symbol,
                        token);
                }
            }
        }

        return result.ToArray();
    }

    private static void AddAll(List<long> result, int[] ids)
    {
        foreach (var id in ids)
        {
            result.Add(id);
        }
    }

    private static int CountCodepoints(string token)
    {
        int count = 0;
        foreach (Rune _ in token.EnumerateRunes())
        {
            count++;
        }

        return count;
    }
}
