using PiperPlus.Core.Phonemize;

namespace PiperPlus.Core.Tests;

/// <summary>
/// Unit tests for <see cref="RawPhonemeParser"/>.
/// Covers direct lookup, PUA fallback, unknown-token skipping, edge cases,
/// and argument validation.
/// </summary>
public sealed class RawPhonemeParserTests
{
    // ================================================================
    // Shared phoneme_id_map used by most tests
    // ================================================================
    private static Dictionary<string, int[]> MakeMap() => new()
    {
        ["_"] = [0],
        ["^"] = [1],
        ["$"] = [2],
        ["a"] = [10],
        ["i"] = [11],
        ["k"] = [12],
        ["N"] = [13],
        ["\uE000"] = [17], // a: PUA
        ["\uE00E"] = [30], // ch PUA
        ["\uE019"] = [40], // N_m PUA
    };

    // ================================================================
    // 1. Parse_ValidTokens
    // ================================================================
    [Fact]
    public void Parse_ValidTokens()
    {
        Dictionary<string, int[]> map = MakeMap();

        var result = RawPhonemeParser.Parse("^ a i $", map);

        Assert.Equal([1L, 10L, 11L, 2L], result);
    }

    // ================================================================
    // 2. Parse_PuaFallback
    // ================================================================
    [Fact]
    public void Parse_PuaFallback()
    {
        // Multi-char tokens resolved via OpenJTalkToPiperMapping -> PUA -> map.
        Dictionary<string, int[]> map = MakeMap();

        var result = RawPhonemeParser.Parse("a: ch N_m", map);

        Assert.Equal([17L, 30L, 40L], result);
    }

    // ================================================================
    // 3. Parse_UnknownToken_Skipped
    // ================================================================
    [Fact]
    public void Parse_UnknownToken_Skipped()
    {
        Dictionary<string, int[]> map = MakeMap();

        var result = RawPhonemeParser.Parse("^ xyz $", map);

        // "xyz" is not in the map nor in PUA mapping, so it is skipped.
        Assert.Equal([1L, 2L], result);
    }

    // ================================================================
    // 4. Parse_EmptyString
    // ================================================================
    [Fact]
    public void Parse_EmptyString()
    {
        Dictionary<string, int[]> map = MakeMap();

        var result = RawPhonemeParser.Parse(string.Empty, map);

        Assert.Empty(result);
    }

    // ================================================================
    // 5. Parse_NullString_ReturnsEmpty
    // ================================================================
    [Fact]
    public void Parse_NullString_ReturnsEmpty()
    {
        // The implementation treats null the same as empty/whitespace (returns []).
        Dictionary<string, int[]> map = MakeMap();

        var result = RawPhonemeParser.Parse(null!, map);

        Assert.Empty(result);
    }

    // ================================================================
    // 6. Parse_NullMap_Throws
    // ================================================================
    [Fact]
    public void Parse_NullMap_Throws()
    {
        Assert.Throws<ArgumentNullException>(
            () => RawPhonemeParser.Parse("^ a $", null!));
    }

    // ================================================================
    // 7. Parse_SingleCharTokens
    // ================================================================
    [Fact]
    public void Parse_SingleCharTokens()
    {
        // Single-character tokens are looked up directly in the map.
        Dictionary<string, int[]> map = MakeMap();

        var result = RawPhonemeParser.Parse("a k N", map);

        Assert.Equal([10L, 12L, 13L], result);
    }

    // ================================================================
    // 8. Parse_MixedKnownUnknown
    // ================================================================
    [Fact]
    public void Parse_MixedKnownUnknown()
    {
        // Mix of direct-lookup tokens, PUA tokens, and unknown tokens.
        Dictionary<string, int[]> map = MakeMap();

        var result = RawPhonemeParser.Parse("^ a zzz ch $ qqq i", map);

        // "zzz" and "qqq" are unknown and skipped.
        Assert.Equal([1L, 10L, 30L, 2L, 11L], result);
    }

    // ================================================================
    // 9. Parse_WhitespaceOnlyString_ReturnsEmpty
    // ================================================================
    [Fact]
    public void Parse_WhitespaceOnlyString_ReturnsEmpty()
    {
        Dictionary<string, int[]> map = MakeMap();

        var result = RawPhonemeParser.Parse("   \t  ", map);

        Assert.Empty(result);
    }

    // ================================================================
    // 10. Parse_MultipleSpacesBetweenTokens_Handled
    // ================================================================
    [Fact]
    public void Parse_MultipleSpacesBetweenTokens_Handled()
    {
        // Multiple spaces between tokens should be treated like single spaces.
        Dictionary<string, int[]> map = MakeMap();

        var result = RawPhonemeParser.Parse("^   a    $", map);

        Assert.Equal([1L, 10L, 2L], result);
    }

    // ================================================================
    // 11. Parse_MultiIdPhoneme_AllIdsFlattened
    // ================================================================
    [Fact]
    public void Parse_MultiIdPhoneme_AllIdsFlattened()
    {
        // A phoneme mapped to multiple IDs should produce all IDs in order.
        Dictionary<string, int[]> map = MakeMap();
        map["x"] = [10, 11];

        var result = RawPhonemeParser.Parse("^ x $", map);

        Assert.Equal([1L, 10L, 11L, 2L], result);
    }

    // ================================================================
    // 12. Parse_TokenCase_MustBeExact
    // ================================================================
    [Fact]
    public void Parse_TokenCase_MustBeExact()
    {
        // "a" is in the map but "A" is not — case-sensitive lookup must skip "A".
        Dictionary<string, int[]> map = MakeMap();

        var result = RawPhonemeParser.Parse("a A i", map);

        // "A" is skipped because the map only has lowercase "a".
        Assert.Equal([10L, 11L], result);
    }

    // ================================================================
    // 13. Parse_OrderPreserved
    // ================================================================
    [Fact]
    public void Parse_OrderPreserved()
    {
        // Verify the exact output order matches the input token order.
        Dictionary<string, int[]> map = MakeMap();

        var result = RawPhonemeParser.Parse("$ a ^ a $", map);

        Assert.Equal([2L, 10L, 1L, 10L, 2L], result);
    }

    // ================================================================
    // 14-19. A token the model lacks is split into codepoints (Issue #1014)
    //        -- same rule as C++ parsePhonemeString (#1011)
    // ================================================================
    private static Dictionary<string, int[]> MakeSixLangLikeMap() => new()
    {
        ["_"] = [0],
        ["^"] = [1],
        ["$"] = [2],
        ["d"] = [20],
        ["i"] = [21],
        ["\u02D0"] = [22], // ː
        ["\u0283"] = [23], // ʃ
        ["t"] = [24],
    };

    [Fact]
    public void Parse_PuaSymbolNotInModel_IsSplitIntoCodepoints()
    {
        // "iː" is the Swedish long vowel U+E059 in pua.json; a 6lang model has
        // no such symbol, but it has "i" and "ː" (the English G2P emits both).
        var result = RawPhonemeParser.Parse("d i\u02D0", MakeSixLangLikeMap());

        Assert.Equal([20L, 21L, 22L], result);
    }

    [Fact]
    public void Parse_PuaSymbolInModel_StaysOneSymbol()
    {
        Dictionary<string, int[]> map = MakeSixLangLikeMap();
        map["\uE059"] = [50];

        var result = RawPhonemeParser.Parse("d i\u02D0", map);

        Assert.Equal([20L, 50L], result);
    }

    [Fact]
    public void Parse_UnknownMultiCodepointToken_IsSplitIntoCodepoints()
    {
        // "dt" is neither in the map nor in pua.json: keep the characters the
        // model has rather than drop the whole token.
        var result = RawPhonemeParser.Parse("^ dt $", MakeSixLangLikeMap());

        Assert.Equal([1L, 20L, 24L, 2L], result);
    }

    [Fact]
    public void Parse_SplitToken_SkipsOnlyCodepointsTheModelLacks()
    {
        // "tʃ" maps to U+E054 (absent); "t" and "ʃ" are present, "q" is not.
        var result = RawPhonemeParser.Parse("t\u0283 qd", MakeSixLangLikeMap());

        Assert.Equal([24L, 23L, 20L], result);
    }

    [Fact]
    public void Parse_Pau_IsPad()
    {
        // OpenJTalk's pause, read as "_" like the C++ parser (not as p, a, u).
        var result = RawPhonemeParser.Parse("d pau d", MakeSixLangLikeMap());

        Assert.Equal([20L, 0L, 20L], result);
    }

    [Fact]
    public void Parse_SupplementaryPlaneCodepoint_IsOneSymbol()
    {
        // A split walks codepoints, not UTF-16 units: a surrogate pair is
        // looked up whole.
        Dictionary<string, int[]> map = MakeSixLangLikeMap();
        map["\U0001D400"] = [60];

        var result = RawPhonemeParser.Parse("d\U0001D400", map);

        Assert.Equal([20L, 60L], result);
    }
}
