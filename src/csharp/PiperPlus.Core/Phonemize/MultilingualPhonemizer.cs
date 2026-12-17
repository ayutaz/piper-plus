using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;

namespace PiperPlus.Core.Phonemize;

/// <summary>
/// Phonemizer that handles code-switching between N languages.
/// <para>
/// Segments the input text by language using Unicode ranges, delegates to
/// language-specific phonemizers, and concatenates results in a unified
/// phoneme space.
/// </para>
/// <para>
/// Port of the Python <c>MultilingualPhonemizer</c> in
/// <c>src/python/g2p/piper_plus_g2p/multilingual.py</c>.
/// </para>
/// <para>
/// <b>Thread safety:</b> A single instance may be used from multiple
/// threads concurrently.  The EOS token captured during
/// <see cref="PhonemizeWithProsody"/> is stored in thread-local storage
/// so that each thread's subsequent <see cref="PostProcessIds"/> call
/// sees the correct value.
/// </para>
/// </summary>
public sealed class MultilingualPhonemizer : IPhonemizer
{
    private readonly Dictionary<string, IPhonemizer> _phonemizers;
    private readonly UnicodeLanguageDetector _detector;

    /// <summary>
    /// ZH-EN code-switching dispatch toggle (TICKET-03 §9.0 #2, Issue #384).
    /// Default-on when both "zh" and "en" phonemizers are registered;
    /// flip post-construction via the <see cref="EnableZhEnDispatch"/>
    /// property setter. Marked <c>volatile</c> because the surrounding class
    /// advertises concurrent use; without a memory barrier a writer thread's
    /// update may not be observed by a reader on weak-memory targets such as
    /// ARM64 (review note CS-H3).
    /// </summary>
    private volatile bool _enableZhEnDispatch;

    /// <summary>
    /// Per-thread EOS token captured during <see cref="PhonemizeWithProsody"/>
    /// and read by <see cref="PostProcessIds"/> to determine the correct EOS ID.
    /// Thread-local storage ensures concurrent callers do not interfere.
    /// </summary>
    private readonly ThreadLocal<string> _lastEos = new(() => "$");

    // -----------------------------------------------------------------
    // BOS / EOS token sets
    // -----------------------------------------------------------------

    /// <summary>
    /// Tokens that are stripped from individual Japanese segments.
    /// Includes BOS (^), standard EOS ($, ?), and PUA-mapped question
    /// markers (?!, ?., ?~). Other languages strip only ^ and $
    /// (see <see cref="IsBoundaryToken"/>).
    /// </summary>
    private static readonly HashSet<string> S_bosEosTokens = new()
    {
        "^",        // BOS
        "$",        // EOS (standard)
        "?",        // EOS (question)
        "\uE016",   // ?! (PUA)
        "\uE017",   // ?. (PUA)
        "\uE018",   // ?~ (PUA)
    };

    /// <summary>
    /// Subset of <see cref="S_bosEosTokens"/> that are EOS-like tokens.
    /// Used to track the last EOS seen across segments.
    /// </summary>
    private static readonly HashSet<string> S_eosTokens = new()
    {
        "$",        // EOS (standard)
        "?",        // EOS (question)
        "\uE016",   // ?! (PUA)
        "\uE017",   // ?. (PUA)
        "\uE018",   // ?~ (PUA)
    };

    /// <summary>
    /// Latin-script languages whose segments have their CJK punctuation
    /// rewritten as ASCII before G2P (Issue #823,
    /// <c>docs/spec/cjk-punctuation-contract.toml</c>).
    /// </summary>
    private static readonly HashSet<string> S_latinSegmentLanguages = new()
    {
        "en", "es", "fr", "pt", "pt-PT", "sv",
    };

    /// <summary>
    /// Initializes a new instance of the <see cref="MultilingualPhonemizer"/> class.
    /// Create a new <see cref="MultilingualPhonemizer"/>.
    /// </summary>
    /// <param name="phonemizers">
    /// Map of language code to the corresponding <see cref="IPhonemizer"/>
    /// instance (e.g. <c>{ "ja" => JapanesePhonemizer, "en" => EnglishPhonemizer }</c>).
    /// </param>
    /// <param name="defaultLatinLanguage">
    /// Language code for Latin-script characters (default: "en"). If not
    /// present in <paramref name="phonemizers"/>, falls back to the first
    /// language in the dictionary.
    /// </param>
    /// <exception cref="ArgumentNullException"><paramref name="phonemizers"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="phonemizers"/> is empty.</exception>
    public MultilingualPhonemizer(
        Dictionary<string, IPhonemizer> phonemizers,
        string defaultLatinLanguage = "en")
    {
        _phonemizers = phonemizers ?? throw new ArgumentNullException(nameof(phonemizers));
        if (_phonemizers.Count == 0)
        {
            throw new ArgumentException("At least one phonemizer is required.", nameof(phonemizers));
        }

        // Validate that defaultLatinLanguage is one of the supported
        // languages. If not, fall back to the first language.
        if (!_phonemizers.ContainsKey(defaultLatinLanguage))
        {
            // Pick the first key deterministically
            using Dictionary<string, IPhonemizer>.KeyCollection.Enumerator enumerator = _phonemizers.Keys.GetEnumerator();
            enumerator.MoveNext();
            defaultLatinLanguage = enumerator.Current;
        }

        _detector = new UnicodeLanguageDetector(
            _phonemizers.Keys.ToList(), defaultLatinLanguage);

        // Default-on: enable ZH-EN code-switching when both zh and en are
        // registered. The two-layer model (compile-time + runtime) is
        // unified for C# in the runtime layer because the language is always
        // present at compile time. (TICKET-03 §9.0 #2.)
        _enableZhEnDispatch =
            _phonemizers.ContainsKey("zh") &&
            _phonemizers.ContainsKey("en") &&
            _phonemizers["zh"] is ChinesePhonemizer;
    }

    /// <summary>
    /// Toggle ZH-EN code-switching dispatch.
    /// </summary>
    /// <remarks>
    /// When <c>false</c>, embedded English in Chinese context falls through to
    /// the standard English phonemizer instead of being mapped to Mandarin pinyin.
    /// Default-on when both <c>"zh"</c> (a <see cref="ChinesePhonemizer"/>) and
    /// <c>"en"</c> phonemizers are registered.
    /// </remarks>
    public bool EnableZhEnDispatch
    {
        get => _enableZhEnDispatch;
        set => _enableZhEnDispatch = value;
    }

    /// <summary>
    /// Rewrite CJK punctuation in a Latin-script segment as ASCII
    /// (Issue #823, <c>docs/spec/cjk-punctuation-contract.toml</c>).
    /// <para>
    /// Fullwidth ASCII symbols and digits become their ASCII forms, 、 and 。
    /// (and their halfwidth forms) become <c>,</c> and <c>.</c>, and any other
    /// CJK punctuation becomes a space. Other characters are left as they are.
    /// Port of the Python <c>normalize_cjk_punctuation_for_latin</c>.
    /// </para>
    /// </summary>
    /// <param name="text">Text of a Latin-script segment.</param>
    /// <returns>The rewritten text, or <paramref name="text"/> itself when it has no CJK punctuation.</returns>
    public static string NormalizeCjkPunctuationForLatin(string text)
    {
        ArgumentNullException.ThrowIfNull(text);

        if (!text.Any(UnicodeLanguageDetector.IsCjkPunctuation))
        {
            return text;
        }

        return new string(text.Select(CjkPunctuationToLatin).ToArray());
    }

    private static char CjkPunctuationToLatin(char ch)
    {
        if (!UnicodeLanguageDetector.IsCjkPunctuation(ch))
        {
            return ch;
        }

        if (ch >= '\uFF01' && ch <= '\uFF5E')
        {
            return (char)(ch - 0xFEE0);
        }

        return ch switch
        {
            '\u3001' or '\uFF64' => ',',
            '\u3002' or '\uFF61' => '.',
            _ => ' ',
        };
    }

    /// <inheritdoc />
    public List<string> Phonemize(string text)
    {
        (List<string>? tokens, List<ProsodyInfo?> _) = PhonemizeCore(text);
        return tokens;
    }

    /// <inheritdoc />
    public (List<string> Tokens, List<ProsodyInfo?> Prosody) PhonemizeWithProsody(string text)
    {
        return PhonemizeCore(text);
    }

    /// <inheritdoc />
    /// <remarks>
    /// Returns <c>null</c> --- multilingual models use the phoneme-ID map
    /// from <c>config.json</c>.
    /// </remarks>
    public Dictionary<string, int[]>? GetPhonemeIdMap() => null;

    /// <inheritdoc />
    /// <remarks>
    /// Uses the dynamic EOS token (<see cref="_lastEos"/>) captured on the
    /// current thread during the most recent <see cref="PhonemizeWithProsody"/>
    /// call. Falls back to <c>"$"</c> if the captured token is not in the
    /// phoneme-ID map.
    /// <para>
    /// The layout is the one the training data was written with
    /// (<c>_post_process_ids</c> in
    /// <c>src/python/piper_train/tools/prepare_multilingual_dataset.py</c>):
    /// BOS, PAD, (id, PAD)..., EOS, with no extra PAD after an ID that is
    /// itself PAD (the Japanese pause <c>_</c>). Same as
    /// <see cref="PiperPhonemeConverter.EspeakPostProcessIds"/> but with
    /// dynamic EOS lookup (Issue #1070).
    /// </para>
    /// </remarks>
    public (List<int> Ids, List<ProsodyInfo?> Prosody) PostProcessIds(
        List<int> phonemeIds,
        List<ProsodyInfo?> prosodyFeatures,
        Dictionary<string, int[]> phonemeIdMap)
    {
        // Resolve special token IDs from the phoneme-ID map.
        int[] padIds = phonemeIdMap.TryGetValue("_", out int[]? padArr) ? padArr : [0];
        phonemeIdMap.TryGetValue("^", out int[]? bosIds);

        // Try _lastEos (thread-local) first, fall back to "$"
        if (!phonemeIdMap.TryGetValue(_lastEos.Value!, out int[]? eosIds))
        {
            phonemeIdMap.TryGetValue("$", out eosIds);
        }

        // Step 1: Insert PAD after every phoneme ID that is not itself PAD.
        var paddedIds = new List<int>(phonemeIds.Count * 2);
        var paddedProsody = new List<ProsodyInfo?>(phonemeIds.Count * 2);

        for (int i = 0; i < phonemeIds.Count; i++)
        {
            paddedIds.Add(phonemeIds[i]);
            paddedProsody.Add(prosodyFeatures[i]);

            if (Array.IndexOf(padIds, phonemeIds[i]) >= 0)
            {
                continue;
            }

            paddedIds.AddRange(padIds);
            for (int j = 0; j < padIds.Length; j++)
            {
                paddedProsody.Add(null);
            }
        }

        // Step 2: Wrap with BOS + PAD ... EOS.
        if (bosIds is not null)
        {
            var withBos = new List<int>(bosIds.Length + 1 + paddedIds.Count);
            withBos.AddRange(bosIds);
            withBos.Add(padIds[0]);
            withBos.AddRange(paddedIds);

            var withBosProsody = new List<ProsodyInfo?>(bosIds.Length + 1 + paddedProsody.Count);
            for (int i = 0; i < bosIds.Length + 1; i++)
            {
                withBosProsody.Add(null);
            }

            withBosProsody.AddRange(paddedProsody);

            paddedIds = withBos;
            paddedProsody = withBosProsody;
        }

        if (eosIds is not null)
        {
            paddedIds.AddRange(eosIds);
            for (int i = 0; i < eosIds.Length; i++)
            {
                paddedProsody.Add(null);
            }
        }

        return (paddedIds, paddedProsody);
    }

    // -----------------------------------------------------------------
    // Core implementation
    // -----------------------------------------------------------------

    /// <summary>
    /// Shared implementation for <see cref="Phonemize"/> and
    /// <see cref="PhonemizeWithProsody"/>. Segments the text by language,
    /// delegates to per-language phonemizers, strips BOS/EOS from each
    /// segment, and concatenates the results.
    /// </summary>
    private (List<string> Tokens, List<ProsodyInfo?> Prosody) PhonemizeCore(string text)
    {
        // docs/spec/input-sanitize-contract.toml
        text = TextSanitizer.StripControlChars(text);

        List<(string Lang, string Text)> segments = _detector.SegmentText(text);
        if (segments.Count == 0)
        {
            return (new List<string>(), new List<ProsodyInfo?>());
        }

        var allPhonemes = new List<string>(segments.Count * 50);
        var allProsody = new List<ProsodyInfo?>(segments.Count * 50);
        string lastEos = "$";

        // Pre-compute whether text contains zh segment for ZH-EN dispatch.
        bool hasZhSegment = false;
        if (_enableZhEnDispatch)
        {
            foreach ((string? lang, string _) in segments)
            {
                if (lang == "zh")
                {
                    hasZhSegment = true;
                    break;
                }
            }
        }

        for (int segIdx = 0; segIdx < segments.Count; segIdx++)
        {
            (string? lang, string? segmentText) = segments[segIdx];

            // CJK punctuation is neutral, so it can sit inside a Latin segment;
            // the Latin G2P would delete it and join the words around it
            // (Issue #823, docs/spec/cjk-punctuation-contract.toml).
            if (S_latinSegmentLanguages.Contains(lang))
            {
                segmentText = NormalizeCjkPunctuationForLatin(segmentText);
            }

            // ZH-EN code-switching dispatch: route embedded en (with adjacent
            // zh) through the chinese loanword path. Issue #384, design §2.3.
            //
            // The dispatch goes through the registered ChinesePhonemizer's
            // IChineseG2PEngine so any custom engine (e.g. a NuGet-provided
            // implementation, or a unit-test fake) is honored — the previous
            // form called the static ChineseEmbeddedEnglish.Convert directly,
            // which silently bypassed engine overrides (review feedback CS-H1).
            if (_enableZhEnDispatch && hasZhSegment && lang == "en" &&
                _phonemizers["zh"] is ChinesePhonemizer cp)
            {
                bool prevIsZh = segIdx > 0 && segments[segIdx - 1].Lang == "zh";
                bool nextIsZh = segIdx + 1 < segments.Count && segments[segIdx + 1].Lang == "zh";
                if (prevIsZh || nextIsZh)
                {
                    // Use the prosody-aware variant: each IPA token must carry
                    // ProsodyInfo(a1=tone, a2=1, a3=1) to match Python and avoid
                    // dropping tone information at the ONNX layer (review R-C1).
                    ChineseG2PResult result = cp.Engine.ConvertEmbeddedEnglish(segmentText);
                    int n = result.Phonemes.Count;
                    for (int i = 0; i < n; i++)
                    {
                        var ph = result.Phonemes[i];
                        if (IsBoundaryToken(lang, ph))
                        {
                            if (S_eosTokens.Contains(ph))
                            {
                                lastEos = ph;
                            }

                            continue;
                        }

                        allPhonemes.Add(ph);
                        allProsody.Add(new ProsodyInfo(
                            result.A1[i],
                            result.A2[i],
                            result.A3[i]));
                    }

                    continue;
                }
            }

            if (!_phonemizers.TryGetValue(lang, out IPhonemizer? phonemizer))
            {
                continue;
            }

            (List<string>? phonemes, List<ProsodyInfo?>? prosody) = phonemizer.PhonemizeWithProsody(segmentText);

            // Strip BOS/EOS from individual segments.
            // Track the last EOS token seen (for PostProcessIds).
            for (int i = 0; i < phonemes.Count; i++)
            {
                string ph = phonemes[i];
                if (IsBoundaryToken(lang, ph))
                {
                    if (S_eosTokens.Contains(ph))
                    {
                        lastEos = ph;
                    }

                    continue;
                }

                allPhonemes.Add(ph);
                allProsody.Add(prosody[i]);
            }
        }

        _lastEos.Value = lastEos;
        return (allPhonemes, allProsody);
    }

    /// <summary>
    /// Whether <paramref name="ph"/>, produced for a <paramref name="lang"/>
    /// segment, is a BOS/EOS token to strip.
    /// <para>
    /// Only Japanese ends a sentence with a question-marker EOS ("?", "?!",
    /// ...); in other languages "?" is an ordinary phoneme, as in Python's
    /// <c>MultilingualPhonemizer</c>, and the EOS stays "$".
    /// </para>
    /// </summary>
    private static bool IsBoundaryToken(string lang, string ph) =>
        lang == "ja" ? S_bosEosTokens.Contains(ph) : ph is "^" or "$";
}
