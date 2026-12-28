// Language codes of --language and of JSONL language_id (Issue #1399, #1019).
//
// The rules every runtime follows:
//   * pt / pt-BR / pt-br read the text in Brazilian Portuguese, pt-PT / pt-pt
//     in European Portuguese ([language_codes] of
//     docs/spec/pt-dialect-contract.toml). No other spelling is a dialect code.
//   * All five take the language ID of "pt": a language_id_map has no
//     dialect keys. The dialect picks the phonemizer only.
//   * A code the model's language_id_map does not have is an error.
//   * A model without a language_id_map warns once for an explicit
//     --language and goes on; --quiet keeps the warning quiet, not an error.
//     A code no G2P of the CLI reads stops text input instead, with one
//     "piper-plus: language_id: unknown-language-code" line and no warning
//     before it (no_map_unknown_text_code).
//   * --language "" is no --language.
//   * The languages of a model are the values of its language_id_map; with
//     no map (an empty one included), [0, num_languages) when num_languages
//     is above 1; otherwise none (language_set / empty_map of
//     docs/spec/cli-flag-contract.toml [language_resolution]).
//   * A JSONL line's "language" is read like --language; its "language_id"
//     wins when it has both (jsonl_language_code).

using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using PiperPlus.Core.Config;

namespace PiperPlus.Cli;

internal static partial class Program
{
    /// <summary>The Portuguese codes that read the text in European Portuguese.</summary>
    private static readonly HashSet<string> S_europeanPortugueseCodes =
        new(StringComparer.Ordinal) { "pt-PT", "pt-pt" };

    /// <summary>The Portuguese codes that read the text in Brazilian Portuguese.</summary>
    private static readonly HashSet<string> S_brazilianPortugueseCodes =
        new(StringComparer.Ordinal) { "pt", "pt-BR", "pt-br" };

    /// <summary>
    /// The codes a G2P of the CLI reads (<see cref="ResolveTextModePhonemizer(string)"/>):
    /// one of these, or a combination of them such as <c>ja-en-pt-PT</c>.
    /// </summary>
    private static readonly HashSet<string> S_g2pCodes =
        new(StringComparer.Ordinal) { "ja", "en", "zh", "ko", "es", "fr", "pt", "pt-BR", "pt-br", "pt-PT", "pt-pt", "sv" };

    /// <summary>
    /// The language of <c>--language</c> as the CLI uses it: the language ID
    /// to pass to the model, and a warning or an error to print.
    /// </summary>
    /// <param name="LanguageId">The ID for the model's <c>lid</c> input.</param>
    /// <param name="Warning">A warning to print once, or <c>null</c>.</param>
    /// <param name="Error">The error to stop on, or <c>null</c>.</param>
    internal readonly record struct CliLanguage(int LanguageId, string? Warning, string? Error);

    /// <summary>
    /// Split a <c>--language</c> code into its languages: <c>ja-en-pt-PT</c>
    /// is <c>ja</c>, <c>en</c>, <c>pt-PT</c>. A Portuguese dialect code
    /// (<c>pt-BR</c>, <c>pt-br</c>, <c>pt-PT</c>, <c>pt-pt</c>) is one
    /// language, not <c>pt</c> and another.
    /// </summary>
    /// <param name="language">A single or combined code.</param>
    /// <returns>The codes, in order.</returns>
    internal static List<string> SplitLanguageCodes(string language)
    {
        string[] parts = language.Split('-');
        var codes = new List<string>(parts.Length);
        int i = 0;
        while (i < parts.Length)
        {
            string dialect = i + 1 < parts.Length && parts[i] == "pt" ? "pt-" + parts[i + 1] : string.Empty;
            if (S_europeanPortugueseCodes.Contains(dialect) || S_brazilianPortugueseCodes.Contains(dialect))
            {
                codes.Add(dialect);
                i += 2;
            }
            else
            {
                codes.Add(parts[i]);
                i++;
            }
        }

        return codes;
    }

    /// <summary>
    /// The key of <paramref name="code"/> in a <c>language_id_map</c> and in
    /// the phonemizers of a <see cref="PiperPlus.Core.Phonemize.MultilingualPhonemizer"/>:
    /// <c>pt</c> for the five Portuguese codes, the code itself otherwise.
    /// </summary>
    /// <param name="code">One language code.</param>
    /// <returns>The key.</returns>
    internal static string LanguageKey(string code) =>
        IsEuropeanPortuguese(code) || S_brazilianPortugueseCodes.Contains(code) ? "pt" : code;

    /// <summary>Whether <paramref name="code"/> reads the text in European Portuguese.</summary>
    /// <param name="code">One language code.</param>
    /// <returns><c>true</c> for <c>pt-PT</c> and <c>pt-pt</c>.</returns>
    internal static bool IsEuropeanPortuguese(string code) => S_europeanPortugueseCodes.Contains(code);

    /// <summary>
    /// The <c>--language</c> the user gave, or <c>null</c> for none:
    /// <c>--language ""</c> is no <c>--language</c>, so the config's default
    /// (automatic detection) applies, with no error and no warning.
    /// </summary>
    /// <param name="given">The value of <c>--language</c>, or <c>null</c>.</param>
    /// <returns><paramref name="given"/>, or <c>null</c> when it is empty.</returns>
    internal static string? ExplicitLanguage(string? given) => string.IsNullOrEmpty(given) ? null : given;

    /// <summary>
    /// Resolve <c>--language</c> against the model's <c>language_id_map</c>.
    /// <list type="bullet">
    ///   <item>With a map, every language of <paramref name="language"/> must
    ///         be in it; the first gives the language ID. Otherwise it is an
    ///         error naming the code and the codes the model has.</item>
    ///   <item>Without a map, an explicit <c>--language</c> gets a warning:
    ///         it picks the phonemizer (an openjtalk model reads the text in
    ///         Japanese whatever it says), but the model takes no language ID.</item>
    ///   <item>Without a config (<c>--test-mode</c> alone) nothing is checked.</item>
    /// </list>
    /// </summary>
    /// <param name="config">The model config, or <c>null</c>.</param>
    /// <param name="language">The code given or defaulted.</param>
    /// <param name="explicitLanguage">Whether <c>--language</c> was given.</param>
    /// <returns>The language ID and what to print.</returns>
    internal static CliLanguage ResolveCliLanguage(PiperConfig? config, string language, bool explicitLanguage)
    {
        if (config is null)
        {
            return new CliLanguage(0, null, null);
        }

        if (config.LanguageIdMap is not { Count: > 0 } map)
        {
            // "(a single-language model)" only when it is one: a map-less
            // config with num_languages above 1 still has several languages.
            string kind = config.NumLanguages is > 1 ? string.Empty : " (a single-language model)";
            if (!explicitLanguage)
            {
                return new CliLanguage(0, null, null);
            }

            // An openjtalk model reads the text in Japanese whatever the code
            // (no_map_openjtalk): its warning must not say the language picks
            // the phonemizer (as the npm package's warning, B-2 / B-3).
            string warning = UsesTrainingLayout(config)
                ? $"--language '{language}' only picks the phonemizer: the model has no language_id_map{kind}, " +
                  "so no language ID is passed."
                : $"--language '{language}' was given, but the model has no language_id_map{kind}, " +
                  "so no language ID is passed; an openjtalk model reads the text in Japanese.";
            return new CliLanguage(0, warning, null);
        }

        // A map may have a combined key of its own.
        if (map.TryGetValue(language, out int whole))
        {
            return new CliLanguage(whole, null, null);
        }

        List<string> codes = SplitLanguageCodes(language);
        foreach (string code in codes)
        {
            if (!map.ContainsKey(LanguageKey(code)))
            {
                return new CliLanguage(0, null, UnknownLanguageMessage(language, map));
            }
        }

        return new CliLanguage(map[LanguageKey(codes[0])], null, null);
    }

    /// <summary>
    /// Whether every language of <paramref name="language"/> is one a G2P of
    /// the CLI reads (<c>ja-en</c> yes, <c>xx</c> / <c>ja-xx</c> / <c>PT-pt</c> no).
    /// </summary>
    /// <param name="language">A single or combined code.</param>
    /// <returns><c>true</c> when a phonemizer can be built for it.</returns>
    internal static bool IsG2pLanguage(string language) =>
        SplitLanguageCodes(language).TrueForAll(S_g2pCodes.Contains);

    /// <summary>
    /// The error of a <c>--language</c> code that no G2P of the CLI reads,
    /// for a model without a <c>language_id_map</c> (an empty one included,
    /// or no config at all): text cannot be read in it, so text input stops
    /// with this one line, exit 1, before inference and with no warning
    /// before it (<c>docs/spec/cli-flag-contract.toml</c>
    /// <c>[language_resolution]</c> <c>no_map_unknown_text_code</c>). With a
    /// map, <see cref="ResolveCliLanguage"/> has already rejected a code the
    /// map lacks. A JSONL <c>phoneme_ids</c> line needs no G2P and is not
    /// stopped by it. Whether a G2P reads the code is judged from the code
    /// alone, whatever the <c>phoneme_type</c>: a map-less openjtalk model
    /// stops on it too (it reads Japanese, <c>no_map_openjtalk</c>, only for
    /// a code a G2P reads).
    /// </summary>
    /// <param name="config">The model config, or <c>null</c>.</param>
    /// <param name="language">The code given or defaulted.</param>
    /// <returns>The one line, or <c>null</c> when the code can be read.</returns>
    internal static string? NoMapUnknownTextCodeError(PiperConfig? config, string language)
    {
        if (config?.LanguageIdMap is { Count: > 0 } || IsG2pLanguage(language))
        {
            return null;
        }

        return $"piper-plus: language_id: unknown-language-code ('{language}' is not a language any G2P of this CLI reads "
            + "and the model has no language_id_map; available: ja, en, zh, ko, es, fr, pt (also as pt-BR, pt-br, pt-PT, pt-pt), sv, "
            + "or a combination such as ja-en)";
    }

    /// <summary>
    /// The <c>language_id</c> of a JSONL line as the CLI uses it: the ID to
    /// feed (<c>null</c> for the CLI default), and a warning or an error.
    /// </summary>
    /// <param name="LanguageId">The ID for the model's <c>lid</c> input, or <c>null</c> for the CLI default.</param>
    /// <param name="Warning">A warning to print once, or <c>null</c>.</param>
    /// <param name="Error">The error to stop on, or <c>null</c>.</param>
    internal readonly record struct JsonlLanguage(int? LanguageId, string? Warning, string? Error);

    /// <summary>
    /// Resolve the <c>language_id</c> of a JSONL line (already checked by
    /// <see cref="JsonlIdParser"/>: a JSON integer &gt;= 0, or <c>null</c>)
    /// against the model's config, by the rules of <c>--language</c>
    /// (<c>docs/spec/cli-flag-contract.toml</c> <c>[language_resolution]</c>):
    /// <list type="bullet">
    ///   <item>With a <c>language_id_map</c>, an ID the map does not have is
    ///         an error (Issue #1019); one it has is fed as it is.</item>
    ///   <item>Without a map and with <c>num_languages</c> at most 1 (or
    ///         none), the model takes no language ID: a warning, and the
    ///         CLI default (0) is fed, as for <c>--language</c>.</item>
    ///   <item>Without a map and with <c>num_languages</c> N above 1, an ID
    ///         in [0, N) is fed as it is; one outside is an error, as an ID
    ///         a map does not have is.</item>
    ///   <item>Without a config or without an ID, nothing is checked.</item>
    /// </list>
    /// </summary>
    /// <param name="config">The model config, or <c>null</c>.</param>
    /// <param name="languageId">The line's <c>language_id</c>, or <c>null</c>.</param>
    /// <returns>The ID to feed and what to print.</returns>
    internal static JsonlLanguage ResolveJsonlLanguageId(PiperConfig? config, int? languageId)
    {
        if (languageId is not { } id || config is null)
        {
            return new JsonlLanguage(languageId, null, null);
        }

        if (config.LanguageIdMap is not { Count: > 0 } map)
        {
            if (config.NumLanguages is > 1 and int languages)
            {
                // A numeric id outside the model's languages is the same
                // error as with a map ([language_resolution] unknown_code).
                return id < languages
                    ? new JsonlLanguage(id, null, null)
                    : new JsonlLanguage(
                        null,
                        null,
                        string.Create(
                            CultureInfo.InvariantCulture,
                            $"piper-plus: language_id: out-of-range (language_id {id}: the model has no language_id_map and " +
                            $"num_languages is {languages}, so the ID must be in [0, {languages}))"));
            }

            return new JsonlLanguage(
                null,
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"language_id {id} is ignored: the model has no language_id_map " +
                    $"(a single-language model), so no language ID is passed."),
                null);
        }

        if (map.ContainsValue(id))
        {
            return new JsonlLanguage(id, null, null);
        }

        return new JsonlLanguage(
            null,
            null,
            string.Create(
                CultureInfo.InvariantCulture,
                $"piper-plus: language_id: out-of-range (language_id {id}: the model's language_id_map has " +
                $"{string.Join(", ", map.OrderBy(kv => kv.Value).Select(kv => $"{kv.Key}={kv.Value}"))})"));
    }

    /// <summary>
    /// Resolve a JSONL line's <c>language_id</c> and <c>"language"</c> code
    /// (<c>docs/spec/cli-flag-contract.toml</c> <c>[language_resolution]</c>
    /// <c>jsonl_language_code</c>, the canonical
    /// <c>piper_train.infer_onnx.resolve_jsonl_language_ids</c>):
    /// <list type="bullet">
    ///   <item>A <c>language_id</c> wins: <see cref="ResolveJsonlLanguageId"/>.</item>
    ///   <item>No code, or <c>""</c>: nothing is given (the CLI default).</item>
    ///   <item>With a <c>language_id_map</c>, the code is read like
    ///         <c>--language</c> of one language: a key of the map (the five
    ///         Portuguese codes take the id of <c>pt</c>) gives its id; a
    ///         code the map lacks, or a combination such as <c>ja-en</c>
    ///         (it names no single id), is
    ///         <c>piper-plus: language_id: unknown-language-code</c>.</item>
    ///   <item>Without a map (an empty one included), a warning and the CLI
    ///         default (0) is fed, whatever the code, for a
    ///         <c>phoneme_ids</c> line (it needs no G2P). A <c>"text"</c>
    ///         line (<paramref name="textLine"/>) goes through a G2P: a code
    ///         none reads stops it with
    ///         <see cref="NoMapUnknownTextCodeError"/>, as <c>--language</c>
    ///         does (<c>no_map_unknown_text_code</c>); a code one reads warns.</item>
    ///   <item>Without a config (<c>--test-mode</c> alone), nothing is checked.</item>
    /// </list>
    /// </summary>
    /// <param name="config">The model config, or <c>null</c>.</param>
    /// <param name="languageId">The line's <c>language_id</c>, or <c>null</c>.</param>
    /// <param name="language">The line's <c>"language"</c>, or <c>null</c>.</param>
    /// <param name="textLine">Whether the line has a <c>"text"</c> to read (after control characters are removed).</param>
    /// <returns>The ID to feed and what to print.</returns>
    internal static JsonlLanguage ResolveJsonlLanguage(PiperConfig? config, int? languageId, string? language, bool textLine = false)
    {
        if (languageId is not null || string.IsNullOrEmpty(language) || config is null)
        {
            return ResolveJsonlLanguageId(config, languageId);
        }

        if (config.LanguageIdMap is not { Count: > 0 } map)
        {
            if (textLine && NoMapUnknownTextCodeError(config, language) is { } unreadable)
            {
                return new JsonlLanguage(null, null, unreadable);
            }

            return new JsonlLanguage(
                null,
                $"language '{language}' is ignored: the model has no language_id_map, so no language ID is passed.",
                null);
        }

        if (SplitLanguageCodes(language).Count == 1 && map.TryGetValue(LanguageKey(language), out int id))
        {
            return new JsonlLanguage(id, null, null);
        }

        return new JsonlLanguage(null, null, UnknownLanguageMessage(language, map));
    }

    /// <summary>
    /// The language whose G2P reads a JSONL text line, or <c>null</c> for
    /// the run's <c>--language</c> (<c>docs/spec/cli-flag-contract.toml</c>
    /// <c>[language_resolution]</c> <c>jsonl_text_line</c>). Called after
    /// <see cref="ResolveJsonlLanguage"/> has accepted the line.
    /// <list type="bullet">
    ///   <item>A <c>language_id</c> wins: with a map, the map's code for that
    ///         id (several codes of one id: the first in ordinal order), so
    ///         a pt-PT <c>"language"</c> beside it is lost; without a map the
    ///         id names no code and the line follows <c>--language</c>.</item>
    ///   <item>Else the line's <c>"language"</c>, read as <c>--language</c>
    ///         of that code reads the text (pt-PT keeps its dialect).</item>
    ///   <item>Else <c>null</c>: <c>--language</c>.</item>
    /// </list>
    /// </summary>
    /// <param name="config">The model config, or <c>null</c>.</param>
    /// <param name="languageId">The line's <c>language_id</c>, or <c>null</c>.</param>
    /// <param name="language">The line's <c>"language"</c>, or <c>null</c>.</param>
    /// <returns>The code for <see cref="ResolveTextModePhonemizer(string, PiperConfig)"/>, or <c>null</c>.</returns>
    internal static string? JsonlTextLineLanguage(PiperConfig? config, int? languageId, string? language)
    {
        if (languageId is { } id)
        {
            return config?.LanguageIdMap is { Count: > 0 } map
                ? map.Where(kv => kv.Value == id).Select(kv => kv.Key).Order(StringComparer.Ordinal).FirstOrDefault()
                : null;
        }

        return string.IsNullOrEmpty(language) ? null : language;
    }

    private static string UnknownLanguageMessage(string language, Dictionary<string, int> map)
    {
        IEnumerable<string> available = map.OrderBy(kv => kv.Value)
            .ThenBy(kv => kv.Key, StringComparer.Ordinal)
            .Select(kv => kv.Key);
        string dialects = map.ContainsKey("pt") ? " (pt also as pt-BR, pt-br, pt-PT, pt-pt)" : string.Empty;
        return $"piper-plus: language_id: unknown-language-code ('{language}' is not in the model's language_id_map; "
            + $"available: {string.Join(", ", available)}{dialects})";
    }
}
