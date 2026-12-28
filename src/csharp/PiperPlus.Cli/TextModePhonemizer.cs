// --text mode phonemizer selection for the CLI.
//
// In its own file, not in Program.cs, so PiperPlus.Cli.Tests can source-link
// it and compare the phonemes a CLI user gets with the Python golden
// (G2pGoldenParityTests). Program.cs cannot be source-linked: its Main would
// collide with the test host's entry point. Same pattern as FatalDiagnostics.cs.

using System;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.Linq;
using PiperPlus.Core.Config;
using PiperPlus.Core.Phonemize;

namespace PiperPlus.Cli;

internal static partial class Program
{
    /// <summary>
    /// The language --text mode reads a text in when <c>--language</c> is
    /// omitted (Issue #1070).
    /// <list type="bullet">
    ///   <item>A config whose <c>language_id_map</c> has more than one
    ///         language: all of them as a combined code, so that
    ///         <see cref="MultilingualPhonemizer"/> reads the text and writes
    ///         the IDs the model was trained on. <c>ja</c> comes first when the
    ///         map has it, the others follow in ID order: the first language
    ///         gives the language ID, which was <c>ja</c>'s before.</item>
    ///   <item>A <c>language_id_map</c> with one language: that language.</item>
    ///   <item>No <c>language_id_map</c> (absent or <c>{}</c>) on a
    ///         <c>multilingual</c> config (or one without <c>phoneme_type</c>):
    ///         <c>ja-en-zh-es-fr-pt</c>; on a <c>bilingual</c> config:
    ///         <c>ja-en</c> (<see cref="NoMapLanguageSet"/>, #1442). The
    ///         config's <c>language</c> block (<c>en_GB</c>, ...) is not read.</item>
    ///   <item>An openjtalk config without a <c>language_id_map</c>, or no
    ///         config (<c>--test-mode</c>): <c>ja</c>, the earlier default.</item>
    /// </list>
    /// An explicit <c>--language</c> is used as given; without a map a single
    /// code keeps the default languages and picks the rules of Latin-script
    /// text (<see cref="NoMapLanguageSet"/>). For an openjtalk model
    /// the code only gives the language ID: its text is always read with
    /// <see cref="JapanesePhonemizer"/> (<see cref="ResolveTextModePhonemizer(string, PiperConfig)"/>).
    /// </summary>
    /// <param name="config">The model config, or <c>null</c>.</param>
    /// <returns>A language code for <see cref="ResolveTextModePhonemizer"/>.</returns>
    internal static string DefaultTextLanguage(PiperConfig? config)
    {
        if (config?.LanguageIdMap is not { Count: > 0 } map)
        {
            return NoMapDefaultLanguages(config) is { } languages ? string.Join('-', languages) : "ja";
        }

        return string.Join(
            '-',
            map.OrderBy(kv => kv.Key == "ja" ? 0 : 1)
                .ThenBy(kv => kv.Value)
                .ThenBy(kv => kv.Key, StringComparer.Ordinal)
                .Select(kv => kv.Key));
    }

    /// <summary>
    /// The languages a config without a <c>language_id_map</c> reads text
    /// over, and the one that reads Latin-script text (#1442), as the Python
    /// runtime's <c>PiperVoice._multilingual_languages</c> /
    /// <c>_latin_language</c> (<c>tests/fixtures/config/config_interpretation_cases.json</c>
    /// <c>default_languages</c>).
    /// </summary>
    /// <param name="Languages">The languages of the <see cref="MultilingualPhonemizer"/>.</param>
    /// <param name="LatinLanguage">The language that reads Latin-script text.</param>
    internal readonly record struct NoMapLanguages(IReadOnlyList<string> Languages, string LatinLanguage);

    /// <summary>The languages a <c>multilingual</c> model without a <c>language_id_map</c> was trained on.</summary>
    private static readonly string[] S_noMapMultilingualLanguages = ["ja", "en", "zh", "es", "fr", "pt"];

    /// <summary>The languages of a <c>bilingual</c> model without a <c>language_id_map</c>.</summary>
    private static readonly string[] S_noMapBilingualLanguages = ["ja", "en"];

    /// <summary>
    /// The default languages of a config without a <c>language_id_map</c>
    /// (absent or <c>{}</c>): <c>ja en zh es fr pt</c> for
    /// <c>multilingual</c> (or no <c>phoneme_type</c>), <c>ja en</c> for
    /// <c>bilingual</c>, whatever its <c>language</c> block says;
    /// <c>null</c> for an openjtalk config, a config with a map, or none.
    /// </summary>
    private static string[]? NoMapDefaultLanguages(PiperConfig? config)
    {
        if (config is null || config.LanguageIdMap is { Count: > 0 } || !UsesTrainingLayout(config))
        {
            return null;
        }

        return config.PhonemeType == "bilingual" ? S_noMapBilingualLanguages : S_noMapMultilingualLanguages;
    }

    /// <summary>
    /// The single codes a config without a <c>language_id_map</c> is read
    /// over its default languages for (<see cref="NoMapLanguageSet"/>): the
    /// default languages, the Portuguese dialect codes and <c>sv</c>.
    /// </summary>
    private static readonly HashSet<string> S_noMapSetCodes =
        new(StringComparer.Ordinal) { "ja", "en", "zh", "es", "fr", "pt", "pt-BR", "pt-br", "pt-PT", "pt-pt", "sv" };

    /// <summary>
    /// The languages --text mode reads a config without a
    /// <c>language_id_map</c> over for the code <paramref name="language"/>,
    /// or <c>null</c> when the code picks its phonemizer as for any other
    /// config (<see cref="ResolveTextModePhonemizer(string)"/>).
    /// <list type="bullet">
    ///   <item>The default code (<see cref="DefaultTextLanguage"/>, no
    ///         <c>--language</c>): the default languages, Latin text in
    ///         English.</item>
    ///   <item>A code of a default language, a Portuguese code or <c>sv</c>
    ///         on a <c>multilingual</c> config: the default languages, Latin
    ///         text with that code's rules (<c>pt</c> / <c>pt-BR</c> /
    ///         <c>pt-br</c> Brazilian Portuguese). <c>pt-PT</c> / <c>pt-pt</c>
    ///         read Portuguese as European Portuguese (listed as
    ///         <c>pt-PT</c>). <c>sv</c> adds <c>sv</c>: without the code it is
    ///         not added, as the per-word Swedish detection would re-read Latin
    ///         words such as "och" on the 6-language models.</item>
    ///   <item>Those codes on a <c>bilingual</c> config: <c>ja en</c>, Latin
    ///         text in English; no other language is added.</item>
    /// </list>
    /// As the Python runtime's <c>PiperVoice._multilingual_languages</c> /
    /// <c>_latin_language</c>: the Latin language is the code's when it is
    /// one of the languages and reads Latin-script text
    /// (<see cref="S_noMapLatinCodes"/>), else English. <c>ko</c> and
    /// combined codes keep their own phonemizers (<c>null</c>).
    /// </summary>
    /// <param name="config">The model config, or <c>null</c>.</param>
    /// <param name="language">The code given or defaulted.</param>
    /// <returns>The languages and the Latin language, or <c>null</c>.</returns>
    internal static NoMapLanguages? NoMapLanguageSet(PiperConfig? config, string language)
    {
        if (NoMapDefaultLanguages(config) is not { } languages)
        {
            return null;
        }

        if (language == string.Join('-', languages))
        {
            return new NoMapLanguages(languages, "en");
        }

        if (!S_noMapSetCodes.Contains(language))
        {
            return null;
        }

        string code = IsEuropeanPortuguese(language) ? "pt-PT" : LanguageKey(language);
        string[] set = languages;
        if (config!.PhonemeType != "bilingual")
        {
            set = code switch
            {
                "sv" => [.. languages, "sv"],
                "pt-PT" => [.. languages.Select(l => l == "pt" ? "pt-PT" : l)],
                _ => languages,
            };
        }

        return new NoMapLanguages(set, set.Contains(code) && S_noMapLatinCodes.Contains(code) ? code : "en");
    }

    /// <summary>
    /// The codes whose rules read Latin-script text when given
    /// (<see cref="NoMapLanguageSet"/>): the Latin-script languages of the
    /// Python runtime (<c>_LATIN_LANGUAGES</c>) and <c>pt-PT</c>. Under
    /// <c>ja</c> / <c>zh</c> Latin text stays English: the Japanese G2P drops
    /// it and the Chinese one would lose the ZH-EN loanword reading (the
    /// fixture does not pin <c>ja</c>).
    /// </summary>
    private static readonly HashSet<string> S_noMapLatinCodes =
        new(StringComparer.Ordinal) { "en", "es", "fr", "pt", "pt-PT", "sv" };

    /// <summary>
    /// Whether the model was trained on the layout of <c>_post_process_ids</c>
    /// (<c>src/python/piper_train/tools/prepare_multilingual_dataset.py</c>):
    /// BOS, PAD, (id, PAD)..., EOS, with no extra PAD after an ID that is
    /// itself PAD and the sentence's EOS (<c>?</c> for a Japanese question).
    /// <para>
    /// The model decides it, not <c>--language</c>, as in the C++ runtime
    /// (<c>phonemeIdConfigFor</c> in <c>src/cpp/piper.hpp</c>, Issue #1067):
    /// every <c>phoneme_type</c> but <c>openjtalk</c> (<c>multilingual</c>,
    /// <c>bilingual</c>, or none) has it. An openjtalk model takes the
    /// phonemes as the Japanese phonemizer writes them (<c>^ ... $</c>, no
    /// PAD). Without a config (<c>--test-mode</c>) the phonemizer's own
    /// layout is kept.
    /// </para>
    /// </summary>
    /// <param name="config">The model config, or <c>null</c>.</param>
    /// <returns><c>true</c> for the training layout.</returns>
    internal static bool UsesTrainingLayout(PiperConfig? config) =>
        config is not null && config.PhonemeType != "openjtalk";

    /// <summary>
    /// Resolve the --text mode phonemizer for <paramref name="language"/> and
    /// the model of <paramref name="config"/> (Issue #1070).
    /// <para>
    /// An openjtalk model reads the whole text with
    /// <see cref="JapanesePhonemizer"/> whatever <paramref name="language"/>
    /// and its <c>language_id_map</c> / <c>num_languages</c> say: no language
    /// detection and no PAD, as the Python runtime does
    /// (<c>docs/spec/inference-input-contract.toml</c> <c>[phoneme_type]</c>,
    /// <c>phonemizer_depends_on = "phoneme_type"</c>).
    /// </para>
    /// <para>
    /// A <c>multilingual</c> / <c>bilingual</c> model without a
    /// <c>language_id_map</c> is read over its default languages for the
    /// default code and for an explicit code of one language, Latin text with
    /// that code's rules (<see cref="NoMapLanguageSet"/>, #1442).
    /// </para>
    /// <para>
    /// For the other models <paramref name="language"/> picks the G2P only;
    /// the model decides how
    /// the phonemes become IDs (<see cref="UsesTrainingLayout"/>). A
    /// phonemizer that writes its own BOS/EOS and no PAD (Japanese, Korean)
    /// is put in a <see cref="MultilingualPhonemizer"/> of that one language
    /// for a model trained on the training layout: it reads the whole text
    /// with the same G2P, drops the BOS/EOS and keeps the sentence's EOS, and
    /// writes the IDs in that layout.
    /// </para>
    /// </summary>
    /// <param name="language">Language code (single or combined).</param>
    /// <param name="config">The model config, or <c>null</c>.</param>
    /// <returns>An <see cref="IPhonemizer"/> instance.</returns>
    /// <exception cref="NotSupportedException">When the language or its dependencies are unavailable.</exception>
    [RequiresUnreferencedCode(
        "G2P engine types are resolved via reflection. When publishing trimmed, " +
        "ensure DotNetG2PEngine is preserved.")]
    internal static IPhonemizer ResolveTextModePhonemizer(string language, PiperConfig? config)
    {
        if (config is not null && !UsesTrainingLayout(config))
        {
            return ResolveSingleLanguagePhonemizer("ja");
        }

        if (NoMapLanguageSet(config, language) is { } noMap)
        {
            var phonemizers = new Dictionary<string, IPhonemizer>();
            foreach (string code in noMap.Languages)
            {
                // pt-PT is registered under pt, the code the language
                // detector gives Latin text (LanguageKey).
                phonemizers[LanguageKey(code)] = ResolveSingleLanguagePhonemizer(code);
            }

            return new MultilingualPhonemizer(phonemizers, LanguageKey(noMap.LatinLanguage));
        }

        IPhonemizer phonemizer = ResolveTextModePhonemizer(language);
        if (phonemizer is MultilingualPhonemizer || config is null)
        {
            return phonemizer;
        }

        return new MultilingualPhonemizer(
            new Dictionary<string, IPhonemizer> { [LanguageKey(language)] = phonemizer },
            LanguageKey(language));
    }

    /// <summary>
    /// Resolve an <see cref="IPhonemizer"/> for the given language in --text mode.
    /// <para>
    /// Currently supported languages:
    /// <list type="bullet">
    ///   <item><c>ja</c> — Japanese (requires <c>JapanesePhonemizer</c> + <c>IJapaneseG2PEngine</c>)</item>
    ///   <item><c>en</c> — English (requires <c>EnglishPhonemizer</c> + <c>BundledEnglishG2PEngine</c>)</item>
    ///   <item><c>zh</c> — Chinese (requires <c>ChinesePhonemizer</c> + <c>BundledChineseG2PEngine</c>,
    ///         and the English phonemizer for embedded English letters)</item>
    ///   <item><c>es</c> — Spanish (requires <c>SpanishPhonemizer</c> + <c>SpanishG2PEngine</c>)</item>
    ///   <item><c>fr</c> — French (requires <c>FrenchPhonemizer</c> + <c>FrenchG2PEngine</c>)</item>
    ///   <item><c>pt</c> / <c>pt-BR</c> / <c>pt-br</c> — Brazilian Portuguese
    ///         (<c>PortuguesePhonemizer</c> + <c>PortugueseG2PEngine</c>);
    ///         <c>pt-PT</c> / <c>pt-pt</c> — European Portuguese
    ///         (<c>EuropeanPortuguesePhonemizer</c>), per
    ///         <c>[language_codes]</c> of <c>docs/spec/pt-dialect-contract.toml</c></item>
    ///   <item>Combined codes (e.g. <c>ja-en-zh-es-fr-pt</c>) — returns a
    ///         <see cref="MultilingualPhonemizer"/> that auto-detects language per segment.</item>
    /// </list>
    /// </para>
    /// </summary>
    /// <param name="language">Language code.</param>
    /// <returns>An <see cref="IPhonemizer"/> instance.</returns>
    /// <exception cref="NotSupportedException">When the language or its dependencies are unavailable.</exception>
    [RequiresUnreferencedCode(
        "G2P engine types are resolved via reflection. When publishing trimmed, " +
        "ensure DotNetG2PEngine is preserved.")]
    internal static IPhonemizer ResolveTextModePhonemizer(string language)
    {
        // Multi-language code: "ja-en", "ja-en-zh-es-fr-pt", "ja-pt-PT", etc.
        // A Portuguese dialect code (pt-BR, pt-PT, ...) is one language
        // (SplitLanguageCodes) and is registered under "pt" (LanguageKey),
        // the code the language detector gives Latin text.
        List<string> codes = SplitLanguageCodes(language);
        if (codes.Count > 1)
        {
            var phonemizers = new Dictionary<string, IPhonemizer>();
            foreach (string code in codes)
            {
                // MultilingualPhonemizer rewrites the CJK punctuation of Latin
                // segments itself, so it gets the plain phonemizers.
                phonemizers[LanguageKey(code)] = ResolveSingleLanguagePhonemizer(code);
            }

            // Determine default Latin language (prefer en, then es, pt, fr)
            string defaultLatin = "en";
            foreach (var lat in new[] { "en", "es", "pt", "fr", "sv" })
            {
                if (phonemizers.ContainsKey(lat))
                {
                    defaultLatin = lat;
                    break;
                }
            }

            return new MultilingualPhonemizer(phonemizers, defaultLatin);
        }

        // A single language goes through MultilingualPhonemizer with that
        // language as the Latin default, as Python's golden does, so that
        // English letters in a Chinese sentence get the ZH-EN loanword reading
        // (Issue #384, #833) and CJK punctuation in Latin text is read as
        // ASCII (Issue #823, docs/spec/cjk-punctuation-contract.toml).
        // Chinese registers en next to it: the letters are read as pinyin when
        // they touch Chinese text and as English otherwise. Japanese and Korean
        // read the whole text themselves.
        string key = LanguageKey(language);
        return key switch
        {
            "zh" => new MultilingualPhonemizer(
                new Dictionary<string, IPhonemizer>
                {
                    ["zh"] = ResolveSingleLanguagePhonemizer("zh"),
                    ["en"] = ResolveSingleLanguagePhonemizer("en"),
                },
                "en"),
            "en" or "es" or "fr" or "pt" or "sv" => new MultilingualPhonemizer(
                new Dictionary<string, IPhonemizer> { [key] = ResolveSingleLanguagePhonemizer(language) },
                key),
            _ => ResolveSingleLanguagePhonemizer(language),
        };
    }

    [RequiresUnreferencedCode(
        "G2P engine types are resolved via reflection. When publishing trimmed, " +
        "ensure DotNetG2PEngine is preserved.")]
    private static IPhonemizer ResolveSingleLanguagePhonemizer(string language)
    {
        switch (language)
        {
            case "ja":
                return new JapanesePhonemizer(new DotNetG2PEngine());

            case "en":
                return new EnglishPhonemizer(new BundledEnglishG2PEngine());

            case "zh":
                return new ChinesePhonemizer(new BundledChineseG2PEngine());

            case "ko":
                return new KoreanPhonemizer(new DotNetKoreanG2PEngine());

            case "es":
                return new SpanishPhonemizer(new SpanishG2PEngine());

            case "fr":
                return new FrenchPhonemizer(new FrenchG2PEngine());

            // docs/spec/pt-dialect-contract.toml [language_codes]
            case "pt" or "pt-BR" or "pt-br":
                return new PortuguesePhonemizer(new PortugueseG2PEngine());

            case "pt-PT" or "pt-pt":
                return new EuropeanPortuguesePhonemizer(new PortugueseG2PEngine());

            case "sv":
                return new SwedishPhonemizer(new DotNetSwedishG2PEngine());

            default:
                throw new NotSupportedException(
                    $"Unsupported language for --text mode: {language}. " +
                    "Supported languages: ja, en, zh, ko, es, fr, pt (pt-BR, pt-br, pt-PT, pt-pt), sv, " +
                    "or combined (e.g. ja-en-zh-ko-es-fr-pt).");
        }
    }
}
