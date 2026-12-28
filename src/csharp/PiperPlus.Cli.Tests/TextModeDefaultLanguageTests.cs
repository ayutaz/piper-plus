using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using PiperPlus.Core.Config;
using PiperPlus.Core.Phonemize;
using Xunit;

namespace PiperPlus.Cli.Tests;

/// <summary>
/// With <c>--language</c> omitted, --text mode takes the language from the
/// config (Issue #1070): a multilingual config is read by
/// <see cref="MultilingualPhonemizer"/>, which writes the IDs the model was
/// trained on, instead of <c>ja</c> and <see cref="JapanesePhonemizer"/>,
/// which writes no PAD.
/// </summary>
public class TextModeDefaultLanguageTests
{
    private static PiperConfig WithLanguages(Dictionary<string, int>? languageIdMap) =>
        new() { LanguageIdMap = languageIdMap };

    private static string SixLanguageConfigPath()
    {
        DirectoryInfo? d = new(AppContext.BaseDirectory);
        for (int i = 0; i < 8 && d is not null; i++)
        {
            string path = Path.Join(d.FullName, "test", "models", "multilingual-test-medium.onnx.json");
            if (File.Exists(path))
            {
                return path;
            }

            d = d.Parent;
        }

        throw new FileNotFoundException("test/models/multilingual-test-medium.onnx.json");
    }

    [Fact]
    public void SixLanguageConfig_AllLanguagesInIdOrder()
    {
        PiperConfig config = PiperConfig.LoadFromFile(SixLanguageConfigPath());

        Assert.Equal("ja-en-zh-es-fr-pt", Program.DefaultTextLanguage(config));
    }

    [Fact]
    public void SixLanguageConfig_UsesMultilingualPhonemizer()
    {
        PiperConfig config = PiperConfig.LoadFromFile(SixLanguageConfigPath());

#pragma warning disable IL2026 // the CLI suppresses the same warning at its call sites
        IPhonemizer phonemizer = Program.ResolveTextModePhonemizer(Program.DefaultTextLanguage(config));
#pragma warning restore IL2026

        Assert.IsType<MultilingualPhonemizer>(phonemizer);
    }

    [Fact]
    public void ExplicitJapanese_SixLanguageConfig_TrainingLayout()
    {
        // --language picks the G2P; the model decides the ID layout, as in C++.
        PiperConfig config = PiperConfig.LoadFromFile(SixLanguageConfigPath());

#pragma warning disable IL2026
        IPhonemizer phonemizer = Program.ResolveTextModePhonemizer("ja", config);
#pragma warning restore IL2026

        Assert.IsType<MultilingualPhonemizer>(phonemizer);
    }

    /// <summary>
    /// The one-language wrapper reads the text with the Japanese G2P as it
    /// is: the phonemes are those of <see cref="JapanesePhonemizer"/> less
    /// its BOS and EOS markers, also for Latin letters and several sentences.
    /// </summary>
    [Theory]
    [InlineData("こんにちは、元気です。")]
    [InlineData("元気ですか？")]
    [InlineData("今日はいい天気です。明日も晴れますか？")]
    [InlineData("Hello世界、PiperPlusです。")]
    public void ExplicitJapanese_SameG2pAsJapanesePhonemizer(string text)
    {
        PiperConfig config = PiperConfig.LoadFromFile(SixLanguageConfigPath());
        var boundary = new HashSet<string> { "^", "$", "?", "\uE016", "\uE017", "\uE018" };

#pragma warning disable IL2026
        List<string> japanese = Program.ResolveTextModePhonemizer("ja", null).Phonemize(text);
        List<string> wrapped = Program.ResolveTextModePhonemizer("ja", config).Phonemize(text);
#pragma warning restore IL2026

        Assert.Equal(japanese.Where(t => !boundary.Contains(t)).ToList(), wrapped);
    }

    [Theory]
    [InlineData("multilingual", true)]
    [InlineData("bilingual", true)]
    [InlineData(null, true)]
    [InlineData("openjtalk", false)]
    public void TrainingLayout_ByPhonemeType(string? phonemeType, bool expected)
    {
        Assert.Equal(expected, Program.UsesTrainingLayout(new PiperConfig { PhonemeType = phonemeType }));
    }

    [Fact]
    public void ExplicitJapanese_OpenJTalkConfigOrNoConfig_JapanesePhonemizer()
    {
#pragma warning disable IL2026
        Assert.IsType<JapanesePhonemizer>(
            Program.ResolveTextModePhonemizer("ja", new PiperConfig { PhonemeType = "openjtalk" }));
        Assert.IsType<JapanesePhonemizer>(Program.ResolveTextModePhonemizer("ja", null));
#pragma warning restore IL2026
    }

    [Fact]
    public void JapaneseComesFirst()
    {
        // The first language gives the language ID; it was ja's before.
        PiperConfig config = WithLanguages(new() { ["en"] = 0, ["ja"] = 1, ["zh"] = 2 });

        Assert.Equal("ja-en-zh", Program.DefaultTextLanguage(config));
    }

    [Fact]
    public void OneLanguage_ThatLanguage()
    {
        Assert.Equal("en", Program.DefaultTextLanguage(WithLanguages(new() { ["en"] = 0 })));
    }

    /// <summary>
    /// A multilingual / bilingual config without a <c>language_id_map</c>
    /// (absent or <c>{}</c>) is read over its default languages, as the
    /// Python runtime (#1442; <c>default_languages</c> of
    /// <c>config_interpretation_cases.json</c>, <see cref="ConfigDefaultLanguagesCliTests"/>);
    /// an openjtalk one reads Japanese.
    /// </summary>
    [Fact]
    public void NoLanguageIdMap_DefaultLanguagesOfThePhonemeType()
    {
        Assert.Equal("ja-en-zh-es-fr-pt", Program.DefaultTextLanguage(WithLanguages(null)));
        Assert.Equal("ja-en-zh-es-fr-pt", Program.DefaultTextLanguage(WithLanguages([])));
        Assert.Equal("ja-en-zh-es-fr-pt", Program.DefaultTextLanguage(new PiperConfig { PhonemeType = "multilingual" }));
        Assert.Equal("ja-en", Program.DefaultTextLanguage(new PiperConfig { PhonemeType = "bilingual" }));
        Assert.Equal("ja", Program.DefaultTextLanguage(new PiperConfig { PhonemeType = "openjtalk" }));
    }

    [Fact]
    public void NoConfig_Japanese()
    {
        Assert.Equal("ja", Program.DefaultTextLanguage(null));
    }
}
