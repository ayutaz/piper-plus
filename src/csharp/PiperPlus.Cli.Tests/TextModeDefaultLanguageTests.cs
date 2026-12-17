using System;
using System.Collections.Generic;
using System.IO;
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

    [Fact]
    public void NoLanguageIdMap_Japanese()
    {
        Assert.Equal("ja", Program.DefaultTextLanguage(WithLanguages(null)));
        Assert.Equal("ja", Program.DefaultTextLanguage(WithLanguages([])));
    }

    [Fact]
    public void NoConfig_Japanese()
    {
        Assert.Equal("ja", Program.DefaultTextLanguage(null));
    }
}
