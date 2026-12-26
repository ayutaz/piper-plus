using System.CommandLine;
using System.Globalization;
using PiperPlus.Core.Inference;
using Xunit;

namespace PiperPlus.Cli.Tests;

/// <summary>
/// The CLI reads its numeric options the same way whatever the current
/// culture is (Issue #1080). System.CommandLine's built-in float parser uses
/// <see cref="CultureInfo.CurrentCulture"/>, so under de-DE
/// <c>--length-scale 0.8</c> used to become 8.0 ("." is the group separator
/// there) and <c>--length-scale 0,8</c> was accepted as 0.8. The tests set
/// the culture themselves, so they fail on any OS, not only on a de-DE runner.
/// </summary>
public sealed class CliCultureInvariantTests
{
    public static TheoryData<string> Cultures => new() { "de-DE", "fr-FR", "en-US", "ja-JP" };

    // Option name (the first alias) -> argument -> expected value.
    public static TheoryData<string, string, float> FloatOptions => new()
    {
        { "--length_scale", "0.8", 0.8f },
        { "--noise_scale", "0.667", 0.667f },
        { "--noise_w", "0.8", 0.8f },
        { "--sentence_silence", "1.5", 1.5f },
        { "--length_scale", "+2.25", 2.25f },
        { "--sentence_silence", ".5", 0.5f },
    };

    // GetValue<T>(string) cannot be used: the root command has two
    // "--version" symbols, so look the option object up by name.
    private static T? Value<T>(ParseResult result, string name)
    {
        Option<T> option = result.RootCommandResult.Command.Options.OfType<Option<T>>().Single(o => o.Name == name);
        return result.GetValue(option);
    }

    // The scale options are Option<float?> (unset = config.json's inference
    // section, #1071); --sentence_silence is Option<float>.
    private static float? FloatValue(ParseResult result, string name)
    {
        return result.RootCommandResult.Command.Options.OfType<Option<float?>>().Any(o => o.Name == name)
            ? Value<float?>(result, name)
            : Value<float>(result, name);
    }

    private static void WithCulture(string cultureName, Action action)
    {
        CultureInfo originalCulture = CultureInfo.CurrentCulture;
        CultureInfo originalUiCulture = CultureInfo.CurrentUICulture;
        try
        {
            var culture = new CultureInfo(cultureName);
            CultureInfo.CurrentCulture = culture;
            CultureInfo.CurrentUICulture = culture;
            action();
        }
        finally
        {
            CultureInfo.CurrentCulture = originalCulture;
            CultureInfo.CurrentUICulture = originalUiCulture;
        }
    }

    [Theory]
    [MemberData(nameof(FloatOptions))]
    public void FloatOption_IsParsedInvariantly_UnderGerman(string option, string value, float expected)
    {
        WithCulture("de-DE", () =>
        {
            ParseResult result = Program.BuildRootCommand().Parse([option, value]);

            Assert.Empty(result.Errors);
            Assert.Equal(expected, FloatValue(result, option));
        });
    }

    [Theory]
    [MemberData(nameof(Cultures))]
    public void FloatOptions_AreTheSameInEveryCulture(string cultureName)
    {
        WithCulture(cultureName, () =>
        {
            ParseResult result = Program.BuildRootCommand().Parse([
                "--length-scale", "0.8",
                "--noise-scale", "0.667",
                "--noise-w", "0.5",
                "--sentence-silence", "0.25",
            ]);

            Assert.Empty(result.Errors);
            Assert.Equal(0.8f, FloatValue(result, "--length_scale"));
            Assert.Equal(0.667f, FloatValue(result, "--noise_scale"));
            Assert.Equal(0.5f, FloatValue(result, "--noise_w"));
            Assert.Equal(0.25f, FloatValue(result, "--sentence_silence"));
        });
    }

    [Theory]
    [InlineData("de-DE", "0,8")]
    [InlineData("de-DE", "1.000,5")]
    [InlineData("en-US", "1,000.5")]
    [InlineData("en-US", "abc")]
    [InlineData("en-US", "")]
    public void FloatOption_RejectsCultureSpecificSeparators(string cultureName, string value)
    {
        WithCulture(cultureName, () =>
        {
            ParseResult result = Program.BuildRootCommand().Parse(["--length-scale", value]);

            Assert.NotEmpty(result.Errors);
        });
    }

    [Fact]
    public void FloatOptions_KeepTheirDefaults_UnderGerman()
    {
        WithCulture("de-DE", () =>
        {
            ParseResult result = Program.BuildRootCommand().Parse([]);

            // The scales have no option default: unset stays null, so the
            // config.json inference section fills it (#1071).
            Assert.Empty(result.Errors);
            Assert.Null(FloatValue(result, "--length_scale"));
            Assert.Null(FloatValue(result, "--noise_scale"));
            Assert.Null(FloatValue(result, "--noise_w"));
            Assert.Equal(0.2f, FloatValue(result, "--sentence_silence"));
        });
    }

    [Theory]
    [MemberData(nameof(Cultures))]
    public void PhonemeSilence_IsParsedInvariantly(string cultureName)
    {
        WithCulture(cultureName, () =>
        {
            ParseResult result = Program.BuildRootCommand().Parse(["--phoneme-silence", "_:0.5"]);
            Assert.Empty(result.Errors);

            string[] specs = Value<string[]>(result, "--phoneme_silence")!;
            Dictionary<string, float> map = PhonemeSilenceProcessor.Parse(Assert.Single(specs));
            Assert.Equal(0.5f, map["_"]);
        });
    }

    [Theory]
    [MemberData(nameof(Cultures))]
    public void IntegerOptions_AreParsedInvariantly(string cultureName)
    {
        WithCulture(cultureName, () =>
        {
            ParseResult result = Program.BuildRootCommand().Parse(["--speaker", "3", "--gpu-device-id", "1"]);

            Assert.Empty(result.Errors);
            Assert.Equal(3, Value<int>(result, "--speaker"));
            Assert.Equal(1, Value<int>(result, "--gpu-device-id"));
        });
    }
}
