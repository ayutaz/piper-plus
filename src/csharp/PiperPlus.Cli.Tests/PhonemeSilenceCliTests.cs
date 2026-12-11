using System.CommandLine;
using System.CommandLine.Parsing;
using Xunit;

namespace PiperPlus.Cli.Tests;

public sealed class PhonemeSilenceCliTests
{
    [Fact]
    public void CliAcceptsCanonicalAliasAndRepeatedValues()
    {
        RootCommand command = Program.BuildRootCommand();

        ParseResult result = command.Parse([
            "--phoneme-silence", "_:0.5",
            "--phoneme-silence", "#:0.25",
        ]);

        Assert.Empty(result.Errors);
    }

    [Fact]
    public void CliRetainsLegacyUnderscoreAndWhitespaceValue()
    {
        RootCommand command = Program.BuildRootCommand();

        ParseResult result = command.Parse(["--phoneme_silence", "a: 0.25"]);

        Assert.Empty(result.Errors);
    }
}
