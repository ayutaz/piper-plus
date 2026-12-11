using System.CommandLine;
using System.CommandLine.Parsing;
using System.Text.Json;
using PiperPlus.Core.Inference;
using Xunit;

namespace PiperPlus.Cli.Tests;

public sealed class PhonemeSilenceCliTests
{
    private const string FixtureRelativePath = "tests/fixtures/cli/phoneme_silence_args.json";

    private static string RepoRoot()
    {
        DirectoryInfo? current = new(AppContext.BaseDirectory);
        while (current is not null)
        {
            if (File.Exists(Path.Join(current.FullName, "tests", "fixtures", "cli", "phoneme_silence_args.json")))
            {
                return current.FullName;
            }

            current = current.Parent;
        }

        throw new DirectoryNotFoundException("Could not locate repository root");
    }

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

    [Fact]
    public void CliConsumesSharedArgumentFixture()
    {
        using JsonDocument fixture = JsonDocument.Parse(File.ReadAllText(
            Path.Join(RepoRoot(), FixtureRelativePath.Replace('/', Path.DirectorySeparatorChar))));

        foreach (JsonElement testCase in fixture.RootElement.GetProperty("cases").EnumerateArray())
        {
            string[] args = testCase.GetProperty("args").EnumerateArray()
                .Select(value => value.GetString()!)
                .ToArray();
            ParseResult result = Program.BuildRootCommand().Parse(args);
            Assert.Empty(result.Errors);

            var actual = new Dictionary<string, float>();
            int index = 0;
            while (index < args.Length - 1)
            {
                if (args[index] is not ("--phoneme-silence" or "--phoneme_silence"))
                {
                    index++;
                    continue;
                }

                foreach ((string key, float value) in PhonemeSilenceProcessor.Parse(args[index + 1]))
                {
                    actual[key] = value;
                }

                index += 2;
            }

            foreach (JsonProperty expected in testCase.GetProperty("expected").EnumerateObject())
            {
                Assert.Equal(expected.Value.GetSingle(), actual[expected.Name]);
            }
        }
    }
}
