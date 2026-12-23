using System.IO;
using System.Linq;

namespace PiperPlus.Core.Tests;

/// <summary>
/// The CLI accepts the upstream Piper flags <c>--espeak_data</c> and
/// <c>--tashkeel_model</c> and ignores them, so scripts written for the
/// upstream CLI keep working.
/// <para>
/// The tests run the built CLI as a child process (the same way as
/// <see cref="CliIntegrationTests"/>) in <c>--test-mode</c>, which needs no
/// model. If either option were dropped from the parser, System.CommandLine
/// would report the token as unrecognized and exit non-zero, and the
/// <c>[DBG] ... ignored</c> line would not be written.
/// </para>
/// </summary>
public sealed class CliLegacyNoOpFlagTests
{
    // Paths that do not exist: an ignored flag must not open them.
    private static readonly string MissingEspeakData =
        Path.Join(Path.GetTempPath(), $"no-espeak-data-{Guid.NewGuid():N}");

    private static readonly string MissingTashkeelModel =
        Path.Join(Path.GetTempPath(), $"no-tashkeel-{Guid.NewGuid():N}.ort");

    private static string ConfigPath => Path.Join(
        TextSanitizerContractTests.RepoRoot(), "test", "models", "multilingual-test-medium.onnx.json");

    private static string PhonemeIdLine(int exitCode, string stderr)
    {
        Assert.True(exitCode == 0, $"exit {exitCode}: {stderr}");
        string? line = stderr.Split('\n')
            .FirstOrDefault(l => l.Contains("[test-mode] phoneme_ids", StringComparison.Ordinal));
        Assert.True(line is not null, stderr);
        return line!.Trim();
    }

    private static Task<(int ExitCode, string StdOut, string StdErr)> RunTestModeAsync(params string[] extra)
        => CliIntegrationTests.RunCliAsync(
            ["--test-mode", "--config", ConfigPath, "--language", "es", "--text", "hola", .. extra]);

    [Theory]
    [InlineData("--espeak_data")]
    [InlineData("--tashkeel_model")]
    [Trait("Category", "CLI")]
    public async Task LegacyNoOpFlag_IsAcceptedAndIgnored(string flag)
    {
        string value = flag == "--espeak_data" ? MissingEspeakData : MissingTashkeelModel;

        (int baseExit, string _, string baseErr) = await RunTestModeAsync();
        (int exitCode, string _, string stderr) = await RunTestModeAsync("--debug", flag, value);

        // Same phoneme IDs as without the flag: accepted, and has no effect.
        Assert.Equal(PhonemeIdLine(baseExit, baseErr), PhonemeIdLine(exitCode, stderr));
        Assert.Contains($"[DBG] {flag} ignored in C# CLI: {value}", stderr, StringComparison.Ordinal);
    }

    [Fact]
    [Trait("Category", "CLI")]
    public async Task LegacyNoOpFlags_Together_AreAcceptedAndIgnored()
    {
        (int baseExit, string _, string baseErr) = await RunTestModeAsync();
        (int exitCode, string _, string stderr) = await RunTestModeAsync(
            "--espeak_data", MissingEspeakData, "--tashkeel_model", MissingTashkeelModel);

        // Exit 0 (checked in PhonemeIdLine): a parse error, whatever the
        // locale of its message, exits 1.
        Assert.Equal(PhonemeIdLine(baseExit, baseErr), PhonemeIdLine(exitCode, stderr));
    }
}
