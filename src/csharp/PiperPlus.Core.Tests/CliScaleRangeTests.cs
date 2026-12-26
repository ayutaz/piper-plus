using System.Globalization;

namespace PiperPlus.Core.Tests;

/// <summary>
/// The CLI checks <c>--noise-scale</c> / <c>--length-scale</c> / <c>--noise-w</c>
/// when it reads them, before it resolves the model, and stops with exit
/// code 1 and a <c>piper-plus: scales: &lt;code&gt;</c> line.
/// <para>
/// Contract: <c>docs/spec/inference-input-contract.toml</c> <c>[scales]</c>.
/// Cases: <c>tests/fixtures/phoneme_input/scale_range_cases.json</c>
/// (loaded by <see cref="ScaleRangeContractTests"/>). <c>--test-mode</c>
/// keeps the valid cases free of inference.
/// </para>
/// </summary>
public sealed class CliScaleRangeTests
{
    private const string Fixture = "tests/fixtures/phoneme_input/scale_range_cases.json";

    private static string ConfigPath => Path.Join(
        TextSanitizerContractTests.RepoRoot(), "test", "models", "multilingual-test-medium.onnx.json");

    private static Task<(int ExitCode, string StdOut, string StdErr)> RunAsync(
        float noiseScale, float lengthScale, float noiseW)
    {
        static string F(float v) => v.ToString(CultureInfo.InvariantCulture);

        // "--opt=value" so a negative value is not read as an option name.
        return CliIntegrationTests.RunCliAsync(
            "--test-mode", "--config", ConfigPath, "--language", "es", "--text", "hola",
            $"--noise-scale={F(noiseScale)}", $"--length-scale={F(lengthScale)}", $"--noise-w={F(noiseW)}");
    }

    [Theory]
    [MemberData(nameof(ScaleRangeContractTests.CaseNames), MemberType = typeof(ScaleRangeContractTests))]
    [Trait("Category", "CLI")]
    public async Task Cli_FollowsTheFixture(string name)
    {
        Assert.Equal(ScaleRangeContractTests.FixtureRelativePath, Fixture);
        ScaleRangeContractTests.ScaleCase c = ScaleRangeContractTests.Case(name);
        (int exitCode, string _, string stderr) = await RunAsync(c.NoiseScale, c.LengthScale, c.NoiseW);
        if (c.Valid)
        {
            Assert.True(exitCode == 0, stderr);
        }
        else
        {
            Assert.True(exitCode == 1, $"exit {exitCode}: {stderr}");
            string expected = $"piper-plus: scales: {c.ErrorCode} ({c.Scale}=";
            Assert.True(
                stderr.Split('\n').Any(l => l.StartsWith(expected, StringComparison.Ordinal)),
                stderr);
        }
    }

    [Fact]
    [Trait("Category", "CLI")]
    public async Task Cli_RejectsNaN()
    {
        (int exitCode, string _, string stderr) = await RunAsync(0.4f, float.NaN, 0.5f);
        Assert.True(exitCode == 1, $"exit {exitCode}: {stderr}");
        Assert.Contains("piper-plus: scales: length-scale-out-of-range (length_scale=NaN", stderr, StringComparison.Ordinal);
    }

    [Fact]
    [Trait("Category", "CLI")]
    public async Task Cli_RejectsBeforeResolvingTheModel()
    {
        // A model name that does not exist: the scale error comes first, with
        // no download attempt and no "Model not found".
        (int exitCode, string _, string stderr) = await CliIntegrationTests.RunCliAsync(
            "--model", "no-such-model-for-scale-test", "--text", "hola", "--noise-scale=6");
        Assert.True(exitCode == 1, $"exit {exitCode}: {stderr}");
        Assert.Contains(
            "piper-plus: scales: noise-scale-out-of-range (noise_scale=6, expected [0, 5])",
            stderr.Split('\n').Select(l => l.TrimEnd('\r')));
        Assert.DoesNotContain("Model not found", stderr, StringComparison.Ordinal);
    }

    // The child runs with the de-DE culture, where "." groups digits and ","
    // is the decimal separator. The CLI reads its float flags with the
    // invariant culture like every other runtime, so "2.5" is 2.5, not 25,
    // and the error shows the value as written.
    private static readonly Dictionary<string, string?> GermanCulture = new()
    {
        ["LANG"] = "de_DE.UTF-8",
        ["LC_ALL"] = "de_DE.UTF-8",
    };

    [Theory]
    [InlineData("--noise-scale=2.5")]
    [InlineData("--length-scale=2.5")]
    [InlineData("--noise-w=2.5")]
    [Trait("Category", "CLI")]
    public async Task Cli_ReadsFloatFlagsWithTheInvariantCulture(string flag)
    {
        (int exitCode, string _, string stderr) = await CliIntegrationTests.RunCliWithEnvAsync(
            GermanCulture,
            "--test-mode", "--config", ConfigPath, "--language", "es", "--text", "hola", flag);
        Assert.True(exitCode == 0, $"exit {exitCode}: {stderr}");
    }

    [Fact]
    [Trait("Category", "CLI")]
    public async Task Cli_ReportsTheValueAsWrittenUnderAnotherCulture()
    {
        (int exitCode, string _, string stderr) = await CliIntegrationTests.RunCliWithEnvAsync(
            GermanCulture,
            "--model", "no-such-model-for-scale-test", "--text", "hola", "--noise-w=5.01");
        Assert.True(exitCode == 1, $"exit {exitCode}: {stderr}");
        Assert.Contains(
            "piper-plus: scales: noise-w-out-of-range (noise_w=5.01, expected [0, 5])",
            stderr, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("--noise-scale=-0.1", "noise-scale-out-of-range (noise_scale=-0.1")]
    [InlineData("--length-scale=0", "length-scale-out-of-range (length_scale=0")]
    [InlineData("--noise-w=5.01", "noise-w-out-of-range (noise_w=5.01")]
    [Trait("Category", "CLI")]
    public async Task Cli_Streaming_RejectsBeforeResolvingTheModel(string flag, string expected)
    {
        // --streaming (#1089) reads the same flags and stops at the same check,
        // before the model is resolved and before any PCM is written.
        (int exitCode, string stdout, string stderr) = await CliIntegrationTests.RunCliAsync(
            "--model", "no-such-model-for-scale-test", "--text", "hola. adios.", "--streaming", flag);
        Assert.True(exitCode == 1, $"exit {exitCode}: {stderr}");
        Assert.Contains("piper-plus: scales: " + expected, stderr, StringComparison.Ordinal);
        Assert.DoesNotContain("Model not found", stderr, StringComparison.Ordinal);
        Assert.Equal(string.Empty, stdout);
    }
}
