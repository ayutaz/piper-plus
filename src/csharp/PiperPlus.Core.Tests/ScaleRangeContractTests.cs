// Issue #1084 item 8: the acceptance range of the three synthesis scales.
//
// Contract: docs/spec/inference-input-contract.toml [scales]
//   noise_scale in [0, 5], length_scale in (0, 5], noise_w in [0, 5];
//   NaN and the infinities are rejected.
// Cases: tests/fixtures/phoneme_input/scale_range_cases.json
//
// The library checks the values the caller passed, at the public entry
// (SynthesisInput.Validate, which every PiperSession synthesis method calls
// first). The values that Strategy B lowers for short inputs are internal
// and are not checked.

using System.Globalization;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using PiperPlus.Core.Config;
using PiperPlus.Core.Inference;

namespace PiperPlus.Core.Tests;

public sealed class ScaleRangeContractTests
{
    internal const string FixtureRelativePath = "tests/fixtures/phoneme_input/scale_range_cases.json";

    public sealed record ScaleCase(
        string Name, string Scale, float Value, bool Valid, string? ErrorCode,
        float NoiseScale, float LengthScale, float NoiseW)
    {
        public override string ToString() => Name;
    }

    private static string RepoFile(string relative) =>
        Path.Join([TextSanitizerContractTests.RepoRoot(), .. relative.Split('/')]);

    private static Dictionary<string, ScaleCase> LoadCases()
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(RepoFile(FixtureRelativePath)));
        JsonElement defaults = doc.RootElement.GetProperty("defaults");
        float dNoise = defaults.GetProperty("noise_scale").GetSingle();
        float dLength = defaults.GetProperty("length_scale").GetSingle();
        float dNoiseW = defaults.GetProperty("noise_w").GetSingle();

        var cases = new Dictionary<string, ScaleCase>(StringComparer.Ordinal);
        foreach (JsonElement e in doc.RootElement.GetProperty("cases").EnumerateArray())
        {
            string name = e.GetProperty("name").GetString()!;
            string scale = e.GetProperty("scale").GetString()!;
            float value = e.GetProperty("value").GetSingle();
            bool valid = e.GetProperty("valid").GetBoolean();
            string? code = e.TryGetProperty("error_code", out JsonElement c) ? c.GetString() : null;
            cases.Add(name, new ScaleCase(
                name, scale, value, valid, code,
                scale == "noise_scale" ? value : dNoise,
                scale == "length_scale" ? value : dLength,
                scale == "noise_w" ? value : dNoiseW));
        }

        Assert.True(cases.Count >= 15, "fixture lost cases");
        return cases;
    }

    private static readonly Lazy<Dictionary<string, ScaleCase>> S_cases = new(LoadCases);

    // Names, not records: xUnit expands a theory per row only when every
    // argument is serializable.
    public static TheoryData<string> CaseNames()
    {
        var data = new TheoryData<string>();
        foreach (string name in S_cases.Value.Keys)
        {
            data.Add(name);
        }

        return data;
    }

    internal static ScaleCase Case(string name) => S_cases.Value[name];

    private static SynthesisInput InputFor(ScaleCase c, long[]? ids = null) => new(
        PhonemeIds: ids ?? [1, 10, 5, 2],
        NoiseScale: c.NoiseScale,
        LengthScale: c.LengthScale,
        NoiseW: c.NoiseW);

    private static void AssertRejected(Exception ex, string code, string scale, float value)
    {
        Assert.IsType<ArgumentOutOfRangeException>(ex);
        string expectedStart = $"piper-plus: scales: {code} ({scale}=";
        Assert.StartsWith(expectedStart, ex.Message, StringComparison.Ordinal);
        Assert.Contains(value.ToString(CultureInfo.InvariantCulture), ex.Message, StringComparison.Ordinal);
        Assert.Contains("expected ", ex.Message, StringComparison.Ordinal);
    }

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void Validate_FollowsTheFixture(string name)
    {
        ScaleCase c = Case(name);
        SynthesisInput input = InputFor(c);
        if (c.Valid)
        {
            input.Validate();
        }
        else
        {
            Exception ex = Assert.ThrowsAny<ArgumentException>(input.Validate);
            AssertRejected(ex, c.ErrorCode!, c.Scale, c.Value);
        }
    }

    [Fact]
    public void Validate_MessageNamesTheRange()
    {
        Exception ex = Assert.ThrowsAny<ArgumentException>(
            new SynthesisInput([1, 2], LengthScale: 5.01f).Validate);
        Assert.StartsWith(
            "piper-plus: scales: length-scale-out-of-range (length_scale=5.01, expected (0, 5])",
            ex.Message,
            StringComparison.Ordinal);

        ex = Assert.ThrowsAny<ArgumentException>(new SynthesisInput([1, 2], NoiseScale: -0.1f).Validate);
        Assert.StartsWith(
            "piper-plus: scales: noise-scale-out-of-range (noise_scale=-0.1, expected [0, 5])",
            ex.Message,
            StringComparison.Ordinal);
    }

    public static TheoryData<string, float> NonFinite() => new()
    {
        { "noise_scale", float.NaN },
        { "length_scale", float.NaN },
        { "noise_w", float.NaN },
        { "noise_scale", float.PositiveInfinity },
        { "length_scale", float.PositiveInfinity },
        { "noise_w", float.NegativeInfinity },
    };

    [Theory]
    [MemberData(nameof(NonFinite))]
    public void Validate_RejectsNaNAndInfinity(string scale, float value)
    {
        var input = new SynthesisInput(
            [1, 10, 5, 2],
            NoiseScale: scale == "noise_scale" ? value : 0.4f,
            LengthScale: scale == "length_scale" ? value : 1.0f,
            NoiseW: scale == "noise_w" ? value : 0.5f);
        Exception ex = Assert.ThrowsAny<ArgumentException>(input.Validate);
        string code = scale.Replace('_', '-') + "-out-of-range";
        Assert.IsType<ArgumentOutOfRangeException>(ex);
        Assert.StartsWith($"piper-plus: scales: {code} ({scale}=", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void StrategyB_LoweredScalesAreNotChecked()
    {
        // A short input at noise_scale 0 stays valid after Strategy B scales it.
        (float noise, float noiseW) = ShortTextProcessor.AdjustScales(1, 0f, 0f);
        new SynthesisInput([1, 2], NoiseScale: noise, NoiseW: noiseW).Validate();
    }

    // ------------------------------------------------------------------
    // Every PiperSession entry rejects before inference (and before the
    // empty-input early return of SynthesizeToFloat / SynthesizeWithDurations).
    // ------------------------------------------------------------------
    private static PiperModel LoadModel()
    {
        string modelPath = RepoFile("test/models/multilingual-test-medium.onnx");
        PiperConfig config = PiperConfig.LoadFromFile(modelPath + ".json");
        return new PiperModel(new InferenceSession(modelPath, new SessionOptions()), config);
    }

    [Fact]
    [Trait("Category", "Integration")]
    public async Task EverySessionEntryRejectsOutOfRangeScales()
    {
        using PiperModel model = LoadModel();
        var session = new PiperSession(model);
        ScaleCase bad = Case("length_scale_0_0");
        SynthesisInput input = InputFor(bad);
        SynthesisInput empty = InputFor(bad, ids: []);

        AssertRejected(Assert.ThrowsAny<ArgumentException>(() => session.Synthesize(input)), bad.ErrorCode!, bad.Scale, bad.Value);
        AssertRejected(Assert.ThrowsAny<ArgumentException>(() => session.SynthesizeToFloat(empty)), bad.ErrorCode!, bad.Scale, bad.Value);
        AssertRejected(Assert.ThrowsAny<ArgumentException>(() => session.SynthesizeWithDurations(empty)), bad.ErrorCode!, bad.Scale, bad.Value);
        AssertRejected(
            Assert.ThrowsAny<ArgumentException>(() => session.SynthesizeStream("Hola.", _ => input).ToList()),
            bad.ErrorCode!,
            bad.Scale,
            bad.Value);

        Exception asyncEx = await Assert.ThrowsAnyAsync<ArgumentException>(async () =>
        {
            await foreach (SentenceAudio _ in session.SynthesizeStreamAsync(
                "Hola.", _ => input, TestContext.Current.CancellationToken))
            {
                // Only drives the enumeration: the first sentence must throw before yielding audio.
            }
        });
        AssertRejected(asyncEx, bad.ErrorCode!, bad.Scale, bad.Value);
    }
}
