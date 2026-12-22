using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.Extensions.Logging;
using Microsoft.ML.OnnxRuntime;
using PiperPlus.Core.Config;
using PiperPlus.Core.Inference;

namespace PiperPlus.Core.Tests;

/// <summary>
/// How the C# runtime interprets config.json (Issues #1071, #1082;
/// <c>docs/spec/inference-input-contract.toml</c>). Every case comes from the
/// shared fixture <c>tests/fixtures/config/config_interpretation_cases.json</c>:
/// the scales precedence (explicit &gt; config <c>inference</c> &gt; fallback),
/// <c>phoneme_type</c>, and the <c>speaker_embedding</c> width resolved when
/// the model is loaded.
/// </summary>
public sealed class ConfigInterpretationContractTests : IDisposable
{
    private const string FixturePath = "tests/fixtures/config/config_interpretation_cases.json";
    private const string ZeroShotModel = "test/models/zero-shot-test.onnx";
    private const string MultilingualModel = "test/models/multilingual-test-medium.onnx";

    private static readonly Lazy<JsonDocument> S_fixture = new(
        () => JsonDocument.Parse(File.ReadAllText(Path.Join(TextSanitizerContractTests.RepoRoot(), FixturePath))));

    private readonly string _dir = Path.Join(Path.GetTempPath(), "piper-config-contract-" + Guid.NewGuid().ToString("N"));

    public ConfigInterpretationContractTests() => Directory.CreateDirectory(_dir);

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    public static TheoryData<string> ScaleCases() => Names("scales");

    public static TheoryData<string> PhonemeTypeCases() => Names("phoneme_type");

    public static TheoryData<string> SpeakerEmbeddingDimCases() => Names("speaker_embedding_dim");

    // ----------------------------------------------------------------
    // scales (#1071)
    // ----------------------------------------------------------------
    [Fact]
    public void Fallback_MatchesFixture()
    {
        JsonElement fallback = Section("scales").GetProperty("fallback");

        // The fixture is the expectation; the constants are what the runtime uses.
        float noiseScale = InferenceScales.DefaultNoiseScale;
        float lengthScale = InferenceScales.DefaultLengthScale;
        float noiseW = InferenceScales.DefaultNoiseW;
        Assert.Equal(fallback.GetProperty("noise_scale").GetSingle(), noiseScale);
        Assert.Equal(fallback.GetProperty("length_scale").GetSingle(), lengthScale);
        Assert.Equal(fallback.GetProperty("noise_w").GetSingle(), noiseW);
    }

    [Theory]
    [MemberData(nameof(ScaleCases))]
    public void Scales_ResolveAsFixture(string name)
    {
        JsonElement c = Case("scales", name);
        PiperConfig config = LoadConfig(root =>
        {
            JsonElement inference = c.GetProperty("config_inference");
            if (inference.ValueKind == JsonValueKind.Null)
            {
                root.Remove("inference");
            }
            else
            {
                root["inference"] = JsonNode.Parse(inference.GetRawText());
            }
        });
        JsonElement explicitValues = c.GetProperty("explicit");

        (float noiseScale, float lengthScale, float noiseW) = InferenceScales.Resolve(
            Optional(explicitValues, "noise_scale"),
            Optional(explicitValues, "length_scale"),
            Optional(explicitValues, "noise_w"),
            config.Inference);

        JsonElement expected = c.GetProperty("expected");
        Assert.Equal(expected.GetProperty("noise_scale").GetSingle(), noiseScale, 1e-6f);
        Assert.Equal(expected.GetProperty("length_scale").GetSingle(), lengthScale, 1e-6f);
        Assert.Equal(expected.GetProperty("noise_w").GetSingle(), noiseW, 1e-6f);
    }

    /// <summary>
    /// Through <see cref="PiperSession"/>: a <see cref="SynthesisInput"/>
    /// without scales uses the config's <c>inference</c> section. Noise 0
    /// keeps the output deterministic, so the audio equals the audio of the
    /// same scales passed explicitly, and differs from the fallback
    /// length_scale (1.0).
    /// </summary>
    [Fact]
    public void Session_InputWithoutScales_UsesConfigInference()
    {
        string modelPath = Path.Join(TextSanitizerContractTests.RepoRoot(), MultilingualModel);
        PiperConfig fromConfig = LoadConfigFrom(modelPath + ".json", root =>
            root["inference"] = new JsonObject { ["noise_scale"] = 0, ["length_scale"] = 1.5, ["noise_w"] = 0 });
        PiperConfig plain = PiperConfig.LoadFromFile(modelPath + ".json");
        long[] ids = [1, 10, 0, 11, 0, 12, 0, 13, 0, 14, 0, 12, 0, 11, 0, 10, 0, 2];

        using var configModel = new PiperModel(new InferenceSession(modelPath), fromConfig);
        using var plainModel = new PiperModel(new InferenceSession(modelPath), plain);

        float[] viaConfig = new PiperSession(configModel).SynthesizeToFloat(new SynthesisInput(ids));
        float[] viaArgs = new PiperSession(plainModel).SynthesizeToFloat(
            new SynthesisInput(ids, NoiseScale: 0f, LengthScale: 1.5f, NoiseW: 0f));
        float[] fallbackLength = new PiperSession(plainModel).SynthesizeToFloat(
            new SynthesisInput(ids, NoiseScale: 0f, NoiseW: 0f));

        Assert.Equal(viaArgs, viaConfig);
        Assert.NotEqual(fallbackLength.Length, viaConfig.Length);
    }

    // ----------------------------------------------------------------
    // phoneme_type (#1082)
    // ----------------------------------------------------------------
    [Theory]
    [MemberData(nameof(PhonemeTypeCases))]
    public void PhonemeType_IsCheckedAtLoad(string name)
    {
        JsonElement c = Case("phoneme_type", name);
        string configPath = WriteConfig(root =>
        {
            root.Remove("phoneme_type");
            if (c.GetProperty("present").GetBoolean())
            {
                root["phoneme_type"] = c.GetProperty("value").GetString();
            }
        });

        if (c.TryGetProperty("expected_error", out JsonElement error))
        {
            InvalidOperationException ex = Assert.Throws<InvalidOperationException>(
                () => PiperConfig.LoadFromFile(configPath));
            Assert.StartsWith(
                Section("phoneme_type").GetProperty("error_prefix").GetString()!, ex.Message, StringComparison.Ordinal);
            Assert.Contains(error.GetString()!, ex.Message, StringComparison.Ordinal);
            return;
        }

        PiperConfig config = PiperConfig.LoadFromFile(configPath);
        Assert.Equal(c.GetProperty("expected_kind").GetString(), PiperConfig.ResolvePhonemeType(config.PhonemeType));
    }

    [Fact]
    public void PhonemeType_IsCheckedWhenTheModelIsBuiltFromAnInMemoryConfig()
    {
        string modelPath = Path.Join(TextSanitizerContractTests.RepoRoot(), MultilingualModel);
        PiperConfig config = PiperConfig.LoadFromFile(modelPath + ".json");
        config.PhonemeType = "espeak";
        using var session = new InferenceSession(modelPath);

        InvalidOperationException ex = Assert.Throws<InvalidOperationException>(() => new PiperModel(session, config));

        Assert.Contains("piper-plus: config: unsupported-phoneme-type", ex.Message, StringComparison.Ordinal);
    }

    // ----------------------------------------------------------------
    // speaker_embedding width (#1082)
    // ----------------------------------------------------------------
    [Theory]
    [MemberData(nameof(SpeakerEmbeddingDimCases))]
    public void SpeakerEmbeddingDim_ResolvesAsFixture(string name)
    {
        JsonElement c = Case("speaker_embedding_dim", name);
        JsonElement graph = c.GetProperty("graph_dim");
        bool hasInput = graph.ValueKind != JsonValueKind.Null;
        int? graphDim = graph.ValueKind == JsonValueKind.Number ? graph.GetInt32() : null;
        JsonElement configDimElement = c.GetProperty("config_dim");
        int? configDim = configDimElement.ValueKind == JsonValueKind.Null ? null : configDimElement.GetInt32();

        if (c.TryGetProperty("expected_error", out JsonElement error))
        {
            InvalidOperationException ex = Assert.Throws<InvalidOperationException>(
                () => SpeakerEmbeddingWidth.Resolve(hasInput, graphDim, configDim));
            Assert.StartsWith(
                Section("speaker_embedding_dim").GetProperty("error_prefix").GetString()!,
                ex.Message,
                StringComparison.Ordinal);
            Assert.Contains(error.GetString()!, ex.Message, StringComparison.Ordinal);
            return;
        }

        JsonElement expected = c.GetProperty("expected");
        int? expectedDim = expected.ValueKind == JsonValueKind.Null ? null : expected.GetInt32();
        Assert.Equal(expectedDim, SpeakerEmbeddingWidth.Resolve(hasInput, graphDim, configDim));
    }

    [Theory]
    [InlineData(null, 192)]
    [InlineData(192, 192)]
    public void Model_ResolvesWidthFromGraph(int? configDim, int expected)
    {
        using PiperModel model = LoadZeroShot(configDim);

        Assert.Equal(expected, model.SpeakerEmbeddingDim);
    }

    [Theory]
    [InlineData(256, "config-dim-mismatch")]
    [InlineData(0, "invalid-config-dim")]
    public void Model_RejectsBadConfigDimAtLoad(int configDim, string code)
    {
        InvalidOperationException ex = Assert.Throws<InvalidOperationException>(() => LoadZeroShot(configDim));

        Assert.StartsWith("piper-plus: speaker_embedding: " + code, ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Model_WithoutSpeakerEmbeddingInput_NeedsNoWidth()
    {
        string modelPath = Path.Join(TextSanitizerContractTests.RepoRoot(), MultilingualModel);
        PiperConfig config = LoadConfigFrom(modelPath + ".json", root => root["speaker_embedding_dim"] = 192);

        using var model = new PiperModel(new InferenceSession(modelPath), config);

        Assert.Null(model.SpeakerEmbeddingDim);
    }

    [Fact]
    public void Session_WrongWidthEmbedding_IsRejected()
    {
        using PiperModel model = LoadZeroShot(null);
        var session = new PiperSession(model);

        ArgumentException ex = Assert.Throws<ArgumentException>(() => session.SynthesizeToFloat(
            new SynthesisInput([1, 10, 11, 12, 2], SpeakerEmbedding: new float[256])));

        Assert.StartsWith("piper-plus: speaker_embedding: wrong-dim", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Session_WithoutEmbedding_FeedsZerosOfTheResolvedWidth()
    {
        using PiperModel model = LoadZeroShot(192);

        float[] audio = new PiperSession(model).SynthesizeToFloat(new SynthesisInput([1, 10, 11, 12, 2]));

        Assert.NotEmpty(audio);
    }

    [Fact]
    public void Warmup_UsesTheModelsResolvedWidth()
    {
        using PiperModel model = LoadZeroShot(192);
        var log = new ListLogger();

        model.Warmup(runs: 1, logger: log);

        Assert.Contains(log.Messages, m => m.StartsWith("Warmup completed", StringComparison.Ordinal));
    }

    private static TheoryData<string> Names(string section)
    {
        var data = new TheoryData<string>();
        foreach (JsonElement c in Section(section).GetProperty("cases").EnumerateArray())
        {
            data.Add(c.GetProperty("name").GetString()!);
        }

        return data;
    }

    private static JsonElement Section(string name) => S_fixture.Value.RootElement.GetProperty(name);

    private static JsonElement Case(string section, string name) =>
        Section(section).GetProperty("cases").EnumerateArray()
            .Single(c => c.GetProperty("name").GetString() == name);

    private static float? Optional(JsonElement obj, string key) =>
        obj.TryGetProperty(key, out JsonElement v) ? v.GetSingle() : null;

    private PiperModel LoadZeroShot(int? configDim)
    {
        string modelPath = Path.Join(TextSanitizerContractTests.RepoRoot(), ZeroShotModel);
        PiperConfig config = LoadConfigFrom(modelPath + ".json", root =>
        {
            if (configDim is int d)
            {
                root["speaker_embedding_dim"] = d;
            }
        });
        var session = new InferenceSession(modelPath);
        try
        {
            return new PiperModel(session, config);
        }
        catch
        {
            session.Dispose();
            throw;
        }
    }

    private PiperConfig LoadConfig(Action<JsonObject> edit) => PiperConfig.LoadFromFile(WriteConfig(edit));

    private PiperConfig LoadConfigFrom(string basePath, Action<JsonObject> edit)
    {
        JsonObject root = JsonNode.Parse(File.ReadAllText(basePath))!.AsObject();
        edit(root);
        string path = Path.Join(_dir, Guid.NewGuid().ToString("N") + ".json");
        File.WriteAllText(path, root.ToJsonString());
        return PiperConfig.LoadFromFile(path);
    }

    private string WriteConfig(Action<JsonObject> edit)
    {
        var root = new JsonObject
        {
            ["num_speakers"] = 1,
            ["phoneme_id_map"] = new JsonObject { ["_"] = new JsonArray(0), ["^"] = new JsonArray(1), ["$"] = new JsonArray(2) },
            ["audio"] = new JsonObject { ["sample_rate"] = 22050 },
            ["inference"] = new JsonObject { ["noise_scale"] = 0.4, ["length_scale"] = 1.0, ["noise_w"] = 0.5 },
            ["phoneme_type"] = "multilingual",
        };
        edit(root);
        string path = Path.Join(_dir, Guid.NewGuid().ToString("N") + ".json");
        File.WriteAllText(path, root.ToJsonString());
        return path;
    }

    private sealed class ListLogger : ILogger
    {
        public List<string> Messages { get; } = [];

        public IDisposable? BeginScope<TState>(TState state)
            where TState : notnull => null;

        public bool IsEnabled(LogLevel logLevel) => true;

        public void Log<TState>(
            LogLevel logLevel,
            EventId eventId,
            TState state,
            Exception? exception,
            Func<TState, Exception?, string> formatter) => Messages.Add(formatter(state, exception));
    }
}
