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

    public static TheoryData<string> DefaultLanguagesCases() => Names("default_languages");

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

    /// <summary>
    /// Through <see cref="PiperSession"/>: a scale the config's
    /// <c>inference</c> section fills is range-checked like an argument
    /// (<c>inference-input-contract.toml</c> <c>[scales]</c>, #1084), so an
    /// input without scales fails with <c>piper-plus: scales: &lt;code&gt;</c>
    /// on every synthesis method. <c>noise_scale_w</c> is the legacy key for
    /// <c>noise_w</c>.
    /// </summary>
    /// <param name="key">The key written into the <c>inference</c> section.</param>
    /// <param name="value">Its out-of-range value.</param>
    /// <param name="expected">The start of the exception message.</param>
    [Theory]
    [InlineData("noise_scale", 6.0, "piper-plus: scales: noise-scale-out-of-range (noise_scale=6, expected [0, 5])")]
    [InlineData("length_scale", 0.0, "piper-plus: scales: length-scale-out-of-range (length_scale=0, expected (0, 5])")]
    [InlineData("noise_w", -1.0, "piper-plus: scales: noise-w-out-of-range (noise_w=-1, expected [0, 5])")]
    [InlineData("noise_scale_w", 5.5, "piper-plus: scales: noise-w-out-of-range (noise_w=5.5, expected [0, 5])")]
    public void Session_OutOfRangeConfigScale_IsRejected(string key, double value, string expected)
    {
        string modelPath = Path.Join(TextSanitizerContractTests.RepoRoot(), MultilingualModel);
        PiperConfig config = LoadConfigFrom(modelPath + ".json", root =>
            root["inference"] = new JsonObject { [key] = value });
        using var model = new PiperModel(new InferenceSession(modelPath), config);
        var session = new PiperSession(model);
        var input = new SynthesisInput([1, 10, 0, 11, 0, 12, 0, 2]);

        foreach (Action synthesize in new Action[]
        {
            () => session.Synthesize(input),
            () => session.SynthesizeToFloat(input),
            () => session.SynthesizeWithDurations(input),
        })
        {
            ArgumentOutOfRangeException ex = Assert.Throws<ArgumentOutOfRangeException>(synthesize);
            Assert.StartsWith(expected, ex.Message, StringComparison.Ordinal);
        }
    }

    /// <summary>
    /// An explicit scale wins over an out-of-range config value, which is
    /// then not used and not rejected.
    /// </summary>
    [Fact]
    public void Session_OutOfRangeConfigScale_OverriddenByArgument_IsAccepted()
    {
        string modelPath = Path.Join(TextSanitizerContractTests.RepoRoot(), MultilingualModel);
        PiperConfig config = LoadConfigFrom(modelPath + ".json", root =>
            root["inference"] = new JsonObject { ["length_scale"] = 0 });
        using var model = new PiperModel(new InferenceSession(modelPath), config);

        float[] audio = new PiperSession(model).SynthesizeToFloat(
            new SynthesisInput([1, 10, 0, 11, 0, 12, 0, 2], LengthScale: 1f));

        Assert.NotEmpty(audio);
    }

    // ----------------------------------------------------------------
    // phoneme_type (#1082)
    // ----------------------------------------------------------------
    [Theory]
    [MemberData(nameof(PhonemeTypeCases))]
    public void PhonemeType_IsCheckedAtLoad(string name)
    {
        JsonElement c = Case("phoneme_type", name);
        bool present = c.GetProperty("present").GetBoolean();
        string configPath = WriteConfig(root =>
        {
            root.Remove("phoneme_type");
            if (present)
            {
                // The raw JSON value: a string, null or a number.
                root["phoneme_type"] = JsonNode.Parse(c.GetProperty("value").GetRawText());
            }

            WriteCaseConfig(c, root);
        });

        if (c.TryGetProperty("expected_error", out JsonElement error))
        {
            InvalidOperationException ex = Assert.Throws<InvalidOperationException>(
                () => PiperConfig.LoadFromFile(configPath));
            AssertError("phoneme_type", error, ex);
            return;
        }

        PiperConfig config = PiperConfig.LoadFromFile(configPath);
        AssertCaseConfigLoaded(c, config);
        Assert.Equal(c.GetProperty("expected_kind").GetString(), PiperConfig.ResolvePhonemeType(config.PhonemeType));
    }

    /// <summary>
    /// The part function on the raw JSON value (an absent key is the default
    /// <see cref="JsonElement"/>), without a config file.
    /// </summary>
    /// <param name="name">The fixture case.</param>
    [Theory]
    [MemberData(nameof(PhonemeTypeCases))]
    public void PhonemeType_ParsesRawJsonValueAsFixture(string name)
    {
        JsonElement c = Case("phoneme_type", name);
        JsonElement value = c.GetProperty("present").GetBoolean() ? c.GetProperty("value") : default;

        if (c.TryGetProperty("expected_error", out JsonElement error))
        {
            InvalidOperationException ex = Assert.Throws<InvalidOperationException>(
                () => PiperConfig.ParsePhonemeType(value));
            AssertError("phoneme_type", error, ex);
            return;
        }

        Assert.Equal(c.GetProperty("expected_kind").GetString(), PiperConfig.ParsePhonemeType(value));
    }

    /// <summary>
    /// Through the model entry: a config file the fixture accepts loads into a
    /// <see cref="PiperModel"/>; a rejected one fails before the model is built.
    /// </summary>
    /// <param name="name">The fixture case.</param>
    [Theory]
    [MemberData(nameof(PhonemeTypeCases))]
    public void PhonemeType_ThroughModelLoad(string name)
    {
        JsonElement c = Case("phoneme_type", name);
        string modelPath = Path.Join(TextSanitizerContractTests.RepoRoot(), MultilingualModel);
        string configPath = WriteConfigFrom(modelPath + ".json", root =>
        {
            root.Remove("phoneme_type");
            if (c.GetProperty("present").GetBoolean())
            {
                root["phoneme_type"] = JsonNode.Parse(c.GetProperty("value").GetRawText());
            }

            WriteCaseConfig(c, root);
        });

        using var session = new InferenceSession(modelPath);
        if (c.TryGetProperty("expected_error", out JsonElement error))
        {
            InvalidOperationException ex = Assert.Throws<InvalidOperationException>(
                () => new PiperModel(session, PiperConfig.LoadFromFile(configPath)));
            AssertError("phoneme_type", error, ex);
            return;
        }

        PiperConfig config = PiperConfig.LoadFromFile(configPath);
        AssertCaseConfigLoaded(c, config);
        using var model = new PiperModel(session, config);
        Assert.True(model.SampleRate > 0);

        // The kind does not depend on the other keys: an openjtalk config
        // with two languages is still openjtalk. The phonemizer and the ID
        // layout the CLI picks from it are checked end to end in
        // PiperPlus.Cli.Tests/ConfigInterpretationCliTests.cs (the Core has
        // no text-to-phonemizer selection of its own).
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
    // default languages of a config without a language_id_map (#1442)
    // ----------------------------------------------------------------

    /// <summary>
    /// A config without a <c>language_id_map</c> (absent or <c>{}</c>) loads,
    /// also through the model entry, whatever its <c>language</c> block
    /// (upstream <c>en_GB</c> / <c>en_US</c>, <c>pt-PT</c>, <c>zh</c>) says:
    /// the block is not read. The Core has no language code of its own; the
    /// languages the text is read over (<c>expected_languages</c>) and the
    /// Swedish reading for the code <c>sv</c> are checked end to end in
    /// <c>PiperPlus.Cli.Tests/ConfigDefaultLanguagesCliTests.cs</c>.
    /// </summary>
    /// <param name="name">The fixture case.</param>
    [Theory]
    [MemberData(nameof(DefaultLanguagesCases))]
    public void DefaultLanguages_ConfigLoadsWithoutLanguageIdMap(string name)
    {
        JsonElement c = Case("default_languages", name);
        string modelPath = Path.Join(TextSanitizerContractTests.RepoRoot(), MultilingualModel);
        string configPath = WriteConfigFrom(modelPath + ".json", root =>
        {
            foreach (string key in new[] { "language", "language_id_map", "num_languages", "phoneme_type" })
            {
                root.Remove(key);
            }

            WriteCaseConfig(c, root);
        });

        PiperConfig config = PiperConfig.LoadFromFile(configPath);
        AssertCaseConfigLoaded(c, config);
        Assert.True(config.LanguageIdMap is null or { Count: 0 });

        // "bilingual" is kept as written (the CLI reads it over ja / en) and
        // is the multilingual kind; an absent key is multilingual.
        string? phonemeType = c.GetProperty("config").TryGetProperty("phoneme_type", out JsonElement kind)
            ? kind.GetString()
            : null;
        Assert.Equal(phonemeType, config.PhonemeType);
        Assert.Equal("multilingual", PiperConfig.ResolvePhonemeType(config.PhonemeType));

        using var session = new InferenceSession(modelPath);
        using var model = new PiperModel(session, config);
        Assert.True(model.SampleRate > 0);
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

        // The config value as JSON: null (absent), an integer, a fraction, a string or a boolean.
        JsonElement configDim = c.GetProperty("config_dim");

        if (c.TryGetProperty("expected_error", out JsonElement error))
        {
            InvalidOperationException ex = Assert.Throws<InvalidOperationException>(
                () => SpeakerEmbeddingWidth.Resolve(hasInput, graphDim, configDim));
            AssertError("speaker_embedding_dim", error, ex);
            return;
        }

        Assert.Equal(ExpectedDim(c), SpeakerEmbeddingWidth.Resolve(hasInput, graphDim, configDim));
    }

    /// <summary>
    /// Through the production entry: <see cref="PiperConfig.LoadFromFile"/>
    /// reads a config.json with the case's <c>speaker_embedding_dim</c> and
    /// <see cref="PiperModel"/> loads a small ONNX graph whose
    /// <c>speaker_embedding</c> input is as wide as the case's
    /// <c>graph_dim</c> (static, dynamic or absent).
    /// </summary>
    /// <param name="name">The fixture case.</param>
    [Theory]
    [MemberData(nameof(SpeakerEmbeddingDimCases))]
    public void SpeakerEmbeddingDim_ThroughModelLoad(string name)
    {
        JsonElement c = Case("speaker_embedding_dim", name);
        JsonElement graph = c.GetProperty("graph_dim");
        byte[] onnx = graph.ValueKind switch
        {
            JsonValueKind.Null => TinyOnnx.Identity("x", null),
            JsonValueKind.Number => TinyOnnx.Identity("speaker_embedding", graph.GetInt32()),
            _ => TinyOnnx.Identity("speaker_embedding", null),
        };
        JsonElement configDim = c.GetProperty("config_dim");
        string configPath = WriteConfig(root =>
        {
            if (configDim.ValueKind != JsonValueKind.Null)
            {
                root["speaker_embedding_dim"] = JsonNode.Parse(configDim.GetRawText());
            }
        });

        using var session = new InferenceSession(onnx);
        if (c.TryGetProperty("expected_error", out JsonElement error))
        {
            InvalidOperationException ex = Assert.Throws<InvalidOperationException>(
                () => new PiperModel(session, PiperConfig.LoadFromFile(configPath)));
            AssertError("speaker_embedding_dim", error, ex);
            return;
        }

        using var model = new PiperModel(session, PiperConfig.LoadFromFile(configPath));
        Assert.Equal(ExpectedDim(c), model.SpeakerEmbeddingDim);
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

    /// <summary>
    /// Like the Python runtime, a model without a <c>speaker_embedding</c>
    /// input needs no width, so even a value of the wrong JSON type does not
    /// fail its load; the public property still refuses to read it as a number.
    /// </summary>
    [Fact]
    public void Model_WithoutSpeakerEmbeddingInput_IgnoresNonIntegerConfigDim()
    {
        string modelPath = Path.Join(TextSanitizerContractTests.RepoRoot(), MultilingualModel);
        PiperConfig config = LoadConfigFrom(modelPath + ".json", root => root["speaker_embedding_dim"] = "192");

        using var model = new PiperModel(new InferenceSession(modelPath), config);

        Assert.Null(model.SpeakerEmbeddingDim);
        InvalidOperationException ex = Assert.Throws<InvalidOperationException>(() => config.SpeakerEmbeddingDim);
        Assert.StartsWith("piper-plus: speaker_embedding: invalid-config-dim", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ConfigSpeakerEmbeddingDim_SetInMemory_IsUsedAtLoad()
    {
        PiperConfig config = LoadConfig(root => root.Remove("speaker_embedding_dim"));
        Assert.Null(config.SpeakerEmbeddingDim);

        config.SpeakerEmbeddingDim = 256;
        Assert.Equal(256, config.SpeakerEmbeddingDim);
        using var session = new InferenceSession(TinyOnnx.Identity("speaker_embedding", null));
        using (var model = new PiperModel(session, config))
        {
            Assert.Equal(256, model.SpeakerEmbeddingDim);
        }

        config.SpeakerEmbeddingDim = null;
        InvalidOperationException ex = Assert.Throws<InvalidOperationException>(() => new PiperModel(session, config));
        Assert.StartsWith("piper-plus: speaker_embedding: dim-unknown", ex.Message, StringComparison.Ordinal);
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

    private static int? ExpectedDim(JsonElement c)
    {
        JsonElement expected = c.GetProperty("expected");
        return expected.ValueKind == JsonValueKind.Null ? null : expected.GetInt32();
    }

    private static void AssertError(string section, JsonElement code, Exception ex)
    {
        Assert.StartsWith(Section(section).GetProperty("error_prefix").GetString()!, ex.Message, StringComparison.Ordinal);
        Assert.Contains(code.GetString()!, ex.Message, StringComparison.Ordinal);
    }

    private static JsonElement Section(string name) => S_fixture.Value.RootElement.GetProperty(name);

    private static JsonElement Case(string section, string name) =>
        Section(section).GetProperty("cases").EnumerateArray()
            .Single(c => c.GetProperty("name").GetString() == name);

    /// <summary>
    /// Writes the case's optional <c>config</c> keys (e.g.
    /// <c>num_languages</c>, <c>language_id_map</c>) next to
    /// <c>phoneme_type</c>. A case without <c>config</c> adds nothing.
    /// </summary>
    private static void WriteCaseConfig(JsonElement c, JsonObject root)
    {
        if (!c.TryGetProperty("config", out JsonElement extra))
        {
            return;
        }

        foreach (JsonProperty p in extra.EnumerateObject())
        {
            root[p.Name] = JsonNode.Parse(p.Value.GetRawText());
        }
    }

    /// <summary>The case's <c>config</c> keys the test reads back reached the loaded config.</summary>
    private static void AssertCaseConfigLoaded(JsonElement c, PiperConfig config)
    {
        if (!c.TryGetProperty("config", out JsonElement extra))
        {
            return;
        }

        if (extra.TryGetProperty("num_languages", out JsonElement numLanguages))
        {
            Assert.Equal(numLanguages.GetInt32(), config.NumLanguages);
        }

        if (extra.TryGetProperty("language_id_map", out JsonElement map))
        {
            Assert.Equal(
                map.EnumerateObject().ToDictionary(p => p.Name, p => p.Value.GetInt32()),
                config.LanguageIdMap);
        }
    }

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

    private PiperConfig LoadConfigFrom(string basePath, Action<JsonObject> edit) =>
        PiperConfig.LoadFromFile(WriteConfigFrom(basePath, edit));

    private string WriteConfigFrom(string basePath, Action<JsonObject> edit)
    {
        JsonObject root = JsonNode.Parse(File.ReadAllText(basePath))!.AsObject();
        edit(root);
        string path = Path.Join(_dir, Guid.NewGuid().ToString("N") + ".json");
        File.WriteAllText(path, root.ToJsonString());
        return path;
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
