using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.Json.Serialization.Metadata;
using PiperPlus.Core.Inference;

namespace PiperPlus.Core.Config;

/// <summary>
/// Represents the deserialized config.json used by Piper TTS models.
/// All JSON keys use snake_case and are mapped via <see cref="JsonPropertyNameAttribute"/>.
/// </summary>
public sealed class PiperConfig
{
    // ----------------------------------------------------------------
    // Required fields
    // ----------------------------------------------------------------

    /// <summary>
    /// config.json's <c>num_speakers</c>; 0 when the key is absent or null.
    /// </summary>
    [JsonIgnore]
    public int NumSpeakers
    {
        get => ConfiguredNumSpeakers ?? 0;
        set => ConfiguredNumSpeakers = value;
    }

    /// <summary>The config's <c>num_speakers</c>, or <c>null</c> when absent or null.</summary>
    [JsonInclude]
    [JsonPropertyName("num_speakers")]
    internal int? ConfiguredNumSpeakers { get; set; }

    /// <summary>
    /// Maps each phoneme (single codepoint, including PUA U+E000-U+E01C) to an array of
    /// integer IDs.  Keys: "_"=PAD, "^"=BOS, "$"=EOS, plus language-specific phonemes.
    /// </summary>
    [JsonPropertyName("phoneme_id_map")]
    public Dictionary<string, int[]> PhonemeIdMap { get; set; } = null!;

    /// <summary>
    /// config.json's <c>phoneme_id_aliases</c>: alias key to canonical key,
    /// both <see cref="PhonemeIdMap"/> keys with the same ids
    /// (<c>docs/spec/phoneme-alias-contract.toml</c>). <c>null</c> when the
    /// key is absent or null (every published model). The alias keys encode
    /// like any other key; phoneme timing names an id by its canonical key
    /// (<see cref="TimingWriter.CalculateTimingFromConfig"/>)
    /// and <c>--phoneme-silence</c> refuses an alias key
    /// (<see cref="PhonemeSilenceProcessor.ThrowIfAliasKey"/>).
    /// </summary>
    [JsonIgnore]
    public Dictionary<string, string>? PhonemeIdAliases { get; set; }

    /// <summary>
    /// config.json's <c>phoneme_id_aliases</c> as written (the default when
    /// absent), checked and read into <see cref="PhonemeIdAliases"/> by
    /// <see cref="LoadFromFile"/>.
    /// </summary>
    [JsonInclude]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    [JsonPropertyName("phoneme_id_aliases")]
    internal JsonElement PhonemeIdAliasesJson { get; set; }

    /// <summary>
    /// The <c>audio</c> section. Optional: a config without it, or with
    /// <c>"audio": null</c>, reads as an empty section (sample rate 22050,
    /// the default hop size).
    /// </summary>
    [JsonPropertyName("audio")]
    public AudioConfig Audio { get; set; } = new();

    /// <summary>
    /// The <c>inference</c> section. Optional: a config without it reads as an
    /// empty section, so every scale falls back (see <see cref="InferenceScales"/>).
    /// </summary>
    [JsonPropertyName("inference")]
    public InferenceConfig Inference { get; set; } = new();

    // ----------------------------------------------------------------
    // Optional fields
    // ----------------------------------------------------------------

    /// <summary>
    /// Phoneme type recorded in config.json. Accepted values are exactly
    /// <c>openjtalk</c>, <c>bilingual</c> and <c>multilingual</c>; only an
    /// absent key means <c>multilingual</c>. Anything else, including a JSON
    /// <c>null</c> or a number, fails the load (see
    /// <see cref="ParsePhonemeType"/>, Issue #1082).
    /// </summary>
    [JsonPropertyName("phoneme_type")]
    [JsonConverter(typeof(PhonemeTypeJsonConverter))]
    public string? PhonemeType { get; set; }

    /// <summary>
    /// Optional width of the model's <c>speaker_embedding</c> input
    /// (<c>null</c> when config.json has no <c>speaker_embedding_dim</c>). The
    /// graph's static width wins and this value is checked against it; when
    /// the graph's axis is dynamic, this value is the width (Issue #1082).
    /// </summary>
    /// <exception cref="InvalidOperationException">
    /// On get, when config.json's value is not a JSON integer (a fraction, a
    /// string, a boolean), with the code <c>invalid-config-dim</c>. Loading a
    /// model with a <c>speaker_embedding</c> input fails the same way.
    /// </exception>
    [JsonIgnore]
    public int? SpeakerEmbeddingDim
    {
        get => SpeakerEmbeddingWidth.ConfigValue(SpeakerEmbeddingDimJson);
        set => SpeakerEmbeddingDimJson = value is int dim ? JsonInt(dim) : default;
    }

    /// <summary>
    /// config.json's <c>speaker_embedding_dim</c> as written: the default
    /// (<see cref="JsonValueKind.Undefined"/>) when the key is absent. Kept
    /// raw so a value of the wrong JSON type fails with
    /// <c>invalid-config-dim</c> only when the model has a
    /// <c>speaker_embedding</c> input, like the Python runtime.
    /// </summary>
    [JsonInclude]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    [JsonPropertyName("speaker_embedding_dim")]
    internal JsonElement SpeakerEmbeddingDimJson { get; set; }

    /// <summary>
    /// The bound a JSONL line's phoneme ids must stay below
    /// (<c>docs/spec/inference-input-contract.toml</c> <c>[phoneme_ids.jsonl]</c>
    /// <c>upper_bound</c>, first that applies): config.json's
    /// <c>num_symbols</c> when it is a JSON integer &gt; 0, else the largest id
    /// in <see cref="PhonemeIdMap"/> + 1, else <c>null</c> (no bound).
    /// </summary>
    [JsonIgnore]
    public long? PhonemeIdUpperBound
    {
        get
        {
            if (NumSymbolsJson.ValueKind == JsonValueKind.Number
                && NumSymbolsJson.TryGetInt64(out long numSymbols)
                && numSymbols > 0
                && NumSymbolsJson.GetRawText().IndexOfAny(['.', 'e', 'E']) < 0)
            {
                return numSymbols;
            }

            long max = -1;
            foreach (int[] ids in PhonemeIdMap?.Values ?? Enumerable.Empty<int[]>())
            {
                foreach (int id in ids)
                {
                    max = Math.Max(max, id);
                }
            }

            return max >= 0 ? max + 1 : null;
        }
    }

    /// <summary>
    /// config.json's <c>num_symbols</c> as written (the default when absent).
    /// <see cref="LoadFromFile"/> refuses a value that is not an integer
    /// (<see cref="ConfigDtypeCheck"/>); a config built otherwise may hold
    /// one, and it falls back (<see cref="PhonemeIdUpperBound"/>).
    /// </summary>
    [JsonInclude]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    [JsonPropertyName("num_symbols")]
    internal JsonElement NumSymbolsJson { get; set; }

    /// <summary>
    /// Legacy espeak-ng phonemizer config. piper-plus does NOT depend on
    /// espeak-ng (GPL-free design — see CONTRIBUTING.md "espeak-ng Policy");
    /// this property exists only for backward-compatible deserialization of
    /// older config.json files. New models should leave this <c>null</c>.
    /// No runtime reads it, so a value of another shape reads as <c>null</c>
    /// instead of failing the load (inference-input-contract.toml
    /// <c>[config_file.wrong_dtype]</c> ignored_keys).
    /// </summary>
    [JsonPropertyName("espeak")]
    [JsonConverter(typeof(IgnoreWrongTypeJsonConverter<EspeakConfig>))]
    public EspeakConfig? Espeak { get; set; }

    /// <summary>
    /// Maps speaker names to integer IDs, e.g. {"speaker_1": 0}.
    /// </summary>
    [JsonPropertyName("speaker_id_map")]
    public Dictionary<string, int>? SpeakerIdMap { get; set; }

    /// <summary>
    /// Maps phoneme codepoints to replacement phoneme codepoint arrays.
    /// </summary>
    [JsonPropertyName("phoneme_map")]
    public Dictionary<string, string[]>? PhonemeMap { get; set; }

    /// <summary>
    /// Number of languages for multilingual models.
    /// </summary>
    [JsonPropertyName("num_languages")]
    public int? NumLanguages { get; set; }

    /// <summary>
    /// Maps language codes (e.g. "ja", "en") to integer IDs for the <c>lid</c> ONNX input.
    /// </summary>
    [JsonPropertyName("language_id_map")]
    public Dictionary<string, int>? LanguageIdMap { get; set; }

    /// <summary>
    /// Number of prosody symbols (prosody models only). Not read by
    /// synthesis: a value of another type reads as <c>null</c>.
    /// </summary>
    [JsonPropertyName("prosody_num_symbols")]
    [JsonConverter(typeof(IgnoreWrongTypeJsonConverter<int?>))]
    public int? ProsodyNumSymbols { get; set; }

    /// <summary>
    /// Maps prosody symbol strings to ID arrays (prosody models only). Not
    /// read by synthesis: a value of another shape reads as <c>null</c>.
    /// </summary>
    [JsonPropertyName("prosody_id_map")]
    [JsonConverter(typeof(IgnoreWrongTypeJsonConverter<Dictionary<string, int[]>>))]
    public Dictionary<string, int[]>? ProsodyIdMap { get; set; }

    // ----------------------------------------------------------------
    // Static factory / search methods
    // ----------------------------------------------------------------

    /// <summary>
    /// Locate config.json using the standard search order:
    /// <list type="number">
    ///   <item><description><paramref name="explicitPath"/> if provided</description></item>
    ///   <item><description><c>PIPER_PLUS_DEFAULT_CONFIG</c> environment variable</description></item>
    ///   <item><description><c>{modelPath}.json</c> (e.g. model.onnx.json)</description></item>
    ///   <item><description><c>{modelDir}/config.json</c></description></item>
    /// </list>
    /// </summary>
    /// <returns>Resolved path, or <c>null</c> if none found.</returns>
    public static string? FindConfigPath(string? explicitPath, string? modelPath)
    {
        // 1. Explicit --config path
        if (!string.IsNullOrEmpty(explicitPath))
        {
            return File.Exists(explicitPath) ? explicitPath : null;
        }

        // 2. PIPER_PLUS_DEFAULT_CONFIG environment variable
        var envPath = Environment.GetEnvironmentVariable("PIPER_PLUS_DEFAULT_CONFIG");
        if (!string.IsNullOrEmpty(envPath) && File.Exists(envPath))
        {
            return envPath;
        }

        if (string.IsNullOrEmpty(modelPath))
        {
            return null;
        }

        // 3. {model_path}.json  (e.g. model.onnx.json)
        var modelJsonPath = modelPath + ".json";
        if (File.Exists(modelJsonPath))
        {
            return modelJsonPath;
        }

        // 4. {model_dir}/config.json
        var modelDir = Path.GetDirectoryName(modelPath);
        if (!string.IsNullOrEmpty(modelDir))
        {
            var dirConfigPath = Path.Join(modelDir, "config.json");
            if (File.Exists(dirConfigPath))
            {
                return dirConfigPath;
            }
        }

        return null;
    }

    /// <summary>
    /// Deserialize a <see cref="PiperConfig"/> from a JSON file on disk.
    /// Throws <see cref="FileNotFoundException"/> if the file does not exist
    /// (another <see cref="IOException"/> if it cannot be read). Every other
    /// failure has one <c>piper-plus: config: &lt;code&gt; (...)</c> line as
    /// its message (inference-input-contract.toml <c>[config_file]</c>): a
    /// <see cref="JsonException"/> for a file that is not JSON
    /// (<c>invalid-json</c>), and an <see cref="InvalidOperationException"/>
    /// when the top level is not an object (<c>invalid-json</c>), a value some
    /// runtime synthesizes with has the wrong JSON type or is out of range
    /// (<c>wrong-dtype</c> / <c>out-of-range</c>, followed by
    /// <c>" [&lt;configPath&gt;]"</c>; see <see cref="ConfigDtypeCheck"/>),
    /// or <c>phoneme_id_map</c> is missing (<c>missing-field</c>).
    /// </summary>
    /// <param name="configPath">The config.json path.</param>
    /// <returns>The config.</returns>
    public static PiperConfig LoadFromFile(string configPath)
    {
        if (!File.Exists(configPath))
        {
            throw new FileNotFoundException(
                $"Config file not found: {configPath}", configPath);
        }

        using FileStream stream = File.OpenRead(configPath);
        using JsonDocument document = ParseDocument(stream, configPath);
        JsonElement root = document.RootElement;
        if (root.ValueKind != JsonValueKind.Object)
        {
            throw new InvalidOperationException(
                $"{ErrorPrefix}invalid-json ({configPath}: the top level is "
                + $"{ConfigDtypeCheck.JsonTypeName(root)}, expected an object)");
        }

        if (ConfigDtypeCheck.FirstError(root) is { } error)
        {
            throw new InvalidOperationException($"{ErrorPrefix}{error} [{configPath}]");
        }

        PiperConfig config = root.Deserialize(PiperConfigJsonContext.Default.PiperConfig)!;
        Validate(config, configPath);
        return config;
    }

    /// <summary>
    /// config.json as a document (comments and trailing commas allowed, a
    /// UTF-8 BOM skipped); a file that is not JSON is <c>invalid-json</c>.
    /// </summary>
    private static JsonDocument ParseDocument(Stream stream, string path)
    {
        try
        {
            return JsonDocument.Parse(stream, new JsonDocumentOptions
            {
                CommentHandling = JsonCommentHandling.Skip,
                AllowTrailingCommas = true,
            });
        }
        catch (Exception ex) when (ex is JsonException or ArgumentException)
        {
            // Still a JsonException, as before the contract line (ArgumentException:
            // bytes that are not UTF-8).
            throw new JsonException(
                $"{ErrorPrefix}invalid-json ({path}: {ex.Message.ReplaceLineEndings(" ")})", ex);
        }
    }

    // ----------------------------------------------------------------
    // Validation
    // ----------------------------------------------------------------
    private static void Validate(PiperConfig config, string path)
    {
        if (config.PhonemeIdMap is null || config.PhonemeIdMap.Count == 0)
        {
            // One "piper-plus: config: missing-field" line in the CLIs
            // (inference-input-contract.toml [config_file.missing_field]).
            throw new InvalidOperationException(
                $"{ErrorPrefix}missing-field (phoneme_id_map is missing or empty in {path})");
        }

        // The audio and inference sections are optional (#1071, B-7):
        // "audio": null / "inference": null or no key reads as an empty
        // section, so the sample rate, hop size and every scale fall back.
        config.Audio ??= new AudioConfig();
        config.Inference ??= new InferenceConfig();

        ResolvePhonemeType(config.PhonemeType);
        config.PhonemeIdAliases = ReadPhonemeIdAliases(config.PhonemeIdAliasesJson, config.PhonemeIdMap, path);
    }

    /// <summary>
    /// config.json's <c>phoneme_id_aliases</c>
    /// (<c>docs/spec/phoneme-alias-contract.toml</c> <c>[config]</c>):
    /// <c>null</c> when absent or null; otherwise an object whose keys and
    /// string values are both <paramref name="idMap"/> keys with the same ids,
    /// and whose values are not keys of the object (no chain, no alias
    /// pointing at itself).
    /// </summary>
    /// <param name="raw">The raw value (the default when the key is absent).</param>
    /// <param name="idMap">The config's <c>phoneme_id_map</c>.</param>
    /// <param name="path">The config path, for the error.</param>
    /// <returns>Alias key to canonical key (ordinal), or <c>null</c>.</returns>
    /// <exception cref="InvalidOperationException">
    /// Any other value, as the line
    /// <c>piper-plus: config: phoneme_id_aliases: &lt;what is wrong&gt; [&lt;path&gt;]</c>.
    /// </exception>
    private static Dictionary<string, string>? ReadPhonemeIdAliases(
        JsonElement raw, Dictionary<string, int[]> idMap, string path)
    {
        if (raw.ValueKind is JsonValueKind.Undefined or JsonValueKind.Null)
        {
            return null;
        }

        if (raw.ValueKind != JsonValueKind.Object)
        {
            throw AliasError($"is {ConfigDtypeCheck.JsonTypeName(raw)}, expected an object of strings", path);
        }

        var aliases = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (JsonProperty entry in raw.EnumerateObject())
        {
            string name = QuoteKey(entry.Name);
            if (entry.Value.ValueKind != JsonValueKind.String)
            {
                throw AliasError($"{name} is {ConfigDtypeCheck.JsonTypeName(entry.Value)}, expected a string", path);
            }

            string canonical = entry.Value.GetString()!;
            if (!idMap.TryGetValue(entry.Name, out int[]? aliasIds))
            {
                throw AliasError($"alias {name} is not a phoneme_id_map key", path);
            }

            if (!idMap.TryGetValue(canonical, out int[]? canonicalIds))
            {
                throw AliasError($"canonical key {QuoteKey(canonical)} of {name} is not a phoneme_id_map key", path);
            }

            if (!aliasIds.AsSpan().SequenceEqual(canonicalIds))
            {
                throw AliasError(
                    $"{name} has ids {FormatIds(aliasIds)}, its canonical key {QuoteKey(canonical)} has {FormatIds(canonicalIds)}",
                    path);
            }

            // The reverse map leaves alias keys out, so a canonical key that
            // is itself an alias (a chain, or an alias pointing at itself)
            // would leave its id without a name.
            if (raw.TryGetProperty(canonical, out _))
            {
                throw AliasError($"canonical key {QuoteKey(canonical)} of {name} is itself an alias", path);
            }

            aliases[entry.Name] = canonical;
        }

        return aliases;
    }

    private static InvalidOperationException AliasError(string detail, string path) =>
        new($"{ErrorPrefix}phoneme_id_aliases: {detail} [{path}]");

    /// <summary>A key as a JSON string (see <see cref="ConfigDtypeCheck.MapKeyPath"/>).</summary>
    private static string QuoteKey(string key) => ConfigDtypeCheck.MapKeyPath(string.Empty, key)[1..^1];

    private static string FormatIds(int[] ids) =>
        "[" + string.Join(", ", ids.Select(id => id.ToString(CultureInfo.InvariantCulture))) + "]";

    /// <summary>Error prefix of a config.json value the runtime cannot use.</summary>
    internal const string ErrorPrefix = "piper-plus: config: ";

    /// <summary>
    /// The phonemizer config.json's raw <c>phoneme_type</c> selects, like
    /// <see cref="ResolvePhonemeType"/>: the default
    /// <see cref="JsonElement"/> (<see cref="JsonValueKind.Undefined"/>) is
    /// an absent key and means <c>multilingual</c>; a value that is not a
    /// string (<c>null</c>, a number) is unsupported.
    /// </summary>
    /// <param name="phonemeType">The raw JSON value, or the default when the key is absent.</param>
    /// <returns><c>"openjtalk"</c> or <c>"multilingual"</c>.</returns>
    /// <exception cref="InvalidOperationException">
    /// The value is not accepted, with the code <c>unsupported-phoneme-type</c>.
    /// </exception>
    internal static string ParsePhonemeType(JsonElement phonemeType) => phonemeType.ValueKind switch
    {
        JsonValueKind.Undefined => ResolvePhonemeType(null),
        JsonValueKind.String => ResolvePhonemeType(phonemeType.GetString()),
        _ => throw UnsupportedPhonemeType(phonemeType.GetRawText()),
    };

    /// <summary>
    /// The phonemizer a <c>phoneme_type</c> value selects: <c>openjtalk</c>,
    /// or <c>multilingual</c> for <c>multilingual</c>, the legacy alias
    /// <c>bilingual</c> and an absent key.
    /// </summary>
    /// <param name="phonemeType">The config's <c>phoneme_type</c>, or <c>null</c> when absent.</param>
    /// <returns><c>"openjtalk"</c> or <c>"multilingual"</c>.</returns>
    /// <exception cref="InvalidOperationException">
    /// Any other value (<c>espeak</c>, <c>text</c>, an unknown or empty
    /// string, other casing), with the code <c>unsupported-phoneme-type</c>.
    /// </exception>
    internal static string ResolvePhonemeType(string? phonemeType) => phonemeType switch
    {
        null or "multilingual" or "bilingual" => "multilingual",
        "openjtalk" => "openjtalk",
        _ => throw UnsupportedPhonemeType("\"" + phonemeType + "\""),
    };

    /// <summary>The load error for a <c>phoneme_type</c> written as <paramref name="shown"/>.</summary>
    /// <param name="shown">The value as it appears in config.json.</param>
    /// <returns>The exception to throw.</returns>
    internal static InvalidOperationException UnsupportedPhonemeType(string shown) => new(
        ErrorPrefix + "unsupported-phoneme-type (phoneme_type " + shown
        + " is not supported; use openjtalk, bilingual or multilingual)");

    private static JsonElement JsonInt(int value)
    {
        using JsonDocument document = JsonDocument.Parse(value.ToString(CultureInfo.InvariantCulture));
        return document.RootElement.Clone();
    }
}

/// <summary>
/// Reads <c>phoneme_type</c>: a string as is (checked by
/// <see cref="PiperConfig.ResolvePhonemeType"/> after the load); a JSON
/// <c>null</c> or any other type fails with <c>unsupported-phoneme-type</c>
/// instead of reading as an absent key or failing with a JSON type error.
/// </summary>
internal sealed class PhonemeTypeJsonConverter : JsonConverter<string>
{
    /// <inheritdoc/>
    public override bool HandleNull => true;

    /// <inheritdoc/>
    public override string? Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.String)
        {
            return reader.GetString();
        }

        using JsonDocument value = JsonDocument.ParseValue(ref reader);
        throw PiperConfig.UnsupportedPhonemeType(value.RootElement.GetRawText());
    }

    /// <inheritdoc/>
    public override void Write(Utf8JsonWriter writer, string? value, JsonSerializerOptions options)
    {
        ArgumentNullException.ThrowIfNull(writer);
        if (value is null)
        {
            writer.WriteNullValue();
        }
        else
        {
            writer.WriteStringValue(value);
        }
    }
}

/// <summary>
/// Reads a config.json key no runtime synthesizes with (<c>espeak</c>,
/// <c>prosody_*</c>): a value <typeparamref name="T"/> cannot hold reads as
/// the default instead of failing the load, as every runtime ignores those
/// keys whatever their type (inference-input-contract.toml
/// <c>[config_file.wrong_dtype]</c> ignored_keys).
/// </summary>
/// <typeparam name="T">The property's type.</typeparam>
internal sealed class IgnoreWrongTypeJsonConverter<T> : JsonConverter<T>
{
    private static JsonTypeInfo<T> TypeInfo =>
        (JsonTypeInfo<T>)PiperConfigJsonContext.Default.GetTypeInfo(typeof(T))!;

    /// <inheritdoc/>
    public override T? Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        using JsonDocument value = JsonDocument.ParseValue(ref reader);
        try
        {
            return value.RootElement.Deserialize(TypeInfo);
        }
        catch (JsonException)
        {
            return default;
        }
    }

    /// <inheritdoc/>
    public override void Write(Utf8JsonWriter writer, T value, JsonSerializerOptions options) =>
        JsonSerializer.Serialize(writer, value, TypeInfo);
}

/// <summary>
/// "audio" section of config.json.
/// </summary>
public sealed class AudioConfig
{
    /// <summary>Output sample rate; 22050 when the key is absent or null.</summary>
    [JsonIgnore]
    public int SampleRate
    {
        get => ConfiguredSampleRate ?? 22050;
        set => ConfiguredSampleRate = value;
    }

    /// <summary>The config's <c>sample_rate</c>, or <c>null</c> when absent or null.</summary>
    [JsonInclude]
    [JsonPropertyName("sample_rate")]
    internal int? ConfiguredSampleRate { get; set; }

    /// <summary>
    /// Frame shift in samples; used for phoneme timing calculations.
    /// </summary>
    [JsonPropertyName("hop_size")]
    public int? HopSize { get; set; }
}

/// <summary>
/// "inference" section of config.json.
/// </summary>
/// <remarks>
/// A key the config omits reads as the fallback of
/// <see cref="InferenceScales"/>; <see cref="NoiseW"/> reads the legacy key
/// <c>noise_scale_w</c> when <c>noise_w</c> is absent. Synthesis resolves the
/// scales with <see cref="InferenceScales.Resolve"/>, where a value the
/// caller gives wins over these.
/// </remarks>
public sealed class InferenceConfig
{
    [JsonIgnore]
    public float NoiseScale
    {
        get => InferenceScales.Resolve(null, null, null, this).NoiseScale;
        set => ConfiguredNoiseScale = value;
    }

    [JsonIgnore]
    public float LengthScale
    {
        get => InferenceScales.Resolve(null, null, null, this).LengthScale;
        set => ConfiguredLengthScale = value;
    }

    [JsonIgnore]
    public float NoiseW
    {
        get => InferenceScales.Resolve(null, null, null, this).NoiseW;
        set => ConfiguredNoiseW = value;
    }

    /// <summary>The config's <c>noise_scale</c>, or <c>null</c> when absent.</summary>
    [JsonInclude]
    [JsonPropertyName("noise_scale")]
    internal float? ConfiguredNoiseScale { get; set; }

    /// <summary>The config's <c>length_scale</c>, or <c>null</c> when absent.</summary>
    [JsonInclude]
    [JsonPropertyName("length_scale")]
    internal float? ConfiguredLengthScale { get; set; }

    /// <summary>The config's <c>noise_w</c>, or <c>null</c> when absent.</summary>
    [JsonInclude]
    [JsonPropertyName("noise_w")]
    internal float? ConfiguredNoiseW { get; set; }

    /// <summary>The legacy key <c>noise_scale_w</c>, read only when <c>noise_w</c> is absent.</summary>
    [JsonInclude]
    [JsonPropertyName("noise_scale_w")]
    internal float? ConfiguredNoiseScaleW { get; set; }
}

/// <summary>
/// "espeak" section of config.json.
/// </summary>
public sealed class EspeakConfig
{
    [JsonPropertyName("voice")]
    public string? Voice { get; set; }
}

/// <summary>
/// Source-generated JSON serializer context for trim-safe / AOT-safe deserialization.
/// <see cref="JsonSerializerIsReflectionEnabledByDefault"/> is disabled in
/// Directory.Build.props, so this context is required.
/// </summary>
[JsonSerializable(typeof(PiperConfig))]
[JsonSerializable(typeof(EspeakConfig))]
[JsonSerializable(typeof(int?))]
[JsonSerializable(typeof(Dictionary<string, int[]>))]
[JsonSourceGenerationOptions(
    PropertyNameCaseInsensitive = false,
    ReadCommentHandling = JsonCommentHandling.Skip,
    AllowTrailingCommas = true)]
internal partial class PiperConfigJsonContext : JsonSerializerContext;
