using System.CommandLine;
using System.CommandLine.Parsing;
using System.Diagnostics.CodeAnalysis;
using System.Reflection;
using System.Text.Json;
using System.Text.Json.Serialization;

using Microsoft.Extensions.Logging;
using Microsoft.ML.OnnxRuntime;

using PiperPlus.Core.Config;
using PiperPlus.Core.Inference;
using PiperPlus.Core.Phonemize;
using PiperPlus.Core.Ssml;

namespace PiperPlus.Cli;

/// <summary>
/// JSONL input line deserialized from stdin.
/// </summary>
internal sealed class JsonlUtterance
{
    /// <summary>
    /// Kept raw here and read by <see cref="JsonlInput.PhonemeIds"/>: an
    /// array of JSON integers in <c>[0, num_symbols)</c>, else
    /// <c>piper-plus: phoneme_ids: &lt;code&gt;</c>
    /// (<c>docs/spec/inference-input-contract.toml</c> <c>[phoneme_ids.jsonl]</c>).
    /// </summary>
    [JsonPropertyName("phoneme_ids")]
    public JsonElement? PhonemeIds { get; set; }

    /// <summary>
    /// Kept raw here and read by <see cref="JsonlIdParser"/>: a JSON integer
    /// &gt;= 0, else <c>piper-plus: speaker_id: wrong-dtype</c> /
    /// <c>out-of-range</c> (<c>docs/spec/onnx-io-signature.toml</c>
    /// <c>[runtime_feed.jsonl_ids]</c>).
    /// </summary>
    [JsonPropertyName("speaker_id")]
    public JsonElement? SpeakerId { get; set; }

    /// <summary>
    /// Kept raw here and read by <see cref="JsonlIdParser"/>, as
    /// <see cref="SpeakerId"/>.
    /// </summary>
    [JsonPropertyName("language_id")]
    public JsonElement? LanguageId { get; set; }

    /// <summary>
    /// A language code, read like <c>--language</c> of one language
    /// (<see cref="Program.ResolveJsonlLanguage"/>): it gives the lid and, on
    /// a <see cref="Text"/> line, the G2P (<see cref="Program.JsonlTextLineLanguage"/>).
    /// <see cref="LanguageId"/> wins for both when the line has both
    /// (<c>docs/spec/cli-flag-contract.toml</c> <c>[language_resolution]</c>
    /// <c>jsonl_language_code</c> / <c>jsonl_text_line</c>).
    /// </summary>
    [JsonPropertyName("language")]
    public string? Language { get; set; }

    [JsonPropertyName("output_file")]
    public string? OutputFile { get; set; }

    /// <summary>
    /// Prosody features, one element per phoneme id: an object
    /// <c>{"a1":..,"a2":..,"a3":..}</c>, an array <c>[a1, a2, a3]</c> or null.
    /// Kept raw here and decoded by <see cref="JsonlProsodyParser"/>.
    /// </summary>
    [JsonPropertyName("prosody_features")]
    public JsonElement? ProsodyFeatures { get; set; }

    /// <summary>
    /// Text field for JSONL lines — when present, the CLI phonemizes this text
    /// instead of requiring pre-computed <see cref="PhonemeIds"/>.
    /// </summary>
    [JsonPropertyName("text")]
    public string? Text { get; set; }

    /// <summary>
    /// Speaker name resolved via <see cref="PiperConfig.SpeakerIdMap"/>.
    /// Used only when <see cref="SpeakerId"/> is absent (speaker_id takes precedence).
    /// </summary>
    [JsonPropertyName("speaker")]
    public string? Speaker { get; set; }

    /// <summary>
    /// Speaker embedding for zero-shot TTS, kept raw here and read by
    /// <see cref="JsonlInput.SpeakerEmbedding"/>: a flat array of finite
    /// numbers (else <c>piper-plus: speaker_embedding: wrong-dtype</c>, on
    /// every model), as wide as the model's <c>speaker_embedding</c> input
    /// (resolved when the model is loaded; another width, <c>[]</c> included,
    /// is <c>piper-plus: speaker_embedding: wrong-dim</c>). It wins over
    /// <c>--speaker-embedding</c>; only <c>null</c> / a missing key takes the
    /// flag's. A model that also declares <c>sid</c> still gets
    /// <see cref="SpeakerId"/> (<c>docs/spec/onnx-io-signature.toml</c>
    /// <c>[runtime_feed]</c> / <c>[runtime_feed.jsonl_speaker_embedding]</c>).
    /// </summary>
    [JsonPropertyName("speaker_embedding")]
    public JsonElement? SpeakerEmbedding { get; set; }
}

/// <summary>
/// Source-generated JSON context for trim/AOT-safe JSONL deserialization.
/// </summary>
[JsonSerializable(typeof(JsonlUtterance))]
[JsonSourceGenerationOptions(
    PropertyNameCaseInsensitive = false,
    ReadCommentHandling = JsonCommentHandling.Skip,
    AllowTrailingCommas = true)]
internal partial class CliJsonContext : JsonSerializerContext;

internal static partial class Program
{
    private static int Main(string[] args)
    {
        try
        {
            RootCommand rootCommand = BuildRootCommand();

            // The action's exceptions reach the catches below instead of
            // System.CommandLine's handler, which printed "Unhandled exception:"
            // and the stack trace for an output that could not be written.
            return rootCommand.Parse(args).Invoke(new InvocationConfiguration { EnableDefaultExceptionHandler = false });
        }
        catch (OutputFileException ex)
        {
            // One "piper-plus: <subsystem>: <code> (<path>)" line and exit 1
            // (docs/spec/output-file-contract.toml [error_line]).
            Console.Error.WriteLine(ex.Line);
            return 1;
        }
        catch (StdStreamClosedException)
        {
            // The reader went away: stop, no message, exit 0 ([std_device] broken_pipe).
            return 0;
        }
        catch (Exception ex)
        {
            WriteFatalDiagnostics(ex, Console.Error);
            return 1;
        }
    }

    /// <summary>
    /// Environment variable that overrides the model directory
    /// (<c>cache_directory.env_override</c> in
    /// <c>test/model_resolution_vectors.json</c>).
    /// </summary>
    internal const string ModelDirEnvVar = "PIPER_PLUS_MODEL_DIR";

    /// <summary>
    /// Model directory set by <see cref="ModelDirEnvVar"/>, or <c>null</c>
    /// when the variable is unset or empty.
    /// </summary>
    /// <returns>The directory from the environment, or <c>null</c>.</returns>
    internal static string? ModelDirFromEnvironment()
    {
        string? value = Environment.GetEnvironmentVariable(ModelDirEnvVar);
        return string.IsNullOrEmpty(value) ? null : value;
    }

    /// <summary>
    /// Parser of the float options (<c>--length-scale</c>, <c>--noise-scale</c>,
    /// <c>--noise-w</c>, <c>--sentence-silence</c>). System.CommandLine's
    /// built-in parser reads numbers in <see cref="System.Globalization.CultureInfo.CurrentCulture"/>,
    /// so under de-DE <c>0.8</c> became 8 and <c>0,8</c> was 0.8; under fr-FR
    /// <c>0.8</c> was an error (Issue #1080). The value is read with
    /// <see cref="System.Globalization.CultureInfo.InvariantCulture"/> and
    /// <see cref="System.Globalization.NumberStyles.Float"/> (no group
    /// separator), so a script means the same thing on every machine.
    /// </summary>
    /// <param name="result">The option's argument.</param>
    /// <returns>The value, or 0 with an error added to <paramref name="result"/>.</returns>
    internal static float ParseInvariantFloat(ArgumentResult result)
    {
        if (result.Tokens.Count == 0)
        {
            return 0f;
        }

        string token = result.Tokens[^1].Value;
        if (float.TryParse(
                token,
                System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture,
                out float value))
        {
            return value;
        }

        string optionName = result.Parent is OptionResult option ? option.Option.Name : "option";
        result.AddError($"Cannot parse argument '{token}' for option '{optionName}' as a number (use '.' as the decimal separator).");
        return 0f;
    }

    /// <summary>
    /// Reads the process working directory. A test replaces it to stand for a
    /// deleted one, where getcwd fails with ENOENT (FileNotFoundException).
    /// </summary>
    internal static Func<string> CurrentDirectory { get; set; } = Directory.GetCurrentDirectory;

    /// <summary>
    /// The directory of directory output: --output_dir if given, else the
    /// working directory, read here when a synthesis needs it rather than by a
    /// default-value factory, which System.CommandLine runs during Parse()
    /// (also for --version / --help; #784 / #735).
    /// </summary>
    internal static DirectoryInfo OutputDirectory(DirectoryInfo? given)
        => given ?? new DirectoryInfo(CurrentDirectory());

    internal static RootCommand BuildRootCommand()
    {
        // --model / -m
        var modelOption = new Option<string?>("--model", "-m")
        { Description = "Path to .onnx model file, or model name/alias for auto-download" };

        // --config / -c
        var configOption = new Option<FileInfo?>("--config", "-c")
        { Description = "Path to config.json (auto-detected if omitted)" };

        // --output_file / --output-file / -f
        var outputFileOption = new Option<string?>("--output_file", "--output-file", "-f")
        { Description = "Output WAV file path ('-' for stdout)" };

        // --output_dir / --output-dir / -d
        // No default-value factory: System.CommandLine runs those during
        // Parse(), --version and --help included, and getcwd fails in a
        // deleted working directory (FileNotFoundException, #784 / #735). The
        // working directory is read only for directory output (OutputDirectory).
        var outputDirOption = new Option<DirectoryInfo?>("--output_dir", "--output-dir", "-d")
        {
            Description = "Output directory (default: current directory)",
        };

        // --output_raw / --output-raw
        var outputRawOption = new Option<bool>("--output_raw", "--output-raw")
        { Description = "Output raw PCM int16 to stdout (no WAV header)" };

        // --speaker / -s
        var speakerOption = new Option<int>("--speaker", "-s")
        {
            Description = "Speaker ID (default: 0)",
            DefaultValueFactory = _ => 0,
        };

        // --speaker-embedding
        var speakerEmbeddingOption = new Option<string?>("--speaker-embedding")
        {
            Description = "Path to speaker embedding file (float32 values, raw binary or .npy). A zero-shot model takes as many values as its speaker_embedding input is wide (fewer are padded with zeros, more truncated); a model with speaker_embedding_mask takes them at its own width (e.g. 256)",
        };

        // --noise_scale / --noise-scale
        // The three scales have no option default: unset means config.json's
        // inference section, else 0.4 / 1.0 / 0.5 (InferenceScales, #1071).
        var noiseScaleOption = new Option<float?>("--noise_scale", "--noise-scale")
        {
            Description = "Generator noise scale (default: inference.noise_scale in config.json, else 0.4)",
            CustomParser = ParseInvariantNullableFloat,
        };

        // --length_scale / --length-scale
        var lengthScaleOption = new Option<float?>("--length_scale", "--length-scale")
        {
            Description = "Phoneme length scale (default: inference.length_scale in config.json, else 1.0)",
            CustomParser = ParseInvariantNullableFloat,
        };

        // --noise_w / --noise-w
        var noiseWOption = new Option<float?>("--noise_w", "--noise-w")
        {
            Description = "Duration predictor noise (default: inference.noise_w in config.json, else 0.5)",
            CustomParser = ParseInvariantNullableFloat,
        };

        // --sentence_silence / --sentence-silence
        var sentenceSilenceOption = new Option<float>("--sentence_silence", "--sentence-silence")
        {
            Description = "Seconds of silence after each sentence (default: 0.2)",
            DefaultValueFactory = _ => 0.2f,
            CustomParser = ParseInvariantFloat,
        };

        // --text / -t
        var textOption = new Option<string?>("--text", "-t")
        { Description = "Text to synthesize (alternative to JSONL stdin input)" };

        // --language
        // No default value: an omitted --language is told apart from an explicit
        // one and resolved from the config (DefaultTextLanguage, Issue #1070).
        var languageOption = new Option<string?>("--language")
        {
            Description = "Language of the G2P for --text mode: ja, en, zh, ko, es, fr, pt (Brazilian; also pt-BR / pt-br), " +
                          "pt-PT / pt-pt (European), sv, or combined (e.g. ja-en-zh-ko-es-fr-pt-sv). " +
                          "A code the model's language_id_map does not have is an error. " +
                          "A multilingual or bilingual model gets the phoneme ID layout it was trained on whatever the language " +
                          "(default: from the config: all the languages of its language_id_map; without one, ja-en-zh-es-fr-pt " +
                          "for multilingual, ja-en for bilingual, ja for openjtalk). " +
                          "Without a language_id_map a single code keeps those default languages, and on a multilingual model " +
                          "Latin-script text is read with the rules of es, fr, pt, pt-PT or sv (sv adds Swedish)",
        };

        // --json-input
        var jsonInputOption = new Option<bool>("--json-input")
        { Description = "Interpret stdin as JSONL" };

        // --debug
        var debugOption = new Option<bool>("--debug")
        { Description = "Enable DEBUG logging to stderr" };

        // --quiet / -q
        var quietOption = new Option<bool>("--quiet", "-q")
        { Description = "Disable all logging" };

        // --version
        var versionOption = new Option<bool>("--version")
        { Description = "Show version and exit" };

        // ================================================================
        // Phase 3 — new CLI options (14)
        // ================================================================

        // --use-cuda
        var useCudaOption = new Option<bool>("--use-cuda")
        { Description = "Use CUDA execution provider" };

        // --gpu-device-id
        var gpuDeviceIdOption = new Option<int>("--gpu-device-id")
        {
            Description = "CUDA GPU device ID",
            DefaultValueFactory = _ => 0,
        };

        // --phoneme_silence / --phoneme-silence (repeatable, one value each)
        var phonemeSilenceOption = new Option<string[]>("--phoneme_silence", "--phoneme-silence")
        {
            Description = "Phoneme silence: '<phoneme>:<seconds>' (legacy '<phoneme> <seconds>' accepted)",
            Arity = ArgumentArity.OneOrMore,
        };

        // --raw-phonemes
        var rawPhonemesOption = new Option<bool>("--raw-phonemes")
        { Description = "Read stdin lines as phonemes; BOS/EOS/PAD added as for text" };

        // --streaming (docs/spec/streaming-api-contract.toml): one sentence at a
        // time, each written to stdout before the next is synthesized.
        var streamingOption = new Option<bool>("--streaming")
        { Description = "Synthesize sentence by sentence, writing each sentence's raw PCM int16 (then --sentence-silence) to stdout as soon as it is synthesized (no WAV header); not with -f, -d, --output-timing or --test-mode" };

        // --output-timing
        var outputTimingOption = new Option<string?>("--output-timing")
        { Description = "Output phoneme timing to file" };

        // --timing-format
        var timingFormatOption = new Option<string>("--timing-format")
        {
            Description = "Timing format: json, tsv or srt",
            DefaultValueFactory = _ => "json",
        };

        // --custom-dict
        var customDictOption = new Option<string?>("--custom-dict")
        { Description = "Custom dictionary files (comma-separated)" };

        // --espeak_data (no-op): accepted so scripts written for the upstream Piper CLI
        // keep working. The C++ CLI no longer has this option.
        var espeakDataOption = new Option<string?>("--espeak_data")
        { Description = "espeak-ng data path (ignored in C# CLI)" };

        // --tashkeel_model (no-op, for C++ CLI compatibility)
        var tashkeelModelOption = new Option<string?>("--tashkeel_model")
        { Description = "libtashkeel model (ignored in C# CLI)" };

        // --no-warmup
        var noWarmupOption = new Option<bool>("--no-warmup")
        { Description = "Skip ORT warmup (dummy inference at startup)" };

        // --test-mode
        var testModeOption = new Option<bool>("--test-mode")
        { Description = "Skip ONNX inference (CI testing)" };

        // --list-models [LANG]
        var listModelsOption = new Option<string?>("--list-models")
        {
            Description = "List available models (optionally filter by language code)",
            Arity = ArgumentArity.ZeroOrOne,
        };

        // --download-model NAME
        var downloadModelOption = new Option<string?>("--download-model")
        { Description = "Download a model by name" };

        // --model-dir DIR
        var modelDirOption = new Option<DirectoryInfo?>("--model-dir")
        { Description = "Model download directory" };

        // Voice cloning options
        var referenceAudioOption = new Option<string?>("--reference-audio")
        { Description = "Reference audio file for voice cloning (WAV format)" };

        var speakerEncoderModelOption = new Option<string?>("--speaker-encoder-model")
        { Description = "Speaker encoder ONNX model path (required for --reference-audio)" };

        var rootCommand = new RootCommand("Piper Plus TTS — C# CLI")
        {
            modelOption,
            configOption,
            outputFileOption,
            outputDirOption,
            outputRawOption,
            speakerOption,
            speakerEmbeddingOption,
            noiseScaleOption,
            lengthScaleOption,
            noiseWOption,
            sentenceSilenceOption,
            textOption,
            languageOption,
            jsonInputOption,
            debugOption,
            quietOption,
            versionOption,

            // Phase 3 options
            useCudaOption,
            gpuDeviceIdOption,
            phonemeSilenceOption,
            rawPhonemesOption,
            streamingOption,
            outputTimingOption,
            timingFormatOption,
            customDictOption,
            espeakDataOption,
            tashkeelModelOption,
            noWarmupOption,
            testModeOption,
            listModelsOption,
            downloadModelOption,
            modelDirOption,

            // Voice cloning options
            referenceAudioOption,
            speakerEncoderModelOption,
        };

        rootCommand.SetAction((parseResult) =>
            {
                // --version: early exit
                if (parseResult.GetValue(versionOption))
                {
                    var version = Assembly.GetExecutingAssembly()
                        .GetCustomAttribute<AssemblyInformationalVersionAttribute>()
                        ?.InformationalVersion
                        ?? Assembly.GetExecutingAssembly().GetName().Version?.ToString()
                        ?? "unknown";
                    Console.WriteLine(version);
                    return Environment.ExitCode;
                }

                bool debug = parseResult.GetValue(debugOption);

                // When the audio or the timing goes to stderr (/dev/stderr), the
                // CLI writes nothing else there: no log line, no warning
                // (docs/spec/output-file-contract.toml [std_device]). An error
                // line still goes there, as no output is written then.
                bool outputOnStderr =
                    ClassifyOutputPath(parseResult.GetValue(outputFileOption)) == StdStream.Stderr
                    || ClassifyOutputPath(parseResult.GetValue(outputTimingOption)) == StdStream.Stderr;
                bool quiet = parseResult.GetValue(quietOption) || outputOnStderr;

                // ============================================================
                // --list-models / --download-model (early return, no model needed)
                // ============================================================
                if (parseResult.GetResult(listModelsOption) is not null)
                {
                    string? listModelsLang = parseResult.GetValue(listModelsOption);
                    ModelManager.ListModels(string.IsNullOrEmpty(listModelsLang) ? null : listModelsLang);
                    return Environment.ExitCode;
                }

                string? downloadModelName = parseResult.GetValue(downloadModelOption);
                if (!string.IsNullOrEmpty(downloadModelName))
                {
                    // Resolve alias to canonical key for better UX
                    VoiceInfo? resolvedVoice = ModelManager.FindVoice(downloadModelName);
                    string resolvedName = resolvedVoice?.Key ?? downloadModelName;
                    if (resolvedVoice is not null && resolvedName != downloadModelName)
                    {
                        LogInfo(quiet, $"Resolved '{downloadModelName}' -> '{resolvedName}'");
                    }

                    if (resolvedVoice is not null)
                    {
                        ShowModelNotice(downloadModelName, resolvedVoice.Key);
                    }

                    DirectoryInfo? dlModelDir = parseResult.GetValue(modelDirOption);
                    string targetDir = dlModelDir?.FullName
                        ?? ModelDirFromEnvironment()
                        ?? ModelManager.GetDefaultModelDir();

                    LogInfo(quiet, $"Downloading model '{resolvedName}' to {targetDir}...");

                    bool success = ModelManager.DownloadModelAsync(
                        resolvedName, targetDir, CancellationToken.None).GetAwaiter().GetResult();

                    if (!success)
                    {
                        Environment.ExitCode = 1;
                    }

                    return Environment.ExitCode;
                }

                // ============================================================
                // No-op options (C++ CLI compatibility)
                // ============================================================
                string? espeakData = parseResult.GetValue(espeakDataOption);
                if (!string.IsNullOrEmpty(espeakData))
                {
                    LogDebug(debug, quiet, $"--espeak_data ignored in C# CLI: {espeakData}");
                }

                string? tashkeelModel = parseResult.GetValue(tashkeelModelOption);
                if (!string.IsNullOrEmpty(tashkeelModel))
                {
                    LogDebug(debug, quiet, $"--tashkeel_model ignored in C# CLI: {tashkeelModel}");
                }

                // ============================================================
                // Phase 3 option values
                // ============================================================
                bool useCuda = parseResult.GetValue(useCudaOption);
                int gpuDeviceId = parseResult.GetValue(gpuDeviceIdOption);
                string[] phonemeSilenceSpecs = parseResult.GetValue(phonemeSilenceOption) ?? [];
                bool rawPhonemes = parseResult.GetValue(rawPhonemesOption);
                bool streaming = parseResult.GetValue(streamingOption);
                string? outputTimingPath = parseResult.GetValue(outputTimingOption);
                string timingFormat = parseResult.GetValue(timingFormatOption)!;
                string? customDictPaths = parseResult.GetValue(customDictOption);
                bool noWarmup = parseResult.GetValue(noWarmupOption);
                bool testMode = parseResult.GetValue(testModeOption);

                // --streaming writes raw PCM int16 to stdout and nothing else
                // (Issue #1089, docs/spec/streaming-api-contract.toml): an output
                // file or directory, a timing file or --test-mode the user gave
                // is refused before the model is loaded. A default (the implicit
                // output.wav of --text) is no reason to refuse.
                if (streaming)
                {
                    string? streamingConflict = StreamingConflict(
                        parseResult.GetResult(outputFileOption) is { Implicit: false },
                        parseResult.GetResult(outputDirOption) is { Implicit: false },
                        parseResult.GetResult(outputTimingOption) is { Implicit: false },
                        testMode);
                    if (streamingConflict is not null)
                    {
                        // No "[ERR] " so the line starts with the contract's wording.
                        Console.Error.WriteLine(
                            $"--streaming cannot be combined with {streamingConflict}: "
                            + "--streaming writes raw PCM int16 to stdout.");
                        Environment.ExitCode = 1;
                        return Environment.ExitCode;
                    }
                }

                // --model-dir: resolve from CLI > PIPER_PLUS_MODEL_DIR env
                DirectoryInfo? modelDirInfo = parseResult.GetValue(modelDirOption);
                if (modelDirInfo is null)
                {
                    string? envModelDir = ModelDirFromEnvironment();
                    if (envModelDir is not null)
                    {
                        modelDirInfo = new DirectoryInfo(envModelDir);
                        LogDebug(debug, quiet, $"{ModelDirEnvVar}: {envModelDir}");
                    }
                }

                // --gpu-device-id: resolve from CLI > PIPER_PLUS_GPU_DEVICE_ID env
                // (SessionFactory also handles this, but we resolve here for logging)
                if (gpuDeviceId == 0)
                {
                    var envGpu = Environment.GetEnvironmentVariable("PIPER_PLUS_GPU_DEVICE_ID");
                    if (!string.IsNullOrEmpty(envGpu) && int.TryParse(
                            envGpu,
                            System.Globalization.NumberStyles.Integer,
                            System.Globalization.CultureInfo.InvariantCulture,
                            out int envGpuId))
                    {
                        gpuDeviceId = envGpuId;
                        LogDebug(debug, quiet, $"PIPER_PLUS_GPU_DEVICE_ID: {envGpuId}");
                    }
                }

                // --speaker and a voice-cloning source (--speaker-embedding /
                // --reference-audio) may be given together: a graph that declares
                // sid gets the id beside the embedding, as in the library and the
                // other CLIs (cli-flag-contract.toml [speaker_resolution]
                // speaker_with_embedding, B-2 D4).
                // Check --noise-scale / --length-scale / --noise-w against the
                // ranges in docs/spec/inference-input-contract.toml [scales]
                // (Issue #1084) before resolving or downloading the model.
                // SynthesisInput.Validate holds the ranges; an empty input
                // runs only that check.
                if (!CheckScaleRanges(
                    parseResult.GetValue(noiseScaleOption),
                    parseResult.GetValue(lengthScaleOption),
                    parseResult.GetValue(noiseWOption)))
                {
                    Environment.ExitCode = 1;
                    return Environment.ExitCode;
                }

                // Resolve model path: CLI > env > error
                // --model now accepts file paths, model names, or aliases
                string? modelPath = parseResult.GetValue(modelOption);

                if (string.IsNullOrEmpty(modelPath))
                {
                    var envModel = Environment.GetEnvironmentVariable("PIPER_PLUS_DEFAULT_MODEL");
                    if (!string.IsNullOrEmpty(envModel))
                    {
                        modelPath = envModel;
                    }
                }

                // --test-mode does not require a real model when --text is used
                if (string.IsNullOrEmpty(modelPath) && !testMode)
                {
                    LogError("--model is required (or set PIPER_PLUS_DEFAULT_MODEL).");
                    Environment.ExitCode = 1;
                    return Environment.ExitCode;
                }

                // Resolve model name/alias to a file path (with auto-download)
                string? modelDirStr = modelDirInfo?.FullName;
                if (!testMode && !string.IsNullOrEmpty(modelPath))
                {
                    try
                    {
                        string resolvedModelPath = ModelManager.ResolveModelPathAsync(
                            modelPath, modelDirStr, CancellationToken.None).GetAwaiter().GetResult();
                        if (resolvedModelPath != modelPath)
                        {
                            LogInfo(quiet, $"Resolved model: {resolvedModelPath}");
                        }

                        // Usage notice (model-resolution.md §9): the raw input
                        // (name / alias / repo / URL / path) or the resolved
                        // file name. Not tied to --quiet.
                        ShowModelNotice(modelPath, resolvedModelPath);

                        modelPath = resolvedModelPath;
                    }
                    catch (FileNotFoundException ex)
                    {
                        // Neither a file nor a model name: one "piper-plus: model:
                        // missing" line (inference-input-contract.toml, case model-missing).
                        Console.Error.WriteLine($"piper-plus: model: missing ({modelPath}: {OneLine(ex.Message)})");
                        Environment.ExitCode = 1;
                        return Environment.ExitCode;
                    }
                    catch (InvalidOperationException ex)
                    {
                        LogError(ex.Message);
                        Environment.ExitCode = 1;
                        return Environment.ExitCode;
                    }
                }

                // Resolve config path
                FileInfo? configFileInfo = parseResult.GetValue(configOption);
                string? explicitConfig = configFileInfo?.FullName;
                string? configPath = PiperConfig.FindConfigPath(
                    explicitConfig, modelPath);

                // One "piper-plus: config: missing / unreadable" line
                // (inference-input-contract.toml [config_file]): an explicit
                // --config with no file there, one that cannot be read (a
                // directory), or no config.json beside the model. --test-mode
                // goes on without a config ([config_file.missing] not_covered).
                if (string.IsNullOrEmpty(configPath) && !testMode)
                {
                    Console.Error.WriteLine(ConfigNotFoundLine(explicitConfig, modelPath));
                    Environment.ExitCode = 1;
                    return Environment.ExitCode;
                }

                LogDebug(debug, quiet, $"Config path: {configPath}");

                PiperConfig? config = null;
                if (!string.IsNullOrEmpty(configPath))
                {
                    try
                    {
                        config = PiperConfig.LoadFromFile(configPath);
                    }
                    catch (Exception ex) when (ConfigErrorLine(ex, configPath) is { } configError)
                    {
                        Console.Error.WriteLine(configError);
                        Environment.ExitCode = 1;
                        return Environment.ExitCode;
                    }
                    catch (Exception ex)
                    {
                        // Any other failure to load is one contract line too.
                        Console.Error.WriteLine($"piper-plus: config: unreadable ({configPath}: {OneLine(ex.Message)})");
                        Environment.ExitCode = 1;
                        return Environment.ExitCode;
                    }
                }

                // ============================================================
                // Parse --phoneme_silence
                // ============================================================
                Dictionary<string, float>? phonemeSilenceMap = null;
                if (phonemeSilenceSpecs.Length > 0)
                {
                    try
                    {
                        phonemeSilenceMap = new Dictionary<string, float>();
                        foreach (string specification in phonemeSilenceSpecs)
                        {
                            foreach (var pair in PhonemeSilenceProcessor.Parse(specification))
                            {
                                phonemeSilenceMap[pair.Key] = pair.Value;
                            }
                        }

                        LogDebug(debug, quiet,
                            $"Phoneme silence: {phonemeSilenceMap.Count} entries");
                    }
                    catch (ArgumentException ex)
                    {
                        LogError($"Invalid --phoneme_silence: {ex.Message}");
                        Environment.ExitCode = 1;
                        return Environment.ExitCode;
                    }

                    // A key the model's phoneme_id_aliases lists is refused
                    // before the model is read, with one contract line
                    // (docs/spec/phoneme-alias-contract.toml [phoneme_silence]).
                    try
                    {
                        PhonemeSilenceProcessor.ThrowIfAliasKey(phonemeSilenceMap, config?.PhonemeIdAliases);
                    }
                    catch (ArgumentException ex)
                    {
                        Console.Error.WriteLine(ex.Message);
                        Environment.ExitCode = 1;
                        return Environment.ExitCode;
                    }
                }

                // ============================================================
                // Load --custom-dict + default dictionaries
                // ============================================================
                CustomDictionary? customDict = null;
                if (!string.IsNullOrEmpty(customDictPaths))
                {
                    // Explicit --custom-dict: load defaults first (lower priority),
                    // then user-specified files (higher priority wins via priority system).
                    customDict = new CustomDictionary();
                    customDict.LoadDefaults();
                    var paths = customDictPaths.Split(
                        ',',
                        StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
                    customDict.LoadDictionaries(paths);
                    LogDebug(debug, quiet,
                        $"Custom dictionary: {customDict.Count} entries from defaults + {paths.Length} file(s)");
                }
                else
                {
                    // No explicit --custom-dict: try loading default dictionaries
                    var defaultDict = new CustomDictionary();
                    defaultDict.LoadDefaults();
                    if (defaultDict.Count > 0)
                    {
                        customDict = defaultDict;
                        LogDebug(debug, quiet,
                            $"Loaded {defaultDict.Count} default dictionary entries");
                    }
                }

                // Gather synthesis parameters
                // null = not given: PiperSession resolves it from the config's
                // inference section, else the fallback (#1071).
                float? noiseScale = parseResult.GetValue(noiseScaleOption);
                float? lengthScale = parseResult.GetValue(lengthScaleOption);
                float? noiseW = parseResult.GetValue(noiseWOption);
                int speaker = parseResult.GetValue(speakerOption);
                float sentenceSilence = parseResult.GetValue(sentenceSilenceOption);
                bool outputRaw = parseResult.GetValue(outputRawOption);
                bool jsonInput = parseResult.GetValue(jsonInputOption);
                string? textInput = parseResult.GetValue(textOption);

                // Strip control characters before anything reads --text: the
                // custom dictionary, the short-text check, [[ ]], sentence
                // splitting and the checks below
                // (docs/spec/input-sanitize-contract.toml). A text of only
                // control characters is an empty text; --text "" reads stdin,
                // which a text that had characters must not silently do.
                if (!string.IsNullOrEmpty(textInput))
                {
                    textInput = TextSanitizer.StripControlChars(textInput);
                    if (textInput.Length == 0)
                    {
                        LogError("--text is empty after removing control characters.");
                        Environment.ExitCode = 1;
                        return Environment.ExitCode;
                    }
                }

                // --language "" is no --language: the config's default applies.
                string? explicitLanguage = ExplicitLanguage(parseResult.GetValue(languageOption));
                string language = explicitLanguage ?? DefaultTextLanguage(config);

                // A code the model's language_id_map does not have stops here,
                // before --test-mode, so that --test-mode rejects what synthesis
                // would reject; a model with no map warns once, unless --quiet
                // (Issue #1019). The error is printed even with --quiet.
                CliLanguage cliLanguage = ResolveCliLanguage(config, language, explicitLanguage is not null);
                if (cliLanguage.Error is not null)
                {
                    // One "piper-plus: language_id: unknown-language-code" line,
                    // no "[ERR] " (inference-input-contract.toml [language_id.error_codes]).
                    Console.Error.WriteLine(cliLanguage.Error);
                    Environment.ExitCode = 1;
                    return Environment.ExitCode;
                }

                // Without a map, a code no G2P reads cannot read text: --text
                // stops here with the one line, before the warning and before
                // the model is loaded (no_map_unknown_text_code). Over JSONL
                // the first "text" line stops with it (a "phoneme_ids" line
                // needs no G2P), so the warning is not printed before it.
                string? noG2pLanguageError = NoMapUnknownTextCodeError(config, language);
                if (noG2pLanguageError is not null && !string.IsNullOrEmpty(textInput))
                {
                    Console.Error.WriteLine(noG2pLanguageError);
                    Environment.ExitCode = 1;
                    return Environment.ExitCode;
                }

                bool jsonlInput = string.IsNullOrEmpty(textInput) && !rawPhonemes;
                if (cliLanguage.Warning is not null && !(noG2pLanguageError is not null && jsonlInput))
                {
                    LogWarning(quiet, cliLanguage.Warning);
                }

                string? outputFile = parseResult.GetValue(outputFileOption);
                DirectoryInfo? givenOutputDir = parseResult.GetValue(outputDirOption);

                // Validate --text and --json-input are mutually exclusive
                if (!string.IsNullOrEmpty(textInput) && jsonInput)
                {
                    LogError("--text and --json-input are mutually exclusive.");
                    Environment.ExitCode = 1;
                    return Environment.ExitCode;
                }

                // Resolve voice-cloning input into a speaker embedding (if provided).
                //   --speaker-embedding: NumPy .npy (float32 / float64) or raw float32
                //                        little-endian; see SpeakerEmbeddingFile.
                //   --reference-audio:   WAV file fed through SpeakerEncoder ONNX
                //                        (path supplied via --speaker-encoder-model).
                // Cross-runtime parity: src/rust/piper-cli/src/main.rs:381-390,
                //                       src/go/cmd/piper-plus/main.go:108-109,232-241.
                // An explicit --speaker is fed beside the embedding when the graph
                // declares sid (cli-flag-contract.toml [speaker_resolution]).
                float[]? speakerEmbedding = null;

                // true when speakerEmbedding came from --speaker-embedding: only that
                // file is fitted to a zero-shot model's width (#1422 / #1429).
                bool speakerEmbeddingFromFile = false;
                {
                    string? referenceAudioPath = parseResult.GetValue(referenceAudioOption);
                    string? speakerEmbeddingPath = parseResult.GetValue(speakerEmbeddingOption);
                    string? speakerEncoderModelPath = parseResult.GetValue(speakerEncoderModelOption);

                    if (!string.IsNullOrEmpty(speakerEmbeddingPath))
                    {
                        // Direct embedding file: NumPy .npy (shared rules, Issue #1422) or raw
                        // little-endian float32. SpeakerEmbeddingFile reads both and returns the
                        // values as stored; a malformed file is an InvalidDataException. Once the
                        // model is loaded they are fitted to a zero-shot model's width, or checked
                        // against it (wrong-dim, #1082).
                        try
                        {
                            speakerEmbedding = SpeakerEmbeddingFile.Load(speakerEmbeddingPath);
                            speakerEmbeddingFromFile = true;
                            LogInfo(
                                quiet,
                                $"Loaded speaker embedding from {speakerEmbeddingPath} ({speakerEmbedding.Length} values)");
                            LogDebug(
                                debug,
                                quiet,
                                $"Loaded speaker embedding: {speakerEmbedding.Length} dims from {speakerEmbeddingPath}");
                        }
                        catch (Exception ex) when (
                            ex is InvalidDataException or IOException or UnauthorizedAccessException)
                        {
                            // One "piper-plus: speaker_embedding: file-not-found" /
                            // "unreadable" line, no "[ERR] " (docs/spec/onnx-io-signature.toml
                            // [runtime_feed.cli]).
                            Console.Error.WriteLine(SpeakerEmbeddingFile.ErrorLine(ex, speakerEmbeddingPath));
                            Environment.ExitCode = 1;
                            return Environment.ExitCode;
                        }
                    }
                    else if (!string.IsNullOrEmpty(referenceAudioPath))
                    {
                        // Encode reference WAV via Speaker Encoder ONNX model. The
                        // files are checked before anything is loaded: the audio,
                        // then the encoder ("piper-plus: speaker_audio: missing" /
                        // "piper-plus: speaker_encoder: missing", cases
                        // speaker-audio-missing / speaker-encoder-missing).
                        if (string.IsNullOrEmpty(speakerEncoderModelPath))
                        {
                            Console.Error.WriteLine(
                                "piper-plus: speaker_encoder: missing (--reference-audio requires "
                                + "--speaker-encoder-model, the path to the speaker encoder ONNX model)");
                            Environment.ExitCode = 1;
                            return Environment.ExitCode;
                        }

                        if (!File.Exists(referenceAudioPath))
                        {
                            Console.Error.WriteLine($"piper-plus: speaker_audio: missing ({referenceAudioPath})");
                            Environment.ExitCode = 1;
                            return Environment.ExitCode;
                        }

                        if (!File.Exists(speakerEncoderModelPath))
                        {
                            Console.Error.WriteLine($"piper-plus: speaker_encoder: missing ({speakerEncoderModelPath})");
                            Environment.ExitCode = 1;
                            return Environment.ExitCode;
                        }

                        try
                        {
                            QuietOrtEnvironment.Ensure();
                            using var encoder = new SpeakerEncoder(speakerEncoderModelPath);
                            speakerEmbedding = encoder.EncodeFile(referenceAudioPath);
                            LogDebug(debug, quiet,
                                $"Encoded {referenceAudioPath} -> {speakerEmbedding.Length}-dim embedding");
                        }
                        catch (Exception ex) when (
                            ex is FileNotFoundException
                            or InvalidDataException
                            or NotSupportedException
                            or ArgumentException
                            or IOException
                            or OnnxRuntimeException)
                        {
                            LogError($"Failed to encode reference audio: {ex.Message}");
                            Environment.ExitCode = 1;
                            return Environment.ExitCode;
                        }
                    }
                }

                // ============================================================
                // --test-mode + --text: output phoneme IDs and exit
                // ============================================================
                if (testMode && !string.IsNullOrEmpty(textInput))
                {
                    LogDebug(debug, quiet, "[test-mode] Phonemizing text without inference.");

                    IPhonemizer phonemizer;
                    try
                    {
#pragma warning disable IL2026 // RequiresUnreferencedCode -- G2P engines resolved via reflection
                        phonemizer = ResolveTextModePhonemizer(language, config);
#pragma warning restore IL2026
                    }
                    catch (NotSupportedException ex)
                    {
                        LogError(ex.Message);
                        Environment.ExitCode = 1;
                        return Environment.ExitCode;
                    }

                    // Apply custom dict before phonemization
                    if (customDict is not null)
                    {
                        textInput = customDict.ApplyToText(textInput);
                    }

                    Dictionary<string, int[]> phonemeIdMap = phonemizer.GetPhonemeIdMap()
                                      ?? config?.PhonemeIdMap
                                      ?? new Dictionary<string, int[]>();

                    // Check for [[ phoneme ]] inline notation
                    List<TextOrPhonemes> testSegments = InlinePhonemeParser.Parse(textInput);
                    (long[] phonemeIdsLong, _) = testSegments.Any(s => s.IsPhonemes)
                        ? InlinePhonemeAssembler.Encode(testSegments, phonemizer, phonemeIdMap)
                        : PhonemeEncoder.EncodeDirect(phonemizer, textInput, phonemeIdMap);

                    Console.Error.WriteLine(
                        $"[test-mode] phoneme_ids({phonemeIdsLong.Length}): " +
                        $"[{string.Join(", ", phonemeIdsLong)}]");

                    return Environment.ExitCode;
                }

                // ============================================================
                // --test-mode + JSONL/raw-phonemes: parse and output IDs
                // ============================================================
                if (testMode)
                {
                    LogDebug(debug, quiet, "[test-mode] Processing stdin without inference.");

                    if (rawPhonemes)
                    {
                        using var stdinReader = new StreamReader(
                            Console.OpenStandardInput(), Console.InputEncoding);
                        int lineNum = 0;
                        string? line;
                        while ((line = stdinReader.ReadLine()) is not null)
                        {
                            // A blank line is no utterance
                            // (InlinePhonemeAssembler.IsBlankRawLine).
                            if (InlinePhonemeAssembler.IsBlankRawLine(line))
                            {
                                continue;
                            }

                            lineNum++;

                            // The IDs inference would get (Issue #1015). Without a
                            // config there is no phoneme map: echo the line.
                            if (config?.PhonemeIdMap is { } rawIdMap)
                            {
                                long[] rawIds = InlinePhonemeAssembler.EncodeRawLine(
                                    line.Trim(), rawIdMap, UsesTrainingLayout(config));
                                Console.Error.WriteLine(
                                    $"[test-mode] raw-phonemes line {lineNum}: phoneme_ids({rawIds.Length}): " +
                                    $"[{string.Join(", ", rawIds)}]");
                            }
                            else
                            {
                                Console.Error.WriteLine(
                                    $"[test-mode] raw-phonemes line {lineNum}: {line.Trim()}");
                            }
                        }

                        return Environment.ExitCode;
                    }

                    // JSONL: each line is checked as synthesis checks it (the
                    // line itself, speaker_id / language_id, speaker_embedding,
                    // the language_id against the model's language_id_map,
                    // phoneme_ids and prosody_features), so --test-mode rejects
                    // what synthesis would reject, with the same one line and
                    // the physical line number ([JSONL line N]).
                    // The warning of a language_id the model takes no ID for
                    // is printed once per run, as the one of --language.
                    bool languageIdWarned = false;

                    // The G2P of each language a text line reads, as in synthesis
                    // (jsonl_text_line), made once per language.
                    var testPhonemizers = new Dictionary<string, IPhonemizer>(StringComparer.Ordinal);
                    using var testStdin = new BufferedStream(Console.OpenStandardInput());
                    foreach ((int lineNum, string? line, string? utf8Error) in JsonlInput.ReadLines(testStdin))
                    {
                        if (line is null)
                        {
                            Console.Error.WriteLine(utf8Error + JsonlInput.LineSuffix(lineNum));
                            Environment.ExitCode = 1;
                            return Environment.ExitCode;
                        }

                        // A blank line is no utterance (InlinePhonemeAssembler.IsBlankRawLine).
                        if (InlinePhonemeAssembler.IsBlankRawLine(line))
                        {
                            continue;
                        }

                        try
                        {
                            JsonlUtterance utterance = JsonlInput.Parse(line);
                            _ = JsonlIdParser.Read(utterance.SpeakerId, "speaker_id");
                            int? testLanguageId = JsonlIdParser.Read(utterance.LanguageId, "language_id");
                            _ = JsonlInput.SpeakerEmbedding(utterance.SpeakerEmbedding);

                            JsonlLanguage testLanguage = ResolveJsonlLanguage(
                                config,
                                testLanguageId,
                                utterance.Language,
                                textLine: utterance.Text is { } lineText && TextSanitizer.StripControlChars(lineText).Length > 0);
                            if (testLanguage.Error is { } languageIdError)
                            {
                                throw new FormatException(languageIdError);
                            }

                            if (testLanguage.Warning is { } languageIdWarning && !languageIdWarned)
                            {
                                LogWarning(quiet, languageIdWarning);
                                languageIdWarned = true;
                            }

                            string testText = utterance.Text is { } rawTestText
                                ? TextSanitizer.StripControlChars(rawTestText)
                                : string.Empty;
                            if (testText.Length > 0)
                            {
                                // The line's own language picks its G2P, else
                                // --language (jsonl_text_line); a --language no
                                // G2P reads is rejected as in synthesis
                                // (no_map_unknown_text_code).
                                string? testG2pLanguage = JsonlTextLineLanguage(config, testLanguageId, utterance.Language);
                                if (testG2pLanguage is null && noG2pLanguageError is not null)
                                {
                                    throw new FormatException(noG2pLanguageError);
                                }

                                Console.Error.WriteLine(
                                    $"[test-mode] line {lineNum}: text=\"{utterance.Text}\"");

                                // The ids synthesis would feed (an SSML line is
                                // synthesized segment by segment: text only).
                                string testToPhon = customDict is not null ? customDict.ApplyToText(testText) : testText;
                                if (SsmlParser.IsSsml(testToPhon))
                                {
                                    continue;
                                }

                                string testG2p = testG2pLanguage ?? language;
                                if (!testPhonemizers.TryGetValue(testG2p, out IPhonemizer? testPhonemizer))
                                {
                                    try
                                    {
#pragma warning disable IL2026 // RequiresUnreferencedCode -- G2P engines resolved via reflection
                                        testPhonemizer = ResolveTextModePhonemizer(testG2p, config);
#pragma warning restore IL2026
                                    }
                                    catch (NotSupportedException ex)
                                    {
                                        LogError(ex.Message);
                                        Environment.ExitCode = 1;
                                        return Environment.ExitCode;
                                    }

                                    testPhonemizers[testG2p] = testPhonemizer;
                                }

                                (long[] textIds, _) = PhonemeEncoder.EncodeDirect(
                                    testPhonemizer,
                                    testToPhon,
                                    testPhonemizer.GetPhonemeIdMap() ?? config?.PhonemeIdMap ?? new Dictionary<string, int[]>());
                                Console.Error.WriteLine(
                                    $"[test-mode] line {lineNum}: phoneme_ids({textIds.Length}): " +
                                    $"[{string.Join(", ", textIds)}]");
                                continue;
                            }

                            long[] testIds = JsonlInput.PhonemeIds(utterance.PhonemeIds, config?.PhonemeIdUpperBound);
                            _ = JsonlProsodyParser.FromUtterance(utterance);
                            Console.Error.WriteLine(
                                $"[test-mode] line {lineNum}: phoneme_ids({testIds.Length}): " +
                                $"[{string.Join(", ", testIds)}]");
                        }
                        catch (FormatException ex)
                        {
                            // No "[ERR] " so the line matches the contract's "^piper-plus: ".
                            Console.Error.WriteLine(ex.Message + JsonlInput.LineSuffix(lineNum));
                            Environment.ExitCode = 1;
                            return Environment.ExitCode;
                        }
                    }

                    return Environment.ExitCode;
                }

                // ============================================================
                // Model/config must be available for inference modes
                // ============================================================
                if (string.IsNullOrEmpty(modelPath))
                {
                    LogError("--model is required (or set PIPER_PLUS_DEFAULT_MODEL).");
                    Environment.ExitCode = 1;
                    return Environment.ExitCode;
                }

                if (config is null)
                {
                    Console.Error.WriteLine(ConfigNotFoundLine(explicitConfig, modelPath));
                    Environment.ExitCode = 1;
                    return Environment.ExitCode;
                }

                LogDebug(debug, quiet, $"Model path: {modelPath}");
                LogDebug(debug, quiet, $"Sample rate: {config.Audio.SampleRate}");
                LogInfo(quiet, $"Loading model: {modelPath}");

                // Create ONNX InferenceSession via SessionFactory (CUDA-aware)
                InferenceSession session;
                try
                {
                    QuietOrtEnvironment.Ensure();
                    session = SessionFactory.Create(
                        modelPath,
                        useCuda: useCuda,
                        gpuDeviceId: gpuDeviceId);
                }
                catch (Exception ex)
                {
                    // One "piper-plus: model: invalid-onnx" line for a file ORT
                    // cannot load (case model-invalid-onnx), "missing" for one
                    // that went away.
                    Console.Error.WriteLine(ex is FileNotFoundException or DirectoryNotFoundException
                        ? $"piper-plus: model: missing ({modelPath})"
                        : $"piper-plus: model: invalid-onnx ({modelPath}: {OneLine(ex.Message)})");
                    Environment.ExitCode = 1;
                    return Environment.ExitCode;
                }

                // PiperModel interprets the config at load: an unsupported
                // phoneme_type and an unresolvable speaker_embedding width (#1082:
                // dim-unknown / config-dim-mismatch / invalid-config-dim) end the run
                // with that one "piper-plus: " line, exit 1.
                PiperModel loadedModel;
                try
                {
                    loadedModel = new PiperModel(session, config);
                }
                catch (InvalidOperationException ex)
                {
                    session.Dispose();
                    ReportSynthesisError(ex, "Failed to load model", line: null);
                    Environment.ExitCode = 1;
                    return Environment.ExitCode;
                }

                using PiperModel model = loadedModel;

                // --speaker against the model before any run, whatever the
                // input: negative, or >= num_speakers when config.json gives
                // more than one (inference-input-contract.toml [speaker_id]).
                try
                {
                    model.ValidateSpeakerId(speaker);
                }
                catch (ArgumentOutOfRangeException ex)
                {
                    Console.Error.WriteLine(ex.Message);
                    Environment.ExitCode = 1;
                    return Environment.ExitCode;
                }

                // A --speaker-embedding file is padded / cut to a zero-shot model's
                // width (speaker_embedding without speaker_embedding_mask; the width
                // resolved at load, model.SpeakerEmbeddingDim) with a warning
                // (#1422 / #1429, docs/spec/inference-input-contract.toml
                // [speaker_embedding.file]). A model with speaker_embedding_mask and
                // an encoded --reference-audio embedding take the values as they are;
                // another width is one "piper-plus: speaker_embedding: wrong-dim" line
                // from the session before any run.
                if (speakerEmbedding is not null && speakerEmbeddingFromFile)
                {
                    speakerEmbedding = SpeakerEmbeddingFile.FitToModel(
                        speakerEmbedding,
                        zeroShot: model.HasSpeakerEmbedding && !model.HasSpeakerEmbeddingMask,
                        model.SpeakerEmbeddingDim,
                        message => LogWarn(quiet, message));
                }

                LogInfo(quiet, $"Model loaded (speakers={config.NumSpeakers}, " +
                               $"hasSid={model.HasSpeakerId}, " +
                               $"hasLid={model.HasLanguageId}, " +
                               $"hasProsody={model.HasProsody})");

                // Warnings of the core (warmup, "piper-plus: durations:
                // wrong-dtype") go to stderr; with --debug also the inputs
                // fed to each run ("ONNX feed: ..."). With --output-timing the
                // durations warning of each synthesis is left out: the CLI prints
                // one "piper-plus: durations: <code>" line per timing file it does
                // not write instead (docs/spec/onnx-io-signature.toml [runtime_feed.cli]).
                var coreLogger = new StderrWarningLogger(outputOnStderr ? TextWriter.Null : Console.Error, debug && !quiet)
                {
                    DropDurationsWarnings = !string.IsNullOrEmpty(outputTimingPath),
                };

                // Why a timing file cannot be written for this model: missing /
                // wrong-dtype, or null when it has a float32 durations output.
                string? durationsProblem = DurationsProblem(session.OutputMetadata);

                // Warmup: run dummy inferences to eliminate ORT JIT overhead
                if (!noWarmup)
                {
                    LogDebug(debug, quiet, "Running ORT warmup...");
                    model.Warmup(logger: coreLogger);
                    LogDebug(debug, quiet, "ORT warmup complete");
                }

                // Language ID from the config's language_id_map (ResolveCliLanguage above)
                int languageId = cliLanguage.LanguageId;

                if (useCuda)
                {
                    LogDebug(debug, quiet, $"CUDA enabled (device_id={gpuDeviceId})");
                }

                // Create PiperSession for inference. It adds no sentence
                // silence of its own: the CLI adds --sentence-silence once per
                // sentence of plain text (TextStreaming, Issue #1503) and once
                // per --raw-phonemes / JSONL phoneme_ids utterance, never after
                // a --phoneme-silence phrase.
                var piperSession = new PiperSession(model) { Logger = coreLogger, SentenceSilenceSeconds = 0f };

                int sampleRate = model.SampleRate;

                // Determine output mode
                // In --text mode, default to "output.wav" when no output option is specified
                bool outputDirExplicit = parseResult.Tokens.Any(
                    t => t.Value is "--output-dir" or "--output_dir" or "-d");
                if (!string.IsNullOrEmpty(textInput)
                    && string.IsNullOrEmpty(outputFile)
                    && !outputDirExplicit)
                {
                    outputFile = "output.wav";
                }

                OutputMode outputMode;
                if (streaming)
                {
                    // --streaming forces raw stdout mode
                    outputMode = OutputMode.RawStdout;
                    LogDebug(debug, quiet, "Streaming mode: forcing raw PCM stdout output");
                }
                else if (outputRaw)
                {
                    outputMode = OutputMode.RawStdout;
                }
                else if (ClassifyOutputPath(outputFile) == StdStream.Stdout)
                {
                    // "-", and on POSIX /dev/stdout, /dev/fd/1 and
                    // /proc/self/fd/1: written to fd 1, never opened
                    // ([std_device]). /dev/stderr is a SingleFile path that
                    // WriteOutput sends to fd 2.
                    outputMode = OutputMode.WavStdout;
                }
                else if (!string.IsNullOrEmpty(outputFile))
                {
                    outputMode = OutputMode.SingleFile;
                }
                else
                {
                    outputMode = OutputMode.Directory;
                }

                // Only directory output has an output directory; the working
                // directory is read here, not at parse time (#784).
                DirectoryInfo? outputDir = outputMode == OutputMode.Directory
                    ? OutputDirectory(givenOutputDir)
                    : null;

                // --output-dir is created with its parents when missing; a path
                // that is not a directory is "piper-plus: output-dir:
                // not-a-directory" ([output_dir]).
                if (outputDir is not null)
                {
                    EnsureOutputDir(outputDir, outputDir.ToString());
                }

                LogDebug(debug, quiet, $"Output mode: {outputMode}");
                (float effectiveNoiseScale, float effectiveLengthScale, float effectiveNoiseW) =
                    InferenceScales.Resolve(noiseScale, lengthScale, noiseW, config.Inference);

                // The flags were checked above; a scale filled from the config's
                // inference section is checked here, as the contract checks the
                // values after unset ones are filled from the model config (#1084).
                if (!CheckScaleRanges(effectiveNoiseScale, effectiveLengthScale, effectiveNoiseW))
                {
                    Environment.ExitCode = 1;
                    return Environment.ExitCode;
                }

                LogDebug(debug, quiet,
                    $"Params: noise_scale={effectiveNoiseScale}, length_scale={effectiveLengthScale}, " +
                    $"noise_w={effectiveNoiseW}, speaker={speaker}");

                // ================================================================
                // --text mode: phonemize text directly
                // ================================================================
                if (!string.IsNullOrEmpty(textInput))
                {
                    // Apply custom dictionary before phonemization
                    if (customDict is not null)
                    {
                        string original = textInput;
                        textInput = customDict.ApplyToText(textInput);
                        if (textInput != original)
                        {
                            LogDebug(debug, quiet,
                                $"Custom dict: \"{original}\" -> \"{textInput}\"");
                        }
                    }

                    // Strategy C: detect short plain text for post-synthesis
                    // silence padding. WrapShortTextWithBreaks determines whether
                    // the text qualifies; if it does, we apply audio-level silence
                    // padding after synthesis instead of SSML wrapping. SSML input
                    // is never short text (docs/spec/short-text-contract.toml
                    // skip_if_ssml) and is synthesized by its own path below.
                    bool isShortText = TextStreaming.IsShortText(textInput);
                    if (isShortText)
                    {
                        LogDebug(debug, quiet,
                            $"Strategy C: short text detected ({textInput.Length} chars), " +
                            $"will pad {ShortTextProcessor.SilencePadMs}ms silence");
                    }

                    LogDebug(debug, quiet, $"Text mode: language={language}, text=\"{textInput}\"");

                    // Resolve phonemizer for the requested language
                    IPhonemizer phonemizer;
                    try
                    {
#pragma warning disable IL2026 // RequiresUnreferencedCode -- G2P engines resolved via reflection
                        phonemizer = ResolveTextModePhonemizer(language, config);
#pragma warning restore IL2026
                    }
                    catch (NotSupportedException ex)
                    {
                        LogError(ex.Message);
                        Environment.ExitCode = 1;
                        return Environment.ExitCode;
                    }

                    // Use the phonemizer's own ID map if available, else fall back to config
                    Dictionary<string, int[]> phonemeIdMap = phonemizer.GetPhonemeIdMap() ?? config.PhonemeIdMap;

                    // An SSML input is one unit (Issue #1089) synthesized by the
                    // SSML path below, which --streaming reaches too: its output
                    // mode is raw stdout, so the document is written as one
                    // chunk that already ends with the sentence silence
                    // (docs/spec/ssml-contract.toml [synthesis], #1080). The
                    // sentence loop would phonemize the markup as plain text.
                    if (streaming && !SsmlParser.IsSsml(textInput))
                    {
                        // Sentence-level streaming: synthesize one sentence at a
                        // time and write each to stdout as raw PCM. The whole
                        // input is not synthesized first (issue #1017). Each
                        // chunk ends with --sentence-silence (TextStreaming adds
                        // it); whitespace-only input is no chunk. The custom
                        // dictionary was applied to the input above, once.
                        using Stream stdout = Console.OpenStandardOutput();
                        IEnumerable<SentenceAudio> chunks = TextStreaming.SynthesizeSentences(
                            textInput,
                            sentence =>
                            {
                                (long[] ids, long[]? prosody) = InlinePhonemeAssembler.EncodeText(
                                    sentence, phonemizer, phonemeIdMap);
                                return (ids, model.HasProsody ? prosody : null);
                            },
                            (ids, prosody) => SynthesizeWithPhonemeSilence(
                                piperSession, ids, prosody,
                                speaker, languageId, noiseScale, lengthScale, noiseW,
                                phonemeSilenceMap, config, sampleRate,
                                speakerEmbedding, timingSink: null, model.HopSize),
                            sampleRate,
                            sentenceSilence);

                        int streamedCount = 0;
                        using IEnumerator<SentenceAudio> chunk = chunks.GetEnumerator();
                        while (true)
                        {
                            try
                            {
                                if (!chunk.MoveNext())
                                {
                                    break;
                                }
                            }
                            catch (Exception ex)
                            {
                                ReportSynthesisError(ex, "Synthesis failed for sentence", line: null);
                                Environment.ExitCode = 1;
                                return Environment.ExitCode;
                            }

                            StreamingWriter.WriteChunked(stdout, chunk.Current.Audio);
                            LogDebug(debug, quiet,
                                $"Streamed sentence: \"{chunk.Current.Text}\" ({chunk.Current.Audio.Length} samples)");
                            streamedCount++;
                        }

                        LogInfo(quiet, $"Streamed {streamedCount} sentence(s).");
                        return Environment.ExitCode;
                    }

                    // SSML (Issue #1080): synthesized segment by segment, as
                    // the Go and Rust CLIs do for --text. Detection is
                    // automatic (docs/spec/ssml-contract.toml [detection]).
                    if (SsmlParser.IsSsml(textInput))
                    {
                        short[] ssmlAudio;
                        try
                        {
                            ssmlAudio = SynthesizeSsml(
                                model, textInput,
                                segment => InlinePhonemeAssembler.EncodeText(segment, phonemizer, phonemeIdMap),
                                speaker, languageId, effectiveNoiseScale, effectiveLengthScale, effectiveNoiseW,
                                phonemeSilenceMap, config, sentenceSilence,
                                speakerEmbedding, coreLogger);
                        }
                        catch (Exception ex)
                        {
                            ReportSynthesisError(ex, "Synthesis failed", line: null);
                            Environment.ExitCode = 1;
                            return Environment.ExitCode;
                        }

                        WriteTextModeOutput(
                            outputMode, outputFile, outputDir,
                            ssmlAudio, sampleRate, quiet);

                        // Segmented synthesis has no aligned durations: the audio is
                        // written and --output-timing gets one "unavailable" line (or
                        // missing / wrong-dtype for a model without usable durations).
                        // After the audio, as a timing file is (output-file-contract
                        // [timing] after_audio).
                        WriteTimingOutput(
                            outputTimingPath, timingFormat, [], sampleRate,
                            unavailableReason: SsmlTimingUnavailable, durationsProblem);
                        if (streaming)
                        {
                            LogDebug(debug, quiet,
                                $"Streamed sentence: \"{textInput}\" ({ssmlAudio.Length} samples)");
                            LogInfo(quiet, "Streamed 1 sentence(s).");
                        }
                        else
                        {
                            LogInfo(quiet, "Synthesized 1 utterance(s).");
                        }

                        return Environment.ExitCode;
                    }

                    // Plain text: one inference per sentence, joined (Issue
                    // #1503, docs/spec/streaming-api-contract.toml
                    // [non_streaming]), as Python's PiperVoice.synthesize and
                    // the --streaming chunks above: per sentence its audio
                    // (with the Strategy C silences around it when the whole
                    // input is short), then --sentence-silence. With
                    // --phoneme-silence each sentence is then split into
                    // phrases. A [[ ]] inline span stays in one sentence.
                    var timingEntries = new List<TimingWriter.PhonemeTimingEntry>();
                    bool timingUnavailable = false;
                    short[] audio;
                    try
                    {
                        audio = TextStreaming.SynthesizeJoined(
                            textInput,
                            sentence =>
                            {
                                (long[] ids, long[]? prosody) = InlinePhonemeAssembler.EncodeText(
                                    sentence, phonemizer, phonemeIdMap);
                                return (ids, model.HasProsody ? prosody : null);
                            },
                            (ids, prosody, sentenceTiming) =>
                            {
                                LogDebug(debug, quiet, $"Encoded: {ids.Length} phoneme IDs");
                                return SynthesizeWithPhonemeSilence(
                                    piperSession, ids, prosody,
                                    speaker, languageId, noiseScale, lengthScale, noiseW,
                                    phonemeSilenceMap, config, sampleRate,
                                    speakerEmbedding, sentenceTiming, model.HopSize, () => timingUnavailable = true);
                            },
                            sampleRate,
                            sentenceSilence,
                            string.IsNullOrEmpty(outputTimingPath) ? null : timingEntries);
                    }
                    catch (Exception ex)
                    {
                        ReportSynthesisError(ex, "Synthesis failed", line: null);
                        Environment.ExitCode = 1;
                        return Environment.ExitCode;
                    }

                    WriteTextModeOutput(
                        outputMode, outputFile, outputDir,
                        audio, sampleRate, quiet);

                    // After the WAV was written: a WAV that cannot be written
                    // leaves no timing file (output-file-contract [timing]).
                    WriteTimingOutput(outputTimingPath, timingFormat, timingEntries, sampleRate, timingUnavailable ? NoDurationsReturned : null, durationsProblem);
                    LogInfo(quiet, "Synthesized 1 utterance(s).");

                    return Environment.ExitCode;
                }

                // ================================================================
                // --raw-phonemes mode: stdin lines are space-separated phonemes
                // ================================================================
                if (rawPhonemes)
                {
                    LogDebug(debug, quiet, "Raw phonemes mode: interpreting stdin as phoneme strings");

                    using var stdinReader = new StreamReader(
                        Console.OpenStandardInput(), Console.InputEncoding);

                    Stream? stdoutStream = (outputMode is OutputMode.RawStdout or OutputMode.WavStdout)
                        ? Console.OpenStandardOutput()
                        : null;

                    try
                    {
                        int utteranceIndex = 0;
                        string? line;

                        while ((line = stdinReader.ReadLine()) is not null)
                        {
                            // A blank line is no utterance: no audio, no file.
                            if (InlinePhonemeAssembler.IsBlankRawLine(line))
                            {
                                continue;
                            }

                            // One line is one utterance: the tokens (PUA resolution for
                            // "a:", "N_m", ...) framed in the model's layout, BOS/EOS and
                            // for multilingual the PAD, like [[ line ]] (Issue #1015).
                            // A line with no known token is the frame alone and is
                            // synthesized, as PiperVoice synthesizes [[ line ]].
                            long[] phonemeIdsLong = InlinePhonemeAssembler.EncodeRawLine(
                                line.Trim(), config.PhonemeIdMap, UsesTrainingLayout(config));

                            if (phonemeIdsLong.Length == 0)
                            {
                                // Only a map without "^", "$" and the line's tokens.
                                LogDebug(debug, quiet,
                                    $"Line {utteranceIndex + 1}: no phoneme IDs; skipping.");
                                utteranceIndex++;
                                continue;
                            }

                            LogDebug(debug, quiet,
                                $"Raw phonemes line {utteranceIndex}: " +
                                $"{phonemeIdsLong.Length} IDs, speaker={speaker}");

                            var timingEntries = new List<TimingWriter.PhonemeTimingEntry>();
                            bool timingUnavailable = false;
                            short[] audio;
                            try
                            {
                                // One line is one utterance, followed by one
                                // --sentence-silence (not one per phrase).
                                audio = TextStreaming.AppendSentenceSilence(
                                    SynthesizeWithPhonemeSilence(
                                        piperSession, phonemeIdsLong, null,
                                        speaker, languageId, noiseScale, lengthScale, noiseW,
                                        phonemeSilenceMap, config, sampleRate,
                                        speakerEmbedding, string.IsNullOrEmpty(outputTimingPath) ? null : timingEntries.AddRange, model.HopSize, () => timingUnavailable = true),
                                    sentenceSilence,
                                    sampleRate);
                            }
                            catch (Exception ex)
                            {
                                ReportSynthesisError(ex, $"Synthesis failed on line {utteranceIndex + 1}", line: utteranceIndex + 1);
                                Environment.ExitCode = 1;
                                return Environment.ExitCode;
                            }

                            WriteUtteranceOutput(
                                outputMode, stdoutStream, streaming,
                                outputFile, outputDir, null,
                                audio, sampleRate, utteranceIndex, quiet);
                            if (streaming)
                            {
                                LogDebug(debug, quiet,
                                    $"Streamed utterance {utteranceIndex + 1} ({audio.Length} samples)");
                            }

                            WriteTimingOutput(TimingPathForUtterance(outputTimingPath, utteranceIndex + 1), timingFormat, timingEntries, sampleRate, timingUnavailable ? NoDurationsReturned : null, durationsProblem);
                            utteranceIndex++;
                        }

                        LogInfo(quiet, $"Synthesized {utteranceIndex} utterance(s).");
                    }
                    finally
                    {
                        stdoutStream?.Dispose();
                    }

                    return Environment.ExitCode;
                }

                // ================================================================
                // JSONL stdin mode (existing behavior, extended)
                // ================================================================

                // Hint when stdin appears to be a terminal
                if (!jsonInput && !Console.IsInputRedirected)
                {
                    LogInfo(quiet, "Reading from stdin. Use --text for direct text input, " +
                                   "or pipe JSONL input. Press Ctrl+D (Unix) / Ctrl+Z (Windows) to end.");
                }

                // Lazily resolved phonemizer for JSONL "text" field processing
                // The G2P of each language a JSONL text line reads, made once
                // per language (cli-flag-contract.toml [language_resolution]
                // jsonl_text_line: a line's "language" / "language_id" picks
                // it, else --language).
                var jsonlPhonemizers = new Dictionary<string, IPhonemizer>(StringComparer.Ordinal);

                // Open stdout stream once for raw/wav stdout modes (avoid re-opening per utterance)
                {
                    Stream? stdoutStream = (outputMode is OutputMode.RawStdout or OutputMode.WavStdout)
                        ? Console.OpenStandardOutput()
                        : null;
                    try
                    {
                        // Read stdin line by line. utteranceIndex counts the
                        // utterances (it names the output files); an error names
                        // the physical stdin line, blank lines counted
                        // ([JSONL line N], inference-input-contract.toml [jsonl]).
                        int utteranceIndex = 0;

                        // The warning of a language_id the model takes no ID for
                        // is printed once per run, as the one of --language.
                        bool languageIdWarned = false;

                        // The bound a line's phoneme ids must stay below
                        // ([phoneme_ids.jsonl] upper_bound).
                        long? phonemeIdBound = config.PhonemeIdUpperBound;

                        using var jsonlStdin = new BufferedStream(Console.OpenStandardInput());
                        foreach ((int physicalLine, string? line, string? utf8Error) in JsonlInput.ReadLines(jsonlStdin))
                        {
                            if (line is null)
                            {
                                Console.Error.WriteLine(utf8Error + JsonlInput.LineSuffix(physicalLine));
                                Environment.ExitCode = 1;
                                return Environment.ExitCode;
                            }

                            if (string.IsNullOrWhiteSpace(line))
                            {
                                continue;
                            }

                            // The line and the fields the CLI feeds are checked
                            // before anything is synthesized: a line that is not a
                            // JSON object, speaker_id / language_id that are not
                            // JSON integers >= 0 (docs/spec/onnx-io-signature.toml
                            // [runtime_feed.jsonl_ids]), a speaker_embedding that
                            // is not an array of finite numbers
                            // ([runtime_feed.jsonl_speaker_embedding], on every
                            // model). Each is one "piper-plus: <field>: <code>"
                            // line and exit 1.
                            JsonlUtterance utterance;
                            int? lineSpeakerId;
                            int? lineLanguageId;
                            float[]? lineSpeakerEmbedding;
                            try
                            {
                                utterance = JsonlInput.Parse(line);
                                lineSpeakerId = JsonlIdParser.Read(utterance.SpeakerId, "speaker_id");
                                lineLanguageId = JsonlIdParser.Read(utterance.LanguageId, "language_id");
                                lineSpeakerEmbedding = JsonlInput.SpeakerEmbedding(utterance.SpeakerEmbedding);
                            }
                            catch (FormatException ex)
                            {
                                Console.Error.WriteLine(ex.Message + JsonlInput.LineSuffix(physicalLine));
                                Environment.ExitCode = 1;
                                return Environment.ExitCode;
                            }

                            // ---------------------------------------------------
                            // Resolve speaker: speaker_id > "speaker" name > CLI default
                            // (C++ compatible: speaker_id takes precedence; the
                            // line's id wins over --speaker, cli-flag-contract.toml
                            // [speaker_resolution] line_over_flag)
                            // ---------------------------------------------------
                            int uttSpeaker;
                            if (lineSpeakerId is int jsonlSpeakerId)
                            {
                                uttSpeaker = jsonlSpeakerId;
                            }
                            else if (!string.IsNullOrEmpty(utterance.Speaker)
                                && config.SpeakerIdMap is not null)
                            {
                                if (config.SpeakerIdMap.TryGetValue(
                                        utterance.Speaker, out int resolvedId))
                                {
                                    uttSpeaker = resolvedId;
                                    LogDebug(debug, quiet,
                                        $"Speaker name '{utterance.Speaker}' -> ID {resolvedId}");
                                }
                                else
                                {
                                    // C++ compatible: warn and continue (don't exit)
                                    LogInfo(
                                        quiet,
                                        $"Warning: Unknown speaker name '{utterance.Speaker}', using default speaker {speaker}");
                                    uttSpeaker = speaker;
                                }
                            }
                            else
                            {
                                uttSpeaker = speaker;
                            }

                            // The line's id against the model, before any run
                            // (inference-input-contract.toml [speaker_id]).
                            try
                            {
                                model.ValidateSpeakerId(uttSpeaker);
                            }
                            catch (ArgumentOutOfRangeException ex)
                            {
                                Console.Error.WriteLine(ex.Message + JsonlInput.LineSuffix(physicalLine));
                                Environment.ExitCode = 1;
                                return Environment.ExitCode;
                            }

                            // Resolve the line's language_id, else its "language"
                            // code (overrides the CLI default; language_id wins).
                            // An ID outside the model's languages is "piper-plus:
                            // language_id: out-of-range" and a code the map lacks
                            // "unknown-language-code", as an unknown --language is
                            // an error (Issue #1019, B-2 D9, B-3); a model without
                            // a map (and with num_languages <= 1 for an ID) takes
                            // no ID: a warning, and the CLI default is fed.
                            JsonlLanguage lineLanguage = ResolveJsonlLanguage(
                                config,
                                lineLanguageId,
                                utterance.Language,
                                textLine: utterance.Text is { } lineText && TextSanitizer.StripControlChars(lineText).Length > 0);
                            if (lineLanguage.Error is { } languageIdError)
                            {
                                Console.Error.WriteLine(languageIdError + JsonlInput.LineSuffix(physicalLine));
                                Environment.ExitCode = 1;
                                return Environment.ExitCode;
                            }

                            if (lineLanguage.Warning is { } languageIdWarning && !languageIdWarned)
                            {
                                LogWarning(quiet, languageIdWarning);
                                languageIdWarned = true;
                            }

                            int uttLanguageId = lineLanguage.LanguageId ?? languageId;

                            // Resolve speaker_embedding: the line's wins; only null
                            // or a missing key takes --speaker-embedding. An empty
                            // array is an embedding of the wrong width (wrong-dim
                            // from the session), not "none".
                            float[]? uttSpeakerEmbedding = lineSpeakerEmbedding ?? speakerEmbedding;

                            // ---------------------------------------------------
                            // JSONL "text" field: phonemize inline
                            // ---------------------------------------------------
                            long[] phonemeIdsLong;
                            long[]? prosodyFlat = null;

                            // A plain text (not SSML), synthesized sentence by
                            // sentence below (Issue #1503) instead of encoded here.
                            string? uttPlainText = null;

                            // An SSML text (Issue #1080), synthesized segment by
                            // segment below instead of encoded here.
                            string? uttSsml = null;

                            // The G2P of this text line (jsonl_text_line), for
                            // the SSML segments below too.
                            IPhonemizer? uttPhonemizer = null;

                            // Before the emptiness check, the custom dictionary and
                            // the short-text check (docs/spec/input-sanitize-contract.toml):
                            // a text of only control characters is an empty text.
                            string uttText = utterance.Text is { } rawText
                                ? TextSanitizer.StripControlChars(rawText)
                                : string.Empty;

                            if (uttText.Length > 0)
                            {
                                // The line's own language picks its G2P; a line
                                // with neither "language" nor "language_id"
                                // follows --language (jsonl_text_line).
                                string? lineG2pLanguage = JsonlTextLineLanguage(config, lineLanguageId, utterance.Language);

                                // A --language no G2P reads, on a model without a
                                // map, for a line that follows it: the one line,
                                // before this line's inference (no_map_unknown_text_code).
                                if (lineG2pLanguage is null && noG2pLanguageError is not null)
                                {
                                    Console.Error.WriteLine(noG2pLanguageError + JsonlInput.LineSuffix(physicalLine));
                                    Environment.ExitCode = 1;
                                    return Environment.ExitCode;
                                }

                                string g2pLanguage = lineG2pLanguage ?? language;
                                if (!jsonlPhonemizers.TryGetValue(g2pLanguage, out IPhonemizer? jsonlPhonemizer))
                                {
                                    try
                                    {
#pragma warning disable IL2026 // RequiresUnreferencedCode -- G2P engines resolved via reflection
                                        jsonlPhonemizer = ResolveTextModePhonemizer(g2pLanguage, config);
#pragma warning restore IL2026
                                    }
                                    catch (NotSupportedException ex)
                                    {
                                        LogError(ex.Message);
                                        Environment.ExitCode = 1;
                                        return Environment.ExitCode;
                                    }

                                    jsonlPhonemizers[g2pLanguage] = jsonlPhonemizer;
                                }

                                uttPhonemizer = jsonlPhonemizer;

                                string textToPhon = uttText;

                                // Apply custom dict
                                if (customDict is not null)
                                {
                                    textToPhon = customDict.ApplyToText(textToPhon);
                                }

                                // --streaming: a JSONL "text" entry is synthesized one
                                // sentence at a time and each sentence is written to
                                // stdout before the next, as --text --streaming does
                                // (Issue #1089). Before, the entry was synthesized whole.
                                // An SSML entry is one unit and takes the SSML path
                                // below, as without --streaming (#1080).
                                if (streaming && stdoutStream is not null && !SsmlParser.IsSsml(textToPhon))
                                {
                                    IPhonemizer entryPhonemizer = jsonlPhonemizer;
                                    Dictionary<string, int[]> entryIdMap = entryPhonemizer.GetPhonemeIdMap()
                                                      ?? config.PhonemeIdMap;
                                    int entrySpeaker = uttSpeaker;
                                    IEnumerable<SentenceAudio> entryChunks = TextStreaming.SynthesizeSentences(
                                        textToPhon,
                                        sentence =>
                                        {
                                            (long[] ids, long[]? prosody) = PhonemeEncoder.EncodeDirect(
                                                entryPhonemizer, sentence, entryIdMap);
                                            return (ids, model.HasProsody ? prosody : null);
                                        },
                                        (ids, prosody) => SynthesizeWithPhonemeSilence(
                                            piperSession, ids, prosody,
                                            entrySpeaker, uttLanguageId, noiseScale, lengthScale, noiseW,
                                            phonemeSilenceMap, config, sampleRate,
                                            uttSpeakerEmbedding, timingSink: null, model.HopSize),
                                        sampleRate,
                                        sentenceSilence);
                                    try
                                    {
                                        foreach (SentenceAudio sentenceAudio in entryChunks)
                                        {
                                            StreamingWriter.WriteChunked(stdoutStream, sentenceAudio.Audio);
                                            LogDebug(debug, quiet,
                                                $"Streamed sentence: \"{sentenceAudio.Text}\" ({sentenceAudio.Audio.Length} samples)");
                                        }
                                    }
                                    catch (Exception ex)
                                    {
                                        ReportSynthesisError(ex, $"Synthesis failed on JSONL line {physicalLine}", line: physicalLine, jsonl: true);
                                        Environment.ExitCode = 1;
                                        return Environment.ExitCode;
                                    }

                                    utteranceIndex++;
                                    continue;
                                }

                                phonemeIdsLong = [];
                                if (SsmlParser.IsSsml(textToPhon))
                                {
                                    uttSsml = textToPhon;
                                    LogDebug(debug, quiet, $"JSONL text line {utteranceIndex}: SSML input");
                                }
                                else
                                {
                                    // Strategy C (short text) is decided on the
                                    // whole line by TextStreaming.SynthesizeJoined.
                                    uttPlainText = textToPhon;
                                    LogDebug(debug, quiet, $"JSONL text line {utteranceIndex}: \"{textToPhon}\"");
                                }
                            }
                            else
                            {
                                // Standard phoneme_ids mode: JSON integers in
                                // [0, the model's symbol count), else one
                                // "piper-plus: phoneme_ids: <code>" line
                                // (inference-input-contract.toml [phoneme_ids.jsonl]);
                                // then prosody_features, before any padding.
                                try
                                {
                                    phonemeIdsLong = JsonlInput.PhonemeIds(utterance.PhonemeIds, phonemeIdBound);
                                    prosodyFlat = JsonlProsodyParser.FromUtterance(utterance);
                                }
                                catch (FormatException ex)
                                {
                                    // No "[ERR] " so the line matches the contract's "^piper-plus: ".
                                    Console.Error.WriteLine(ex.Message + JsonlInput.LineSuffix(physicalLine));
                                    Environment.ExitCode = 1;
                                    return Environment.ExitCode;
                                }
                            }

                            LogDebug(debug, quiet,
                                $"Utterance {utteranceIndex}: phonemes={phonemeIdsLong.Length}, " +
                                $"speaker={uttSpeaker}");

                            // Run inference (with optional --phoneme_silence splitting)
                            var timingEntries = new List<TimingWriter.PhonemeTimingEntry>();
                            bool timingUnavailable = false;
                            short[] audio;
                            try
                            {
                                if (uttSsml is not null)
                                {
                                    audio = SynthesizeSsml(
                                        model, uttSsml,
                                        segment => PhonemeEncoder.EncodeDirect(
                                            uttPhonemizer!, segment,
                                            uttPhonemizer!.GetPhonemeIdMap() ?? config.PhonemeIdMap),
                                        uttSpeaker, uttLanguageId, effectiveNoiseScale, effectiveLengthScale, effectiveNoiseW,
                                        phonemeSilenceMap, config, sentenceSilence,
                                        uttSpeakerEmbedding, coreLogger);

                                    // Segmented: no aligned durations for this line's timing file.
                                    timingUnavailable = true;
                                }
                                else if (uttPlainText is not null)
                                {
                                    // One inference per sentence, joined, each
                                    // sentence followed by --sentence-silence, as
                                    // --text (Issue #1503).
                                    IPhonemizer textPhonemizer = uttPhonemizer!;
                                    Dictionary<string, int[]> textIdMap = textPhonemizer.GetPhonemeIdMap()
                                                      ?? config.PhonemeIdMap;
                                    int textSpeaker = uttSpeaker;
                                    float[]? textEmbedding = uttSpeakerEmbedding;
                                    audio = TextStreaming.SynthesizeJoined(
                                        uttPlainText,
                                        sentence =>
                                        {
                                            (long[] ids, long[]? prosody) = PhonemeEncoder.EncodeDirect(
                                                textPhonemizer, sentence, textIdMap);
                                            return (ids, model.HasProsody ? prosody : null);
                                        },
                                        (ids, prosody, sentenceTiming) => SynthesizeWithPhonemeSilence(
                                            piperSession, ids, prosody,
                                            textSpeaker, uttLanguageId, noiseScale, lengthScale, noiseW,
                                            phonemeSilenceMap, config, sampleRate,
                                            textEmbedding, sentenceTiming, model.HopSize, () => timingUnavailable = true),
                                        sampleRate,
                                        sentenceSilence,
                                        string.IsNullOrEmpty(outputTimingPath) ? null : timingEntries);
                                }
                                else
                                {
                                    // A phoneme_ids line is one utterance, followed
                                    // by one --sentence-silence (not one per phrase).
                                    audio = TextStreaming.AppendSentenceSilence(
                                        SynthesizeWithPhonemeSilence(
                                            piperSession, phonemeIdsLong, prosodyFlat,
                                            uttSpeaker, uttLanguageId, noiseScale, lengthScale, noiseW,
                                            phonemeSilenceMap, config, sampleRate,
                                            uttSpeakerEmbedding, string.IsNullOrEmpty(outputTimingPath) ? null : timingEntries.AddRange, model.HopSize, () => timingUnavailable = true),
                                        sentenceSilence,
                                        sampleRate);
                                }
                            }
                            catch (Exception ex)
                            {
                                ReportSynthesisError(ex, $"Synthesis failed on JSONL line {physicalLine}", line: physicalLine, jsonl: true);
                                Environment.ExitCode = 1;
                                return Environment.ExitCode;
                            }

                            // Determine output target for this utterance
                            string? uttOutputFile = utterance.OutputFile;

                            WriteUtteranceOutput(
                                outputMode, stdoutStream, streaming,
                                outputFile, outputDir, uttOutputFile,
                                audio, sampleRate, utteranceIndex, quiet);
                            if (streaming)
                            {
                                LogDebug(debug, quiet,
                                    $"Streamed utterance {utteranceIndex + 1} ({audio.Length} samples)");
                            }

                            string? uttUnavailable = null;
                            if (timingUnavailable)
                            {
                                uttUnavailable = uttSsml is not null ? SsmlTimingUnavailable : NoDurationsReturned;
                            }

                            WriteTimingOutput(
                                TimingPathForUtterance(outputTimingPath, utteranceIndex + 1), timingFormat, timingEntries, sampleRate,
                                uttUnavailable, durationsProblem);
                            utteranceIndex++;
                        }

                        if (utteranceIndex == 0 && jsonInput)
                        {
                            LogError("No input received on stdin.");
                            Environment.ExitCode = 1;
                            return Environment.ExitCode;
                        }

                        LogInfo(quiet, $"Synthesized {utteranceIndex} utterance(s).");
                    }
                    finally
                    {
                        stdoutStream?.Dispose();
                    }
                }

                // Explicit fallthrough exit code: success unless an earlier
                // branch set Environment.ExitCode to non-zero. Returning the
                // int here is what makes C# pick the Func<ParseResult,int>
                // SetAction overload (vs the void-returning Action<ParseResult>
                // overload, which would cause Invoke() to always return 0 and
                // swallow validation errors).
                // See docs/csharp-cli-exit-code-rootcause.md for the diagnostic.
                return Environment.ExitCode;
            });

        return rootCommand;
    }

    // ----------------------------------------------------------------
    // Synthesis helpers
    // ----------------------------------------------------------------

    /// <summary>
    /// The <c>unavailable</c> reason for SSML input with <c>--output-timing</c>:
    /// the document is synthesized segment by segment, so no durations line
    /// up with its phonemes.
    /// </summary>
    private const string SsmlTimingUnavailable =
        "SSML input is synthesized segment by segment, so there are no aligned durations";

    /// <summary>The <c>unavailable</c> reason when a synthesis returned no durations.</summary>
    private const string NoDurationsReturned = "the synthesis returned no durations";

    /// <summary>
    /// Synthesize an SSML document (Issue #1080) with
    /// <see cref="SsmlSynthesizer.Synthesize"/>, the loop behind
    /// <see cref="PiperSession.SynthesizeText"/>: each segment is encoded
    /// with <paramref name="encode"/> and synthesized at
    /// <paramref name="lengthScale"/> × its rate, a <c>&lt;break&gt;</c> is
    /// silence, and <paramref name="sentenceSilence"/> ends the document once.
    /// </summary>
    /// <remarks>
    /// Each segment goes through <see cref="SynthesizeWithPhonemeSilence"/>,
    /// so <c>--phoneme-silence</c> applies inside a segment, as in the Go and
    /// Rust CLIs. The segments are synthesized by a session with no sentence
    /// silence of its own, reporting through <paramref name="logger"/>.
    /// </remarks>
    /// <returns>Mono int16 PCM audio.</returns>
    /// <exception cref="ArgumentException">The document is over the SSML size limit.</exception>
    private static short[] SynthesizeSsml(
        PiperModel model,
        string ssml,
        Func<string, (long[] PhonemeIds, long[]? ProsodyFlat)> encode,
        int speaker,
        int languageId,
        float noiseScale,
        float lengthScale,
        float noiseW,
        Dictionary<string, float>? phonemeSilenceMap,
        PiperConfig config,
        float sentenceSilence,
        float[]? speakerEmbedding,
        ILogger logger)
    {
        // The CLI's logger, so a non-float32 durations output warns here as in
        // the other paths (and is left out with --output-timing).
        var segmentSession = new PiperSession(model) { SentenceSilenceSeconds = 0f, Logger = logger };
        return SsmlSynthesizer.Synthesize(
            ssml,
            model.SampleRate,
            sentenceSilence,
            (segment, rate) =>
            {
                (long[] ids, long[]? prosody) = encode(segment);
                return SynthesizeWithPhonemeSilence(
                    segmentSession, ids, model.HasProsody ? prosody : null,
                    speaker, languageId, noiseScale, lengthScale * rate, noiseW,
                    phonemeSilenceMap, config, model.SampleRate,
                    speakerEmbedding, timingSink: null, model.HopSize);
            });
    }

    /// <summary>
    /// Synthesize one unit (a sentence of plain text, a <c>--raw-phonemes</c>
    /// or JSONL <c>phoneme_ids</c> line, an SSML segment), optionally
    /// splitting at phoneme silence boundaries.
    /// When <paramref name="phonemeSilenceMap"/> is <c>null</c>, performs a
    /// single inference call (normal path). Otherwise, splits the phoneme
    /// sequence via <see cref="PhonemeSilenceProcessor"/> and concatenates
    /// per-phrase audio with inserted silence gaps.
    /// </summary>
    /// <remarks>
    /// <paramref name="piperSession"/> adds no sentence silence (the CLI's
    /// sessions have <see cref="PiperSession.SentenceSilenceSeconds"/> 0):
    /// the caller adds <c>--sentence-silence</c> once after the unit
    /// (<see cref="TextStreaming"/>), so a phrase is followed by its phoneme
    /// silence only (Issue #1503). The timing entries are 0-based in the unit.
    /// </remarks>
    private static short[] SynthesizeWithPhonemeSilence(
        PiperSession piperSession,
        long[] phonemeIdsLong,
        long[]? prosodyFlat,
        int speaker,
        int languageId,
        float? noiseScale,
        float? lengthScale,
        float? noiseW,
        Dictionary<string, float>? phonemeSilenceMap,
        PiperConfig config,
        int sampleRate,
        float[]? speakerEmbedding,
        Action<List<TimingWriter.PhonemeTimingEntry>>? timingSink,
        int hopSize,
        Action? timingUnavailable = null)
    {
        // A graph that declares sid gets the speaker id also alongside an
        // embedding (docs/spec/onnx-io-signature.toml [runtime_feed] sid): a
        // JSONL line may carry both speaker_id and speaker_embedding. The
        // --speaker flag together with --speaker-embedding / --reference-audio
        // is still refused up front, as in the Rust and Go CLIs.
        int effectiveSpeaker = speaker;

        // Normal (non-split) path
        if (phonemeSilenceMap is null || phonemeSilenceMap.Count == 0)
        {
            var input = new SynthesisInput(
                PhonemeIds: phonemeIdsLong,
                SpeakerId: effectiveSpeaker,
                LanguageId: languageId,
                ProsodyFeatures: prosodyFlat,
                NoiseScale: noiseScale,
                LengthScale: lengthScale,
                NoiseW: noiseW,
                SpeakerEmbedding: speakerEmbedding);
            if (timingSink is null)
            {
                return piperSession.Synthesize(input);
            }

            var synthesis = piperSession.SynthesizeWithDurations(input);
            if (synthesis.Durations is null)
            {
                // No durations (no output, or not float32): the audio is
                // still written; the caller writes no timing file and warns.
                timingUnavailable?.Invoke();
                return synthesis.Audio;
            }

            // The ids fed (Strategy A pads included) with their durations,
            // shifted by the front trim, so the entries point into the
            // returned audio ([calculation.post_trim_offset], Issue #1447).
            timingSink(TimingWriter.CalculateTimingFromConfig(synthesis, config, sampleRate, hopSize));
            return synthesis.Audio;
        }

        // Split at phoneme silence boundaries
        List<PhonemeSilenceProcessor.Phrase> phrases = PhonemeSilenceProcessor.SplitAtPhonemeSilenceFromConfig(
            phonemeIdsLong, prosodyFlat,
            phonemeSilenceMap, config, sampleRate);

        var segments = new List<(short[] Audio, int SilenceSamples)>();
        int totalLength = 0;

        foreach (PhonemeSilenceProcessor.Phrase phrase in phrases)
        {
            if (phrase.PhonemeIds.Count == 0)
            {
                continue;
            }

            long[] phraseIds = phrase.PhonemeIds.ToArray();
            long[]? phraseProsody = phrase.ProsodyFlat?.ToArray();

            var input = new SynthesisInput(
                PhonemeIds: phraseIds,
                SpeakerId: effectiveSpeaker,
                LanguageId: languageId,
                ProsodyFeatures: phraseProsody,
                NoiseScale: noiseScale,
                LengthScale: lengthScale,
                NoiseW: noiseW,
                SpeakerEmbedding: speakerEmbedding);

            short[] phraseAudio;
            if (timingSink is null)
            {
                phraseAudio = piperSession.Synthesize(input);
            }
            else
            {
                var synthesis = piperSession.SynthesizeWithDurations(input);
                if (synthesis.Durations is null)
                {
                    timingUnavailable?.Invoke();
                }
                else
                {
                    float offsetMs = (float)totalLength / sampleRate * 1000;
                    var entries = TimingWriter.CalculateTimingFromConfig(synthesis, config, sampleRate, hopSize);
                    timingSink(entries.Select(e => e with { StartMs = e.StartMs + offsetMs, EndMs = e.EndMs + offsetMs }).ToList());
                }

                phraseAudio = synthesis.Audio;
            }

            segments.Add((phraseAudio, phrase.SilenceSamples));
            totalLength += phraseAudio.Length + phrase.SilenceSamples;
        }

        // Concatenate segments with silence gaps
        var result = new short[totalLength];
        int offset = 0;
        foreach ((short[]? audio, int silenceSamples) in segments)
        {
            audio.CopyTo(result.AsSpan(offset));
            offset += audio.Length;
            offset += silenceSamples; // zeros already initialized
        }

        return result;
    }

    // ----------------------------------------------------------------
    // Text mode helpers
    // ----------------------------------------------------------------

    /// <summary>
    /// Write synthesized audio to the appropriate output target for --text mode.
    /// Produces a single file named <c>0.wav</c> in directory mode.
    /// </summary>
    private static void WriteTextModeOutput(
        OutputMode outputMode,
        string? outputFile,
        DirectoryInfo? outputDir,
        short[] audio,
        int sampleRate,
        bool quiet)
    {
        switch (outputMode)
        {
            case OutputMode.RawStdout:
                {
                    using Stream stdout = Console.OpenStandardOutput();
                    WriteRawPcm(stdout, audio);
                    break;
                }

            case OutputMode.WavStdout:
                {
                    short[] samples = audio;
                    WriteStdout(stream => WavWriter.Write(stream, samples, sampleRate));
                    break;
                }

            case OutputMode.SingleFile:
                {
                    WriteWavOutput(OutputFileSubsystem, outputFile!, audio, sampleRate, quiet);
                    break;
                }

            case OutputMode.Directory:
                {
                    // The directory was made (EnsureOutputDir); nothing else is.
                    WriteWavOutput(OutputDirSubsystem, Path.Join(outputDir!.FullName, "0.wav"), audio, sampleRate, quiet);
                    break;
                }
        }
    }

    /// <summary>
    /// The first output option <c>--streaming</c> cannot be combined with,
    /// among those the user gave, or <c>null</c> (Issue #1089).
    /// </summary>
    /// <param name="outputFile">-f / --output-file was given.</param>
    /// <param name="outputDir">-d / --output-dir was given.</param>
    /// <param name="outputTiming">--output-timing was given.</param>
    /// <param name="testMode">--test-mode is on.</param>
    /// <returns>The canonical flag name, or <c>null</c> when nothing conflicts.</returns>
    private static string? StreamingConflict(bool outputFile, bool outputDir, bool outputTiming, bool testMode)
    {
        if (outputFile)
        {
            return "--output-file";
        }

        if (outputDir)
        {
            return "--output-dir";
        }

        if (outputTiming)
        {
            return "--output-timing";
        }

        return testMode ? "--test-mode" : null;
    }

    /// <summary>
    /// Write a single utterance's audio to the appropriate output target
    /// in JSONL/raw-phonemes mode. Handles streaming vs non-streaming output.
    /// </summary>
    private static void WriteUtteranceOutput(
        OutputMode outputMode,
        Stream? stdoutStream,
        bool streaming,
        string? outputFile,
        DirectoryInfo? outputDir,
        string? uttOutputFile,
        short[] audio,
        int sampleRate,
        int utteranceIndex,
        bool quiet)
    {
        // --streaming: always use StreamingWriter
        if (streaming && stdoutStream is not null)
        {
            StreamingWriter.WriteImmediate(stdoutStream, audio);
            return;
        }

        switch (outputMode)
        {
            case OutputMode.RawStdout:
                WriteRawPcm(stdoutStream!, audio);
                break;

            case OutputMode.WavStdout:
                WavWriter.Write(stdoutStream!, audio, sampleRate);
                break;

            case OutputMode.SingleFile:
                {
                    if (utteranceIndex > 0)
                    {
                        LogInfo(quiet, $"Warning: --output_file overwrites previous utterance ({outputFile})");
                    }

                    WriteWavOutput(OutputFileSubsystem, outputFile!, audio, sampleRate, quiet);
                    break;
                }

            case OutputMode.Directory:
                {
                    // Set for directory output (OutputDirectory).
                    DirectoryInfo dir = outputDir!;
                    string wavPath;
                    string subsystem = OutputDirSubsystem;
                    if (!string.IsNullOrEmpty(uttOutputFile))
                    {
                        // Security: prevent path traversal from JSONL output_file
                        if (uttOutputFile.Contains("..") || Path.IsPathRooted(uttOutputFile))
                        {
                            LogError($"Rejected output_file with path traversal or absolute path: {uttOutputFile}");
                            Environment.ExitCode = 1;
                            return;
                        }

                        wavPath = Path.GetFullPath(Path.Join(dir.FullName, uttOutputFile));
                        if (!wavPath.StartsWith(dir.FullName))
                        {
                            LogError($"Rejected output_file outside output directory: {uttOutputFile}");
                            Environment.ExitCode = 1;
                            return;
                        }

                        // A line's output_file is written by the rules of
                        // --output-file: its parent directory is not created
                        // (output-file-contract [missing_parent]).
                        subsystem = OutputFileSubsystem;
                    }
                    else
                    {
                        wavPath = Path.Join(
                            dir.FullName, $"{utteranceIndex}.wav");
                    }

                    WriteWavOutput(subsystem, wavPath, audio, sampleRate, quiet);
                    break;
                }
        }
    }

    // ----------------------------------------------------------------
    // Output helpers
    // ----------------------------------------------------------------

    /// <summary>
    /// Writes raw PCM int16 samples to the given stream (no WAV header).
    /// </summary>
    private static void WriteRawPcm(Stream stream, ReadOnlySpan<short> samples)
    {
        Span<byte> buffer = stackalloc byte[4096];
        int offset = 0;

        for (int i = 0; i < samples.Length; i++)
        {
            short sample = samples[i];
            buffer[offset++] = (byte)(sample & 0xFF);
            buffer[offset++] = (byte)((sample >> 8) & 0xFF);

            if (offset >= buffer.Length)
            {
                stream.Write(buffer[..offset]);
                offset = 0;
            }
        }

        if (offset > 0)
        {
            stream.Write(buffer[..offset]);
        }

        stream.Flush();
    }

    /// <summary>
    /// Checks the scales against docs/spec/inference-input-contract.toml
    /// [scales] (Issue #1084) through <see cref="SynthesisInput.Validate"/>
    /// (an empty input runs only that check). On failure prints
    /// <c>piper-plus: scales: &lt;code&gt; (...)</c> to stderr and returns false.
    /// </summary>
    private static bool CheckScaleRanges(float? noiseScale, float? lengthScale, float? noiseW)
    {
        try
        {
            new SynthesisInput(
                PhonemeIds: [],
                NoiseScale: noiseScale,
                LengthScale: lengthScale,
                NoiseW: noiseW).Validate();
            return true;
        }
        catch (ArgumentOutOfRangeException ex)
        {
            // No "[ERR] " so the line starts with "piper-plus: scales: ",
            // and without the " (Parameter '...')" that .NET appends.
            string message = ex.Message;
            string parameterSuffix = $" (Parameter '{ex.ParamName}')";
            if (message.EndsWith(parameterSuffix, StringComparison.Ordinal))
            {
                message = message[..^parameterSuffix.Length];
            }

            Console.Error.WriteLine(message);
            return false;
        }
    }

    /// <summary>
    /// <see cref="ParseInvariantFloat"/> for the scale flags, which have no
    /// option default: unset stays <c>null</c> so the config.json
    /// <c>inference</c> section can fill it (#1071).
    /// </summary>
    private static float? ParseInvariantNullableFloat(ArgumentResult result) => ParseInvariantFloat(result);

    // ----------------------------------------------------------------
    // Logging helpers — all output goes to stderr
    // ----------------------------------------------------------------
    private static void LogError(string message)
    {
        Console.Error.WriteLine($"[ERR] {message}");
    }

    /// <summary>A warning: --quiet keeps it quiet, unlike an error.</summary>
    private static void LogWarning(bool quiet, string message)
    {
        if (!quiet)
        {
            Console.Error.WriteLine($"[WRN] {message}");
        }
    }

    private static void LogInfo(bool quiet, string message)
    {
        if (!quiet)
        {
            Console.Error.WriteLine($"[INF] {message}");
        }
    }

    private static void LogWarn(bool quiet, string message)
    {
        if (!quiet)
        {
            Console.Error.WriteLine($"[WRN] {message}");
        }
    }

    private static void LogDebug(bool debug, bool quiet, string message)
    {
        if (debug && !quiet)
        {
            Console.Error.WriteLine($"[DBG] {message}");
        }
    }

    // ----------------------------------------------------------------
    // Model usage notice (docs/reference/model-resolution.md §9)
    // ----------------------------------------------------------------
    private static bool modelNoticeShown;

    /// <summary>
    /// Prints the usage notice of the first candidate that names a model with
    /// one, to stderr, at most once per process. Hidden only by
    /// <c>PIPER_PLUS_DISABLE_MODEL_NOTICE</c>, never by <c>--quiet</c>.
    /// </summary>
    private static void ShowModelNotice(params string?[] candidates)
    {
        if (modelNoticeShown || ModelManager.IsModelNoticeDisabled())
        {
            return;
        }

        foreach (string? candidate in candidates)
        {
            if (string.IsNullOrEmpty(candidate))
            {
                continue;
            }

            IReadOnlyList<string> notice = ModelManager.GetModelNotice(candidate);
            if (notice.Count == 0)
            {
                continue;
            }

            modelNoticeShown = true;
            foreach (string line in notice)
            {
                Console.Error.WriteLine(line);
            }

            Console.Error.WriteLine(ModelManager.ModelNoticeFooter);
            return;
        }
    }
}

internal enum OutputMode
{
    /// <summary>Write individual WAV files to output directory.</summary>
    Directory,

    /// <summary>Write a single WAV file to the specified path.</summary>
    SingleFile,

    /// <summary>Write WAV binary (with header) to stdout.</summary>
    WavStdout,

    /// <summary>Write raw PCM int16 (no header) to stdout.</summary>
    RawStdout,
}
