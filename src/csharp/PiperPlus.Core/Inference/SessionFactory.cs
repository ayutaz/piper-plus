using System.Diagnostics;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.ML.OnnxRuntime;

namespace PiperPlus.Core.Inference;

/// <summary>
/// Factory for creating ONNX Runtime <see cref="InferenceSession"/> instances
/// with optional CUDA execution provider support.
/// </summary>
/// <remarks>
/// <para>
/// Mirrors the C++ implementation in <c>piper.cpp:loadModel</c>, which configures
/// <c>SessionOptions</c> and conditionally appends the CUDA execution provider
/// via <c>AppendExecutionProvider_CUDA</c>.
/// </para>
/// <para>
/// When <c>useCuda</c> is <c>true</c> but the CUDA EP is not installed (i.e. the
/// <c>Microsoft.ML.OnnxRuntime.Gpu</c> package is absent), the factory logs a
/// warning and falls back to CPU execution rather than throwing.
/// </para>
/// <para>
/// The <c>testMode</c> parameter does not alter session creation.
/// The caller (<c>Program.cs</c>) is responsible for skipping <c>Synthesize()</c>
/// and outputting phoneme IDs only when test mode is active.
/// </para>
/// </remarks>
public static class SessionFactory
{
    /// <summary>
    /// Environment variable name for the default GPU device ID.
    /// Checked when <paramref name="gpuDeviceId"/> is left at its default value of 0.
    /// Mirrors the C++ <c>PIPER_PLUS_GPU_DEVICE_ID</c> environment variable.
    /// </summary>
    private const string GpuDeviceIdEnvVar = "PIPER_PLUS_GPU_DEVICE_ID";

    /// <summary>
    /// Environment variable to override the intra-op thread count. When set to an
    /// integer, the value is clamped to <c>[1, </c><see cref="MaxIntraThreads"/><c>]</c>
    /// (0 and negative values become 1) and overrides the auto-detected default.
    /// A value that is not an integer is ignored with a warning. Mirrors the Python
    /// <c>PIPER_PLUS_INTRA_THREADS</c> behaviour (ort_utils.py, issue #1081).
    /// </summary>
    internal const string IntraThreadsEnvVar = "PIPER_PLUS_INTRA_THREADS";

    /// <summary>
    /// Environment variable to skip ORT warmup. When set to <c>"1"</c>, <c>"true"</c>
    /// or <c>"yes"</c> (case-insensitive) <see cref="Warmup"/> returns immediately.
    /// Mirrors the Python <c>PIPER_PLUS_DISABLE_WARMUP</c> behaviour (ort_utils.py).
    /// </summary>
    internal const string DisableWarmupEnvVar = "PIPER_PLUS_DISABLE_WARMUP";

    /// <summary>
    /// Environment variable to skip the optimized model cache (.opt.onnx + .ok).
    /// When set to <c>"1"</c>, <c>"true"</c> or <c>"yes"</c> (case-insensitive),
    /// the cache is neither read nor written. Mirrors the Python
    /// <c>PIPER_PLUS_DISABLE_CACHE</c> behaviour (ort_utils.py).
    /// </summary>
    internal const string DisableCacheEnvVar = "PIPER_PLUS_DISABLE_CACHE";

    /// <summary>
    /// Monotonic sequence for optimized-model cache temp names.
    /// </summary>
    /// <remarks>
    /// Uniqueness needs two parts: <see cref="Environment.ProcessId"/>
    /// separates processes, this counter separates writers WITHIN one process.
    /// Neither a timestamp nor a truncated GUID is sufficient on its own -- a
    /// nanosecond clock returned the same value for two consecutive calls in
    /// the Rust port (measured), and an 8-hex-digit GUID prefix is only 32
    /// bits, which collided 6 times in 200,000 draws. A counter has no such
    /// window.
    /// </remarks>
    private static long tempCacheSeq;

    /// <summary>
    /// Returns the next temp-name sequence number.
    /// </summary>
    private static long NextTempCacheSeq() => Interlocked.Increment(ref tempCacheSeq);

    /// <summary>
    /// Returns a per-writer temp path next to <paramref name="optimizedPath"/>
    /// for ORT to write the optimized model to, before it is renamed onto
    /// <paramref name="optimizedPath"/>. The process id separates processes and
    /// the counter separates writers within one process.
    /// </summary>
    internal static string NewTempCachePath(string optimizedPath) =>
        $"{optimizedPath}.{Environment.ProcessId}.{NextTempCacheSeq():x8}.tmp";

    /// <summary>
    /// Default number of warmup inference runs.
    /// ORT JIT cache stabilises in 1-2 runs; 2 provides a safety margin.
    /// </summary>
    internal const int DefaultWarmupRuns = 2;

    /// <summary>
    /// Length of the dummy phoneme input used during warmup.
    /// Matches typical production input length (50-200) to warm ORT memory allocations.
    /// </summary>
    private const int WarmupPhonemeLength = 100;

    /// <summary>VITS 小モデルの intra-op スレッド上限。</summary>
    internal const int MaxIntraThreads = 4;

    /// <summary>
    /// Creates an ONNX <see cref="InferenceSession"/> for the given model,
    /// conditionally enabling the CUDA execution provider.
    /// </summary>
    /// <param name="modelPath">
    /// Path to the <c>.onnx</c> model file. Must exist on disk.
    /// </param>
    /// <param name="useCuda">
    /// When <c>true</c>, attempts to append the CUDA execution provider.
    /// Falls back to CPU with a warning if the CUDA EP is unavailable.
    /// </param>
    /// <param name="gpuDeviceId">
    /// CUDA device index. Defaults to <c>0</c>. When <c>0</c>, the factory also
    /// checks the <c>PIPER_PLUS_GPU_DEVICE_ID</c> environment variable for a fallback
    /// value, matching the C++ CLI behaviour.
    /// </param>
    /// <param name="testMode">
    /// Reserved for future use. Currently has no effect on session creation;
    /// test-mode inference skipping is handled by the CLI layer.
    /// </param>
    /// <param name="logger">
    /// Optional logger for diagnostic messages. Pass <c>null</c> to suppress output.
    /// </param>
    /// <returns>A configured <see cref="InferenceSession"/> ready for inference.</returns>
    /// <remarks>
    /// <para>
    /// <b>Side effect:</b> 初回呼び出し時、モデルと同じディレクトリに
    /// <c>{model}.opt.onnx</c> を生成する。このキャッシュファイルは
    /// ORT バージョンおよびデバイスに依存するため、変更後は削除して再生成が必要。
    /// 書き込み権限がない場合は警告を出力してスキップする（推論への影響なし）。
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">
    /// Thrown when <paramref name="modelPath"/> is null or empty.
    /// </exception>
    /// <exception cref="FileNotFoundException">
    /// Thrown when the model file does not exist at <paramref name="modelPath"/>.
    /// </exception>
    public static InferenceSession Create(
        string modelPath,
        bool useCuda = false,
        int gpuDeviceId = 0,
        bool testMode = false,
        ILogger? logger = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelPath);

        if (!File.Exists(modelPath))
        {
            throw new FileNotFoundException(
                $"Model file not found: {modelPath}", modelPath);
        }

        logger ??= NullLogger.Instance;

        // Resolve GPU device ID from environment variable when the caller
        // uses the default value (0), mirroring the C++ parseArgs behaviour.
        int resolvedDeviceId = ResolveGpuDeviceId(gpuDeviceId, logger);

        SessionOptions options = ConfigureSessionOptions(logger);

        if (useCuda)
        {
            TryAppendCudaProvider(options, resolvedDeviceId, logger);
        }

        // COLD-M5 + F1/D5: 最適化済みモデルキャッシュ
        // キャッシュパスにデバイス名を含める (D5: CPU/CUDA 混用防止)。
        // センチネルファイル (.ok) で書き込み完了を保証 (F1: 中断耐性)。
        var deviceLabel = useCuda ? $"cuda{resolvedDeviceId}" : "cpu";
        var optimizedPath = Path.ChangeExtension(modelPath, $".{deviceLabel}.opt.onnx");
        var sentinelPath = optimizedPath + ".ok";
        string effectiveModelPath;

        // Set only on the optimizing paths below; declared here so the
        // publish block after session creation can see it.
        string? tempOptimizedPath = null;

        // Set when the published cache failed to load: the rebuild must
        // replace it even though both files are there (on_load_failure).
        bool replacePublished = false;

        // PIPER_PLUS_DISABLE_CACHE: スキップキャッシュ読み書き (Python ort_utils.py と整合)
        bool cacheDisabled = IsTruthyEnv(DisableCacheEnvVar);

        // キャッシュ有効: .opt.onnx と .ok の両方が存在する場合のみ
        bool useCached = !cacheDisabled
            && File.Exists(optimizedPath)
            && File.Exists(sentinelPath);

        if (cacheDisabled)
        {
            logger.LogInformation(
                "Model cache disabled via {EnvVar}", DisableCacheEnvVar);
            effectiveModelPath = modelPath;
        }
        else if (useCached)
        {
            logger.LogInformation("Loading pre-optimized model from {Path}", optimizedPath);
            options.GraphOptimizationLevel = GraphOptimizationLevel.ORT_DISABLE_ALL;
            effectiveModelPath = optimizedPath;
        }
        else
        {
            // A .opt.onnx without its sentinel is NOT deleted here. The
            // publish below renames over it, and readers only use the cache
            // when both files exist, so leaving it is harmless. Deleting it
            // is not: it may be a cache another writer has just renamed into
            // place and is about to mark with .ok -- removing it then leaves
            // a lone .ok behind.
            // Contract: docs/spec/ort-session-contract.toml [cache.concurrency].

            // Point ORT at a per-writer TEMP path, never at optimizedPath
            // itself. Two sessions created concurrently for the same model
            // would otherwise ask ORT to write the same file at once; on
            // Windows the second open is denied and the constructor throws:
            //
            //   [ErrorCode:Fail] Load model from ...\zero-shot-test.cpu.opt.onnx
            //   failed:system error number 13
            //
            // which is issue #686. xUnit runs test collections in parallel, so
            // ZeroShotE2ETests hit it in the same millisecond while 1453 other
            // tests passed -- the reason it read as a flake for months. The
            // sentinel cannot help: it is written AFTER the file, so it cannot
            // protect the file while it is being produced.
            // Contract: docs/spec/ort-session-contract.toml [cache.concurrency].
            tempOptimizedPath = TrySetTempCachePath(options, optimizedPath, logger);
            effectiveModelPath = modelPath;
        }

        logger.LogDebug(
            "Creating InferenceSession for {ModelPath} (CUDA={UseCuda}, device={DeviceId}, testMode={TestMode})",
            effectiveModelPath, useCuda, resolvedDeviceId, testMode);

        InferenceSession session;
        try
        {
            session = new InferenceSession(effectiveModelPath, options);
        }
        catch (OnnxRuntimeException ex) when (useCached)
        {
            // A published cache can be replaced or removed between the
            // existence check above and ORT opening it; on Windows ORT then
            // fails with "system error number 13". The cache is optional, so
            // load the original model with fresh options instead.
            logger.LogWarning(
                "Could not load cached model {Path}: {Message} (loading the original model)",
                optimizedPath, ex.Message);
            options.Dispose();
            options = ConfigureSessionOptions();
            if (useCuda)
            {
                TryAppendCudaProvider(options, resolvedDeviceId, logger);
            }

            // Do not delete the cache: another writer may have just
            // published it. Optimize the original model into this writer's
            // temp and publish it over the unloadable cache instead.
            useCached = false;
            replacePublished = true;
            tempOptimizedPath = TrySetTempCachePath(options, optimizedPath, logger);
            effectiveModelPath = modelPath;
            session = new InferenceSession(effectiveModelPath, options);
        }

        // F1: セッション作成成功後にセンチネルファイルを書き込む
        // (cacheDisabled の場合は OptimizedModelFilePath を設定していないので
        // optimizedPath は生成されない → このブロックも自然にスキップされる)
        // Publish the cache: move the temp onto optimizedPath, then write the
        // sentinel. A move within one directory is atomic on POSIX and on
        // Windows, so a concurrent reader sees either the old complete file or
        // the new complete one, never a partial write.
        if (!cacheDisabled && !useCached
            && tempOptimizedPath is not null && File.Exists(tempOptimizedPath))
        {
            if (!replacePublished && File.Exists(optimizedPath) && File.Exists(sentinelPath))
            {
                // Another writer already published a complete cache, and a
                // reader may have it open: replacing it now is what denies
                // that reader on Windows (system error 13). This is normal
                // under concurrent loads, so it is not a warning. A sentinel
                // alone is not a published cache (it is what a lost race
                // leaves behind), so that case is published over.
                logger.LogDebug(
                    "Optimized model cache {Path} is already published; discarding this writer's copy",
                    optimizedPath);
                DiscardTempCache(tempOptimizedPath);
            }
            else
            {
                try
                {
                    File.Move(tempOptimizedPath, optimizedPath, overwrite: true);
                    File.WriteAllText(sentinelPath, "ok");
                    logger.LogInformation("Cache sentinel written: {Path}", sentinelPath);
                }
                catch (Exception ex)
                {
                    // Losing the race is not an error: another writer holds
                    // the destination open (Windows denies the replace). The
                    // session in hand was built from the original model and
                    // is correct either way.
                    logger.LogWarning(
                        "Could not publish optimized model cache {Path}: {Message} (continuing)",
                        optimizedPath, ex.Message);
                    DiscardTempCache(tempOptimizedPath);
                }
            }
        }

        return session;
    }

    /// <summary>
    /// Points ORT at a fresh per-writer temp next to <paramref name="optimizedPath"/>
    /// and returns it, or returns <see langword="null"/> when the location is not
    /// writable (the cache is optional).
    /// </summary>
    private static string? TrySetTempCachePath(SessionOptions options, string optimizedPath, ILogger logger)
    {
        string? tempOptimizedPath = NewTempCachePath(optimizedPath);
        try
        {
            // Probe the actual target before asking ORT to save a model.
            // Native ORT reports Unix errno 13/30 for unwritable locations;
            // its managed exception constructor cannot map those values.
            // Cache storage is optional: keep loading the original model
            // when this per-writer probe cannot be created or removed.
            using (File.Open(tempOptimizedPath, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            {
            }

            File.Delete(tempOptimizedPath);
            options.OptimizedModelFilePath = tempOptimizedPath;
            logger.LogInformation(
                "ORT will save optimized model to {Path} (published to {Final})",
                tempOptimizedPath, optimizedPath);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException
            or NotSupportedException or ArgumentException)
        {
            // The cache is optional: an unwritable or invalid location only
            // means this session loads the original model without one.
            logger.LogWarning(
                "Could not set optimized model path {Path}: {Message} (continuing without cache)",
                tempOptimizedPath, ex.Message);
            tempOptimizedPath = null;
        }

        return tempOptimizedPath;
    }

    /// <summary>Removes this writer's own temp; never the shared cache.</summary>
    private static void DiscardTempCache(string tempOptimizedPath)
    {
        try
        {
            File.Delete(tempOptimizedPath);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // Best effort: a temp left behind only wastes disk. Readers never
            // open it (they need .opt.onnx and .ok), and losing it must not
            // fail a session that already loaded.
        }
    }

    /// <summary>
    /// Warms up the ORT graph-optimization cache by running a small number of
    /// dummy inferences. This eliminates the ~500-800ms JIT overhead that would
    /// otherwise hit the user's first real synthesis call.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The method inspects <see cref="InferenceSession.InputMetadata"/> to
    /// dynamically build the minimal set of required input tensors, so it
    /// works for single-speaker, multi-speaker, multilingual, and prosody
    /// models alike.
    /// </para>
    /// <para>
    /// ダミー入力は本番と同程度の長さ (100 トークン) を使用する。ORT は形状変更時に
    /// 内部バッファを再割り当てするため、本番と同程度の形状で warmup することで
    /// メモリアロケーションも温まり、初回推論の遅延を最小化できる。
    /// </para>
    /// <para>
    /// Any exception during warmup is caught and logged as a warning.
    /// Warmup failure must never prevent the application from starting.
    /// </para>
    /// </remarks>
    /// <param name="session">A configured <see cref="InferenceSession"/>.</param>
    /// <param name="runs">Number of warmup inferences to execute (default: <see cref="DefaultWarmupRuns"/>).</param>
    /// <param name="logger">Optional logger for diagnostic messages.</param>
    public static void Warmup(
        InferenceSession session,
        int runs = DefaultWarmupRuns,
        ILogger? logger = null)
    {
        ArgumentNullException.ThrowIfNull(session);

        // Without a config the speaker_embedding width comes from the graph
        // alone; a dynamic axis cannot be resolved, which the try below logs
        // as a warmup failure instead of guessing 192 (#1082).
        // PiperModel.Warmup() warms up with the width resolved at load.
        WarmupCore(session, () => SpeakerEmbeddingWidth.Resolve(session.InputMetadata, configDim: default), runs, logger);
    }

    /// <summary>
    /// The body of <see cref="Warmup(InferenceSession, int, ILogger?)"/> and
    /// <see cref="PiperModel.Warmup"/>: <paramref name="speakerEmbeddingDim"/>
    /// gives the width of the zero <c>speaker_embedding</c> (<c>null</c> when
    /// the model has no such input) and is called inside the try, so a width
    /// that cannot be resolved fails the warmup without throwing.
    /// </summary>
    internal static void WarmupCore(
        InferenceSession session,
        Func<int?> speakerEmbeddingDim,
        int runs,
        ILogger? logger)
    {
        logger ??= NullLogger.Instance;

        // PIPER_PLUS_DISABLE_WARMUP: 環境変数で warmup をスキップ
        // (Python ort_utils.py と整合: "1" / "true" / "yes" で skip)。
        if (IsTruthyEnv(DisableWarmupEnvVar))
        {
            logger.LogInformation(
                "Warmup skipped via {EnvVar}", DisableWarmupEnvVar);
            return;
        }

        if (runs <= 0)
        {
            return;
        }

        try
        {
            var sw = Stopwatch.StartNew();

            // Resolved before any tensor is pinned, so a failure leaks nothing.
            int? resolvedEmbDim = speakerEmbeddingDim();

            // Dummy phoneme IDs with production-like length: BOS(1) + dummy phonemes(8) + EOS(2)
            long[] phonemeIds = new long[WarmupPhonemeLength];
            phonemeIds[0] = 1; // BOS
            for (int j = 1; j < WarmupPhonemeLength - 1; j++)
            {
                phonemeIds[j] = 8; // dummy phoneme
            }

            phonemeIds[WarmupPhonemeLength - 1] = 2; // EOS
            int phonemeLength = phonemeIds.Length;

            // ---- Build required inputs ----
            using var inputTensor = OrtValue.CreateTensorValueFromMemory(
                phonemeIds, [1, phonemeLength]);

            long[] lengths = [phonemeLength];
            using var inputLengths = OrtValue.CreateTensorValueFromMemory(
                lengths, [1]);

            float[] scales = [0.4f, 1.0f, 0.5f];
            using var scalesTensor = OrtValue.CreateTensorValueFromMemory(
                scales, [3]);

            var inputNames = new List<string>(6) { "input", "input_lengths", "scales" };
            var inputValues = new List<OrtValue>(6) { inputTensor, inputLengths, scalesTensor };

            // ---- Dynamically add optional inputs based on model metadata ----
            IReadOnlyDictionary<string, NodeMetadata> metadata = session.InputMetadata;

            OrtValue? sidTensor = null;
            if (metadata.ContainsKey("sid"))
            {
                long[] sid = [0];
                sidTensor = OrtValue.CreateTensorValueFromMemory(sid, [1]);
                inputNames.Add("sid");
                inputValues.Add(sidTensor);
            }

            OrtValue? lidTensor = null;
            if (metadata.ContainsKey("lid"))
            {
                long[] lid = [0];
                lidTensor = OrtValue.CreateTensorValueFromMemory(lid, [1]);
                inputNames.Add("lid");
                inputValues.Add(lidTensor);
            }

            OrtValue? prosodyTensor = null;
            if (metadata.ContainsKey("prosody_features"))
            {
                long[] prosody = new long[phonemeLength * 3]; // zero-filled
                prosodyTensor = OrtValue.CreateTensorValueFromMemory(
                    prosody, [1, phonemeLength, 3]);
                inputNames.Add("prosody_features");
                inputValues.Add(prosodyTensor);
            }

            // speaker_embedding: float32 [1, embDim] = zeros (no cloning during warmup)
            OrtValue? speakerEmbTensor = null;
            if (resolvedEmbDim is int embDim)
            {
                float[] zeroEmb = new float[embDim];
                speakerEmbTensor = OrtValue.CreateTensorValueFromMemory(zeroEmb, [1, embDim]);
                inputNames.Add("speaker_embedding");
                inputValues.Add(speakerEmbTensor);
            }

            string[] outputNames = session.OutputMetadata.ContainsKey("durations")
                ? ["output", "durations"]
                : ["output"];

            try
            {
                for (int i = 0; i < runs; i++)
                {
                    using var runOptions = new RunOptions();
                    using IDisposableReadOnlyCollection<OrtValue> results = session.Run(
                        runOptions, inputNames, inputValues, outputNames);
                }
            }
            finally
            {
                sidTensor?.Dispose();
                lidTensor?.Dispose();
                prosodyTensor?.Dispose();
                speakerEmbTensor?.Dispose();
            }

            sw.Stop();
            logger.LogInformation(
                "Warmup completed ({Runs} runs in {ElapsedMs}ms)",
                runs, sw.ElapsedMilliseconds);
        }
        catch (Exception ex)
        {
            logger.LogWarning(
                "Warmup failed (non-fatal, inference will still work): {Message}",
                ex.Message);
        }
    }

    // ------------------------------------------------------------------
    // Internal helpers
    // ------------------------------------------------------------------

    /// <summary>
    /// Creates and configures a <see cref="SessionOptions"/> with the standard
    /// VITS-optimized settings: graph optimization, thread counts, execution mode,
    /// memory arena, and dynamic block base.
    /// </summary>
    /// <remarks>
    /// Extracted from <see cref="Create"/> to enable direct unit testing without
    /// requiring a real ONNX model file on disk.
    /// </remarks>
    /// <returns>A configured <see cref="SessionOptions"/> instance.</returns>
    /// <param name="logger">Optional logger; receives the warning for an
    /// invalid <c>PIPER_PLUS_INTRA_THREADS</c> value.</param>
    internal static SessionOptions ConfigureSessionOptions(ILogger? logger = null)
    {
        var options = new SessionOptions();

        // ORT_ENABLE_ALL: セッション作成時にグラフ最適化を一度実行し、
        // 以降の推論コストを削減する (COLD-M1)。
        options.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;

        // COLD-M1: VITS は小モデルのためスレッド数を制限する。
        // 優先順位: PIPER_PLUS_INTRA_THREADS env > 自動検出 (Python ort_utils.py と整合)。
        // 物理コア数の半分（最大4）を intra-op スレッドに割り当て。
        int autoIntraThreads = Math.Max(
            Math.Min(Environment.ProcessorCount / 2, MaxIntraThreads), 1);
        options.IntraOpNumThreads = ResolveIntraOpThreads(autoIntraThreads, logger);
        options.InterOpNumThreads = 1;

        // VITS は単一グラフで並列サブグラフがないため Sequential が最適。
        options.ExecutionMode = ExecutionMode.ORT_SEQUENTIAL;

        // メモリ最適化: 事前アロケーションとバッファ再利用で 5-15% 高速化
        options.EnableCpuMemArena = true;
        options.EnableMemoryPattern = true;

        // 動的ブロックサイズ: intra-op スレッドの作業分割を細粒度化しレイテンシ分散を低減
        options.AddSessionConfigEntry("session.dynamic_block_base", "4");

        return options;
    }

    /// <summary>
    /// Returns <c>true</c> when the named environment variable is set to one of
    /// <c>"1"</c>, <c>"true"</c>, or <c>"yes"</c> (case-insensitive). Mirrors the
    /// Python <c>ort_utils.py</c> truthiness contract used for
    /// <c>PIPER_PLUS_DISABLE_WARMUP</c> / <c>PIPER_PLUS_DISABLE_CACHE</c>.
    /// </summary>
    private static bool IsTruthyEnv(string name)
        => EnvFlags.IsTruthyEnv(name);

    /// <summary>
    /// Resolves the intra-op thread count per <c>[env_vars.parsing]</c> of
    /// docs/spec/ort-session-contract.toml (issue #1081). When
    /// <c>PIPER_PLUS_INTRA_THREADS</c> is an integer (trimmed, base-10, optional
    /// sign, 64-bit), returns it clamped to <c>[1, MaxIntraThreads]</c>, so 0 and
    /// negative values become 1. A value that is not an integer is ignored with a
    /// warning; an unset or blank variable is silent. Both return
    /// <paramref name="autoDetected"/>. Mirrors Python
    /// <c>ort_utils.create_session_options</c>.
    /// </summary>
    /// <param name="autoDetected">Thread count to use when the variable does not apply.</param>
    /// <param name="logger">Optional logger for the invalid-value warning.</param>
    /// <returns>The intra-op thread count.</returns>
    internal static int ResolveIntraOpThreads(int autoDetected, ILogger? logger = null)
    {
        var envValue = Environment.GetEnvironmentVariable(IntraThreadsEnvVar);
        if (string.IsNullOrWhiteSpace(envValue))
        {
            return autoDetected;
        }

        if (EnvFlags.TryParseInteger(envValue, out long parsed))
        {
            return (int)Math.Clamp(parsed, 1, MaxIntraThreads);
        }

        (logger ?? NullLogger.Instance).LogWarning(
            "Ignoring invalid {EnvVar}={Value}; using auto-detected thread count {Threads}",
            IntraThreadsEnvVar,
            envValue,
            autoDetected);
        return autoDetected;
    }

    /// <summary>
    /// Resolves the effective GPU device ID. When <paramref name="cliDeviceId"/>
    /// is 0 (the default), checks <c>PIPER_PLUS_GPU_DEVICE_ID</c> for an override.
    /// </summary>
    private static int ResolveGpuDeviceId(int cliDeviceId, ILogger logger)
    {
        if (cliDeviceId != 0)
        {
            return cliDeviceId;
        }

        var envValue = Environment.GetEnvironmentVariable(GpuDeviceIdEnvVar);
        if (!string.IsNullOrEmpty(envValue) && int.TryParse(
                envValue,
                System.Globalization.NumberStyles.Integer,
                System.Globalization.CultureInfo.InvariantCulture,
                out int envDeviceId))
        {
            logger.LogDebug(
                "GPU device ID set from {EnvVar}: {DeviceId}",
                GpuDeviceIdEnvVar, envDeviceId);
            return envDeviceId;
        }

        return 0;
    }

    /// <summary>
    /// Attempts to append the CUDA execution provider. On failure (typically
    /// because <c>Microsoft.ML.OnnxRuntime.Gpu</c> is not installed), logs a
    /// warning and falls back to CPU execution.
    /// </summary>
    /// <remarks>
    /// The C++ implementation in <c>piper.cpp</c> sets:
    /// <code>
    /// OrtCUDAProviderOptions cuda_options{};
    /// cuda_options.device_id = gpuDeviceId;
    /// cuda_options.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
    /// session.options.AppendExecutionProvider_CUDA(cuda_options);
    /// </code>
    /// The managed API accepts a <c>Dictionary&lt;string, string&gt;</c> with the
    /// equivalent option keys.
    /// </remarks>
    private static void TryAppendCudaProvider(
        SessionOptions options, int deviceId, ILogger logger)
    {
        try
        {
            // The C++ implementation sets OrtCUDAProviderOptions with
            // cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic.
            // The managed API's int overload uses default CUDA options.
            options.AppendExecutionProvider_CUDA(deviceId);

            logger.LogInformation(
                "CUDA execution provider enabled (device_id={DeviceId})", deviceId);
        }
        catch (Exception ex)
        {
            // The CUDA EP is an optional native library. When absent, the
            // managed wrapper throws (typically an EntryPointNotFoundException
            // or DllNotFoundException). Fall back to CPU gracefully.
            logger.LogWarning(
                "CUDA execution provider unavailable, falling back to CPU: {Message}",
                ex.Message);
        }
    }
}
