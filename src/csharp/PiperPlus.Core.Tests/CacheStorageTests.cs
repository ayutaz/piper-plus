using Microsoft.Extensions.Logging;
using Microsoft.ML.OnnxRuntime;
using PiperPlus.Core.Inference;

namespace PiperPlus.Core.Tests;

[Collection("EnvVars")]
public sealed class CacheStorageTests
{
    // Deterministic 192-dimension graph from build_embedding_fixture.py.
    // Embedded so the real ONNX regression cannot silently skip a missing fixture.
    private const string ModelBase64 = "CAg6hRMKQwoRc3BlYWtlcl9lbWJlZGRpbmcSBG1lYW4iClJlZHVjZU1lYW4qCwoEYXhlc0ABoAEHKg8KCGtlZXBkaW1zGAGgAQIKKAoEbWVhbgoEYXhlcxIPZW1iZWRkaW5nX2F1ZGlvIglVbnNxdWVlemUKJgoEd2F2ZQoPZW1iZWRkaW5nX2F1ZGlvEgh1bm1hc2tlZCIDQWRkChwKCHVubWFza2VkEgZvdXRwdXQiCElkZW50aXR5EhNlbWJlZGRpbmctZGltZW5zaW9uKg0IARAHOgECQgRheGVzKpIQCAEIAQiABBABIoAQAAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL8AAAA/AAAAvwAAAD8AAAC/AAAAPwAAAL9CBHdhdmVaHQoFaW5wdXQSFAoSCAcSDgoCCAEKCBIGbGVuZ3RoWhsKDWlucHV0X2xlbmd0aHMSCgoICAcSBAoCCAFaFAoGc2NhbGVzEgoKCAgBEgQKAggDWiQKEXNwZWFrZXJfZW1iZWRkaW5nEg8KDQgBEgkKAggBCgMIwAFiHQoGb3V0cHV0EhMKEQgBEg0KAggBCgIIAQoDCIAEQgQKABAN";

    /// <summary>
    /// <see cref="SessionFactory.Create"/> through <see cref="ChildProcessGate"/>:
    /// these tests delete the model's directory, and a CLI test that starts a
    /// child meanwhile would hand it ORT's open handle to the model (or to the
    /// cache temp), which on Windows keeps the directory from being deleted.
    /// </summary>
    private static InferenceSession CreateSession(string model, ILogger? logger = null) =>
        ChildProcessGate.Open(() => SessionFactory.Create(model, logger: logger));

    [Fact]
    public void Create_ReadOnlyModelDirectory_StillRunsInference()
    {
        if (OperatingSystem.IsWindows())
        {
            Assert.Skip("Unix directory permissions are tested on Linux and macOS.");
            return;
        }

        string directory = NewModelDirectory();
        UnixFileMode originalMode = File.GetUnixFileMode(directory);
        try
        {
            File.SetUnixFileMode(directory, UnixFileMode.UserRead | UnixFileMode.UserExecute);
            Assert.Throws<UnauthorizedAccessException>(
                () => File.WriteAllText(Path.Join(directory, "permission-probe"), "blocked"));
            using InferenceSession session = CreateSession(Path.Join(directory, "model.onnx"));
            AssertRunsInference(session);
            Assert.False(File.Exists(Path.Join(directory, "model.cpu.opt.onnx")));
            Assert.Empty(Directory.GetFiles(directory, "*.tmp"));
        }
        finally
        {
            File.SetUnixFileMode(directory, originalMode);
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void Create_WritableModelDirectory_PublishesUsableCache()
    {
        string directory = NewModelDirectory();
        try
        {
            string model = Path.Join(directory, "model.onnx");
            using (InferenceSession session = CreateSession(model))
            {
                AssertRunsInference(session);
            }

            Assert.True(File.Exists(Path.Join(directory, "model.cpu.opt.onnx")));
            Assert.True(File.Exists(Path.Join(directory, "model.cpu.opt.onnx.ok")));
            Assert.Empty(Directory.GetFiles(directory, "*.tmp"));
            using InferenceSession cached = CreateSession(model);
            AssertRunsInference(cached);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void Create_InvalidModel_StillFails()
    {
        string directory = NewModelDirectory();
        try
        {
            string model = Path.Join(directory, "model.onnx");
            File.WriteAllText(model, "invalid ONNX model");
            Assert.Throws<OnnxRuntimeException>(() => CreateSession(model));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    // Issue #686: every writer must hand ORT its own temp file and publish it
    // by rename. Two sessions that asked ORT to write the shared .opt.onnx at
    // once failed on Windows with "system error number 13".
    [Fact]
    public void TempCachePath_IsNotTheSharedCachePath()
    {
        string optimized = Path.Join(Path.GetTempPath(), "model.cpu.opt.onnx");
        string temp = SessionFactory.NewTempCachePath(optimized);
        Assert.NotEqual(optimized, temp);
        Assert.StartsWith(optimized + ".", temp);
        Assert.EndsWith(".tmp", temp);
        Assert.Contains($".{Environment.ProcessId}.", temp);

        // Same directory, so the publishing rename is atomic.
        Assert.Equal(Path.GetDirectoryName(optimized), Path.GetDirectoryName(temp));
    }

    [Fact]
    public void TempCachePath_DiffersBetweenWriters()
    {
        string optimized = Path.Join(Path.GetTempPath(), "model.cpu.opt.onnx");
        string[] paths = new string[1000];
        Parallel.For(0, paths.Length, i => paths[i] = SessionFactory.NewTempCachePath(optimized));
        Assert.Equal(paths.Length, paths.Distinct().Count());
    }

    [Fact]
    public void Create_ConcurrentWritersOnOneModel_AllLoadAndPublishOneCache()
    {
        string directory = NewModelDirectory();
        try
        {
            string model = Path.Join(directory, "model.onnx");
            InferenceSession[] sessions = new InferenceSession[8];
            try
            {
                // One gate around the whole loop: the loads stay concurrent, and
                // no child is started while any of them has a file open.
                ChildProcessGate.Open(() => Parallel.For(0, sessions.Length, i => sessions[i] = SessionFactory.Create(model)));
                foreach (InferenceSession session in sessions)
                {
                    AssertRunsInference(session);
                }
            }
            finally
            {
                foreach (InferenceSession? session in sessions)
                {
                    session?.Dispose();
                }
            }

            Assert.True(File.Exists(Path.Join(directory, "model.cpu.opt.onnx")));
            Assert.True(File.Exists(Path.Join(directory, "model.cpu.opt.onnx.ok")));
            Assert.Empty(Directory.GetFiles(directory, "*.tmp"));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void Create_RenameFails_WritesNoSentinelAndStillLoads()
    {
        string directory = NewModelDirectory();
        try
        {
            string model = Path.Join(directory, "model.onnx");

            // A directory where the cache file belongs: the rename onto it
            // fails, as when another writer holds the file open on Windows.
            Directory.CreateDirectory(Path.Join(directory, "model.cpu.opt.onnx"));
            using (InferenceSession session = CreateSession(model))
            {
                AssertRunsInference(session);
            }

            Assert.False(File.Exists(Path.Join(directory, "model.cpu.opt.onnx.ok")));
            Assert.Empty(Directory.GetFiles(directory, "*.tmp"));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void Create_UnreadablePublishedCache_LoadsTheOriginalModel()
    {
        string directory = NewModelDirectory();
        try
        {
            string model = Path.Join(directory, "model.onnx");
            string cache = Path.Join(directory, "model.cpu.opt.onnx");

            // A cache with a sentinel that ORT cannot load, as when another
            // writer replaces it while this reader opens it (Windows error 13).
            File.WriteAllBytes(cache, [0x00, 0x01, 0x02]);
            File.WriteAllText(cache + ".ok", "ok");
            using (InferenceSession session = CreateSession(model))
            {
                AssertRunsInference(session);
            }

            Assert.Empty(Directory.GetFiles(directory, "*.tmp"));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    // A published cache that ORT cannot load is rebuilt from the original
    // model and published over, even though both files exist. Before, C#
    // only loaded the original model, so a broken cache stayed broken and
    // every later Create paid for the failed load and a full optimization.
    // Contract: docs/spec/ort-session-contract.toml on_load_failure.
    [Fact]
    public void Create_UnreadablePublishedCache_IsReplacedWithAWorkingCache()
    {
        string directory = NewModelDirectory();
        try
        {
            string model = Path.Join(directory, "model.onnx");
            string cache = Path.Join(directory, "model.cpu.opt.onnx");
            byte[] broken = [0x00, 0x01, 0x02];
            File.WriteAllBytes(cache, broken);
            File.WriteAllText(cache + ".ok", "ok");
            using (InferenceSession session = CreateSession(model))
            {
                AssertRunsInference(session);
            }

            Assert.NotEqual(broken, File.ReadAllBytes(cache));
            Assert.True(File.Exists(cache + ".ok"));
            Assert.Empty(Directory.GetFiles(directory, "*.tmp"));

            var log = new RecordingLogger();
            using InferenceSession cached = CreateSession(model, log);
            AssertRunsInference(cached);
            Assert.DoesNotContain(log.Entries, e => e.Message.Contains("Could not load cached model"));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    // Standing down because another writer has already published a complete
    // cache is normal under concurrent loads, so it must not log a warning.
    // The peer's publish is simulated from the log line Create writes just
    // before ORT optimizes into this writer's temp.
    [Fact]
    public void Create_CacheAlreadyPublishedByAPeer_DoesNotLogAWarning()
    {
        string directory = NewModelDirectory();
        try
        {
            string model = Path.Join(directory, "model.onnx");
            string cache = Path.Join(directory, "model.cpu.opt.onnx");
            byte[] peer = [0x70, 0x65, 0x65, 0x72];
            var log = new RecordingLogger(message =>
            {
                if (message.StartsWith("ORT will save optimized model to", StringComparison.Ordinal))
                {
                    File.WriteAllBytes(cache, peer);
                    File.WriteAllText(cache + ".ok", "ok");
                }
            });

            using (InferenceSession session = CreateSession(model, log))
            {
                AssertRunsInference(session);
            }

            Assert.Equal(peer, File.ReadAllBytes(cache));
            Assert.Empty(Directory.GetFiles(directory, "*.tmp"));
            Assert.DoesNotContain(log.Entries, e => e.Level >= LogLevel.Warning);
            Assert.Contains(log.Entries, e => e.Message.Contains("already published"));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    // Only the "already published" case is quiet: a publish that really
    // fails still warns.
    [Fact]
    public void Create_RenameFails_StillLogsAWarning()
    {
        string directory = NewModelDirectory();
        try
        {
            string model = Path.Join(directory, "model.onnx");
            Directory.CreateDirectory(Path.Join(directory, "model.cpu.opt.onnx"));
            var log = new RecordingLogger();
            using (InferenceSession session = CreateSession(model, log))
            {
                AssertRunsInference(session);
            }

            Assert.Contains(
                log.Entries,
                e => e.Level == LogLevel.Warning && e.Message.Contains("Could not publish"));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    // A writer that deleted a .opt.onnx without a sentinel could remove a
    // cache another writer had just renamed into place; that writer then
    // wrote the sentinel and left a .ok with no cache. A sentinel alone must
    // not count as "already published", or the cache is never rebuilt.
    [Fact]
    public void Create_OnlySentinelLeftBehind_PublishesCacheAndSentinel()
    {
        string directory = NewModelDirectory();
        try
        {
            string model = Path.Join(directory, "model.onnx");
            string cache = Path.Join(directory, "model.cpu.opt.onnx");
            File.WriteAllText(cache + ".ok", "ok");
            using (InferenceSession session = CreateSession(model))
            {
                AssertRunsInference(session);
            }

            Assert.True(File.Exists(cache), "the cache must be published next to the lone sentinel");
            Assert.True(File.Exists(cache + ".ok"));
            Assert.Empty(Directory.GetFiles(directory, "*.tmp"));
            using InferenceSession cached = CreateSession(model);
            AssertRunsInference(cached);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    // A .opt.onnx without a sentinel may be a cache another writer has just
    // renamed into place and is about to mark with .ok. It must survive even
    // a Create() that fails.
    [Fact]
    public void Create_CacheWithoutSentinel_IsNotDeletedWhenTheLoadFails()
    {
        string directory = NewModelDirectory();
        try
        {
            string model = Path.Join(directory, "model.onnx");
            string cache = Path.Join(directory, "model.cpu.opt.onnx");
            byte[] staged = [0x10, 0x20, 0x30, 0x40];
            File.WriteAllText(model, "invalid ONNX model");
            File.WriteAllBytes(cache, staged);
            Assert.Throws<OnnxRuntimeException>(() => CreateSession(model));
            Assert.True(File.Exists(cache), "a cache without a sentinel must not be deleted");
            Assert.Equal(staged, File.ReadAllBytes(cache));
            Assert.False(File.Exists(cache + ".ok"));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    // Instead of deleting a .opt.onnx without a sentinel, the publish
    // renames over it and then writes the sentinel.
    [Fact]
    public void Create_CacheWithoutSentinel_IsReplacedByThePublish()
    {
        string directory = NewModelDirectory();
        try
        {
            string model = Path.Join(directory, "model.onnx");
            string cache = Path.Join(directory, "model.cpu.opt.onnx");
            byte[] staged = [0x10, 0x20, 0x30, 0x40];
            File.WriteAllBytes(cache, staged);
            using (InferenceSession session = CreateSession(model))
            {
                AssertRunsInference(session);
            }

            Assert.True(File.Exists(cache));
            Assert.NotEqual(staged, File.ReadAllBytes(cache));
            Assert.True(File.Exists(cache + ".ok"));
            Assert.Empty(Directory.GetFiles(directory, "*.tmp"));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    private sealed class RecordingLogger(Action<string>? onMessage = null) : ILogger
    {
        public List<(LogLevel Level, string Message)> Entries { get; } = [];

        public IDisposable? BeginScope<TState>(TState state)
            where TState : notnull => null;

        public bool IsEnabled(LogLevel logLevel) => true;

        public void Log<TState>(
            LogLevel logLevel,
            EventId eventId,
            TState state,
            Exception? exception,
            Func<TState, Exception?, string> formatter)
        {
            string message = formatter(state, exception);
            lock (Entries)
            {
                Entries.Add((logLevel, message));
            }

            onMessage?.Invoke(message);
        }
    }

    private static string NewModelDirectory()
    {
        string directory = Path.Join(Path.GetTempPath(), "piper-cache-storage-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        File.WriteAllBytes(Path.Join(directory, "model.onnx"), Convert.FromBase64String(ModelBase64));
        return directory;
    }

    private static void AssertRunsInference(InferenceSession session)
    {
        using var input = OrtValue.CreateTensorValueFromMemory(new long[] { 1, 2 }, new long[] { 1, 2 });
        using var lengths = OrtValue.CreateTensorValueFromMemory(new long[] { 2 }, new long[] { 1 });
        using var scales = OrtValue.CreateTensorValueFromMemory(new float[] { 0.4f, 1.0f, 0.5f }, new long[] { 3 });
        using var embedding = OrtValue.CreateTensorValueFromMemory(new float[192], new long[] { 1, 192 });
        using var options = new RunOptions();
        using var results = session.Run(
            options,
            new[] { "input", "input_lengths", "scales", "speaker_embedding" },
            new[] { input, lengths, scales, embedding },
            session.OutputNames);
        float[] samples = results[0].GetTensorDataAsSpan<float>().ToArray();
        Assert.Equal(512, samples.Length);
        Assert.Contains(0.5f, samples);
        Assert.Contains(-0.5f, samples);
    }
}
