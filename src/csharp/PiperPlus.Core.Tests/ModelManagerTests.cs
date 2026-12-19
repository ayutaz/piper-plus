using System.Runtime.InteropServices;
using System.Text.Json;
using PiperPlus.Core.Config;

namespace PiperPlus.Core.Tests;

/// <summary>
/// Unit tests for <see cref="ModelManager"/>.
/// Covers <c>GetDefaultModelDir</c>, <c>FindVoice</c>, and <c>ListModels</c>.
/// These tests validate the embedded piper-plus voice catalog behavior
/// that mirrors the C++ model_manager.cpp and Python download.py implementations.
/// </summary>
[Collection("StdErr")]
public sealed class ModelManagerTests : IDisposable
{
    /// <summary>
    /// <c>cache_directory</c> of <c>test/model_resolution_vectors.json</c>.
    /// </summary>
    private static readonly JsonElement CanonicalCacheDirectory = LoadCanonicalCacheDirectory();

    /// <summary>
    /// The env name that overrides the model directory
    /// (<c>cache_directory.env_override</c>); a stale name in the vectors or
    /// in <see cref="ModelManager.GetDefaultModelDir"/> fails the env tests.
    /// </summary>
    private static readonly string ModelDirEnv =
        CanonicalCacheDirectory.GetProperty("env_override").GetString()!;

    private TextWriter? _originalStdErr;

    public void Dispose()
    {
        // Restore Console.Error if it was redirected during a test
        if (_originalStdErr is not null)
        {
            Console.SetError(_originalStdErr);
            _originalStdErr = null;
        }
    }

    private static JsonElement LoadCanonicalCacheDirectory()
    {
        string path = Path.Join(
            ModelNoticeTests.RepoRoot(), "test", "model_resolution_vectors.json");
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(path));
        return doc.RootElement.GetProperty("cache_directory").Clone();
    }

    /// <summary>
    /// Directory a <c>platform_defaults</c> entry names for this machine: the
    /// first <c>or</c> alternative whose base (<c>~</c>, <c>$VAR</c>,
    /// <c>%VAR%</c>) is set, or <c>null</c> when none is.
    /// </summary>
    private static string? ExpectedPlatformDefault(string spec)
    {
        foreach (string candidate in spec.Split(" or "))
        {
            string[] parts = candidate.Trim().Split('/');
            string head = parts[0];
            string? baseDir;
            if (head == "~")
            {
                baseDir = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            }
            else if (head.StartsWith('$'))
            {
                baseDir = Environment.GetEnvironmentVariable(head[1..]);
            }
            else if (head.Length > 2 && head.StartsWith('%') && head.EndsWith('%'))
            {
                baseDir = Environment.GetEnvironmentVariable(head[1..^1]);
            }
            else
            {
                throw new InvalidOperationException($"unexpected platform_defaults base: {head}");
            }

            if (!string.IsNullOrEmpty(baseDir))
            {
                return Path.Join([baseDir, .. parts[1..]]);
            }
        }

        return null;
    }

    /// <summary>
    /// Redirects <see cref="Console.Error"/> to a <see cref="StringWriter"/>
    /// and returns it. The original stderr is saved for restoration in
    /// <see cref="Dispose"/>.
    /// </summary>
    private StringWriter CaptureStdErr()
    {
        _originalStdErr = Console.Error;
        var sw = new StringWriter();
        Console.SetError(sw);
        return sw;
    }

    // ================================================================
    // GetDefaultModelDir
    // ================================================================
    [Fact]
    public void GetDefaultModelDir_ReturnsNonEmpty()
    {
        string dir = ModelManager.GetDefaultModelDir();

        Assert.False(
            string.IsNullOrWhiteSpace(dir),
            "GetDefaultModelDir() must return a non-empty string");
    }

    [Fact]
    public void GetDefaultModelDir_ContainsPiperModels()
    {
        string dir = ModelManager.GetDefaultModelDir();
        string lower = dir.ToLowerInvariant();

        Assert.Contains("piper-plus", lower);
        Assert.Contains("models", lower);
    }

    // ================================================================
    // FindVoice — exact key
    // ================================================================
    [Fact]
    public void FindVoice_ByExactKey()
    {
        VoiceInfo? voice = ModelManager.FindVoice("ja_JP-tsukuyomi-chan-medium");

        Assert.NotNull(voice);
        Assert.Equal("ja_JP-tsukuyomi-chan-medium", voice!.Key);
        Assert.Equal("tsukuyomi-chan", voice.Name);
        Assert.Equal("ja_JP", voice.LanguageCode);
        Assert.Equal("ja", voice.LanguageFamily);
        Assert.Equal("medium", voice.Quality);
        Assert.Equal("piper-plus", voice.Source);
    }

    // ================================================================
    // FindVoice — alias lookups
    // ================================================================
    [Fact]
    public void FindVoice_ByAlias_Tsukuyomi()
    {
        VoiceInfo? voice = ModelManager.FindVoice("tsukuyomi");

        Assert.NotNull(voice);
        Assert.Equal("ja_JP-tsukuyomi-chan-medium", voice!.Key);
        Assert.Equal("tsukuyomi-chan", voice.Name);
    }

    [Fact]
    public void FindVoice_ByAlias_Css10()
    {
        VoiceInfo? voice = ModelManager.FindVoice("css10");

        Assert.NotNull(voice);
        Assert.Equal("ja_JP-css10-6lang-medium", voice!.Key);
        Assert.Equal("css10-6lang", voice.Name);
        Assert.Equal(1, voice.NumSpeakers);
    }

    // ================================================================
    // FindVoice — not-found / edge cases
    // ================================================================
    [Fact]
    public void FindVoice_NotFound()
    {
        VoiceInfo? voice = ModelManager.FindVoice("nonexistent-model");

        Assert.Null(voice);
    }

    [Fact]
    public void FindVoice_EmptyString()
    {
        VoiceInfo? voice = ModelManager.FindVoice(string.Empty);

        Assert.Null(voice);
    }

    [Fact]
    public void FindVoice_CaseSensitive()
    {
        // Aliases are case-sensitive (exact match only), matching C++ behavior.
        VoiceInfo? voice = ModelManager.FindVoice("Tsukuyomi");

        Assert.Null(voice);
    }

    // ================================================================
    // GetModelNotice (library returns the notice, never prints it)
    // ================================================================
    [Fact]
    public void GetModelNotice_ReturnsNoticeWithoutWritingToStdErr()
    {
        using StringWriter sw = CaptureStdErr();

        IReadOnlyList<string> notice = ModelManager.GetModelNotice("tsukuyomi");

        Assert.Equal(6, notice.Count);
        Assert.Equal(string.Empty, sw.ToString());
    }

    [Fact]
    public void GetModelNotice_MatchesFindVoiceNotice()
    {
        VoiceInfo voice = Assert.IsType<VoiceInfo>(ModelManager.FindVoice("tsukuyomi"));

        Assert.Equal(voice.Notice, ModelManager.GetModelNotice("tsukuyomi"));
        Assert.Empty(ModelManager.GetModelNotice("css10"));
    }

    // ================================================================
    // ListModels
    // ================================================================
    [Fact]
    public void ListModels_NoFilter_OutputsAllModels()
    {
        using StringWriter sw = CaptureStdErr();

        ModelManager.ListModels(null);

        string output = sw.ToString();

        // The catalog contains both piper-plus voices
        Assert.Contains("ja_JP-tsukuyomi-chan-medium", output);
        Assert.Contains("ja_JP-css10-6lang-medium", output);
        Assert.Contains("Available voice models:", output);
    }

    [Fact]
    public void ListModels_JapaneseFilter()
    {
        using StringWriter sw = CaptureStdErr();

        ModelManager.ListModels("ja");

        string output = sw.ToString();

        // Japanese models should appear
        Assert.Contains("ja_JP-tsukuyomi-chan-medium", output);
        Assert.Contains("ja_JP-css10-6lang-medium", output);
        Assert.Contains("Japanese", output);
    }

    [Fact]
    public void ListModels_UnknownLanguage()
    {
        using StringWriter sw = CaptureStdErr();

        ModelManager.ListModels("xx");

        string output = sw.ToString();

        Assert.Contains("No voice models found for language: xx", output);
    }

    // ================================================================
    // Security validation
    // ================================================================
    [Fact]
    public void FindVoice_PathTraversalKey_Rejected()
    {
        // Keys containing ".." should not match any catalog entry.
        // Even if a malicious catalog entry existed, the key validation
        // in downloadModel would reject it. FindVoice itself simply
        // returns null for unknown keys.
        VoiceInfo? voice = ModelManager.FindVoice("../../../etc/passwd");

        Assert.Null(voice);
    }

    [Fact]
    public async Task DownloadModelAsync_InvalidName_ReturnsFalse()
    {
        // Attempting to download a model that does not exist in the catalog
        // should fail gracefully (return false) without making HTTP requests.
        // Capture stderr to suppress the "not found" error message.
        using StringWriter sw = CaptureStdErr();

        bool result = await ModelManager.DownloadModelAsync(
            "nonexistent-model-xyz", Path.GetTempPath(), TestContext.Current.CancellationToken);

        Assert.False(result);
    }

    // ================================================================
    // GetDefaultModelDir — environment variable overrides
    // ================================================================
    [Fact]
    public void GetDefaultModelDir_EnvVarOverride()
    {
        string? original = Environment.GetEnvironmentVariable(ModelDirEnv);
        try
        {
            const string customDir = "/tmp/test-piper-models";
            Environment.SetEnvironmentVariable(ModelDirEnv, customDir);

            string dir = ModelManager.GetDefaultModelDir();

            Assert.Equal(customDir, dir);
        }
        finally
        {
            Environment.SetEnvironmentVariable(ModelDirEnv, original);
        }
    }

    [Fact]
    public void GetDefaultModelDir_EnvVarEmpty_UsesOSDefault()
    {
        string? original = Environment.GetEnvironmentVariable(ModelDirEnv);
        try
        {
            Environment.SetEnvironmentVariable(ModelDirEnv, string.Empty);

            string dir = ModelManager.GetDefaultModelDir();

            // With empty env var, should fall back to OS-specific path containing "piper-plus" and "models"
            Assert.False(string.IsNullOrEmpty(dir));
            string lower = dir.ToLowerInvariant();
            Assert.Contains("piper-plus", lower);
            Assert.Contains("models", lower);
        }
        finally
        {
            Environment.SetEnvironmentVariable(ModelDirEnv, original);
        }
    }

    [Fact]
    public void GetDefaultModelDir_EnvUnset_MatchesCanonicalPlatformDefault()
    {
        string os = "linux";
        if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
        {
            os = "windows";
        }
        else if (RuntimeInformation.IsOSPlatform(OSPlatform.OSX))
        {
            os = "macos";
        }

        string spec = CanonicalCacheDirectory
            .GetProperty("platform_defaults").GetProperty(os).GetString()!;
        string? expected = ExpectedPlatformDefault(spec);
        if (expected is null)
        {
            return; // no home / data dir in this environment
        }

        string? original = Environment.GetEnvironmentVariable(ModelDirEnv);
        try
        {
            Environment.SetEnvironmentVariable(ModelDirEnv, null);

            Assert.Equal(expected, ModelManager.GetDefaultModelDir());
        }
        finally
        {
            Environment.SetEnvironmentVariable(ModelDirEnv, original);
        }
    }

    // ================================================================
    // FindVoice — null input
    // ================================================================
    [Fact]
    public void FindVoice_NullInput_ReturnsNull()
    {
        // Passing null (via null-forgiving operator) should not throw.
        VoiceInfo? voice = ModelManager.FindVoice(null!);

        Assert.Null(voice);
    }

    // ================================================================
    // ListModels — additional filter scenarios
    // ================================================================
    [Fact]
    public void ListModels_LanguageCodeFilter_ja_JP()
    {
        using StringWriter sw = CaptureStdErr();

        // Filter by full language code "ja_JP" (not just the family "ja")
        ModelManager.ListModels("ja_JP");

        string output = sw.ToString();

        Assert.Contains("ja_JP-tsukuyomi-chan-medium", output);
        Assert.Contains("ja_JP-css10-6lang-medium", output);
        Assert.Contains("Available voice models:", output);
    }

    [Fact]
    public void ListModels_EmptyFilter_SameAsNull()
    {
        // An empty string filter should behave the same as null (show all models).
        using StringWriter swEmpty = CaptureStdErr();
        ModelManager.ListModels(string.Empty);
        string outputEmpty = swEmpty.ToString();

        // Restore stderr for the second call
        if (_originalStdErr is not null)
        {
            Console.SetError(_originalStdErr);
            _originalStdErr = null;
        }

        using StringWriter swNull = CaptureStdErr();
        ModelManager.ListModels(null);
        string outputNull = swNull.ToString();

        // Both should list the same models
        Assert.Contains("ja_JP-tsukuyomi-chan-medium", outputEmpty);
        Assert.Contains("ja_JP-css10-6lang-medium", outputEmpty);
        Assert.Contains("ja_JP-tsukuyomi-chan-medium", outputNull);
        Assert.Contains("ja_JP-css10-6lang-medium", outputNull);
    }

    // ================================================================
    // FindVoice — all aliases resolve correctly
    // ================================================================
    [Fact]
    public void FindVoice_AllAliases_ResolveCorrectly()
    {
        IReadOnlyList<VoiceInfo> catalog = VoiceCatalog.LoadMergedCatalog();

        foreach (VoiceInfo voice in catalog)
        {
            foreach (var alias in voice.Aliases)
            {
                VoiceInfo? found = ModelManager.FindVoice(alias);

                Assert.NotNull(found);
                Assert.Equal(voice.Key, found!.Key);
            }
        }
    }

    // ================================================================
    // ResolveModelPathAsync — file path resolution
    // ================================================================
    [Fact]
    public async Task ResolveModelPathAsync_ExistingFile_ReturnsFullPath()
    {
        // Create a temporary .onnx file to simulate a local model.
        var tempFile = Path.Combine(Path.GetTempPath(), $"test_model_{Guid.NewGuid():N}.onnx");
        try
        {
            await File.WriteAllBytesAsync(tempFile, new byte[] { 0 },
                TestContext.Current.CancellationToken);

            string result = await ModelManager.ResolveModelPathAsync(
                tempFile, null, TestContext.Current.CancellationToken);

            Assert.Equal(Path.GetFullPath(tempFile), result);
        }
        finally
        {
            try
            {
                File.Delete(tempFile);
            }
            catch (IOException ex)
            {
                Console.Error.WriteLine($"[Test cleanup] {ex.Message}");
            }
        }
    }

    [Fact]
    public async Task ResolveModelPathAsync_NonexistentFileNorModelName_ThrowsFileNotFound()
    {
        // A string that is neither an existing file nor a known model name
        // should throw FileNotFoundException.
        await Assert.ThrowsAsync<FileNotFoundException>(
            () => ModelManager.ResolveModelPathAsync(
                "totally-nonexistent-model-xyz-12345",
                null,
                TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task ResolveModelPathAsync_EmptyString_ThrowsFileNotFound()
    {
        // Empty string is not a file and not a model name.
        await Assert.ThrowsAsync<FileNotFoundException>(
            () => ModelManager.ResolveModelPathAsync(
                string.Empty,
                null,
                TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task ResolveModelPathAsync_KnownVoiceName_ChecksCacheDir()
    {
        // Use a known voice and simulate cache hit
        VoiceInfo? voice = ModelManager.FindVoice("tsukuyomi");
        Assert.NotNull(voice);

        VoiceFileInfo? onnxFile = voice!.Files
            .FirstOrDefault(f => f.RelativePath.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase));
        Assert.NotNull(onnxFile);

        var tempDir = Path.Combine(Path.GetTempPath(), $"resolve_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            var cachedPath = Path.Combine(tempDir, Path.GetFileName(onnxFile!.RelativePath));
            await File.WriteAllBytesAsync(cachedPath, new byte[] { 0 },
                TestContext.Current.CancellationToken);

            string result = await ModelManager.ResolveModelPathAsync(
                "tsukuyomi", tempDir, TestContext.Current.CancellationToken);

            Assert.Equal(cachedPath, result);
        }
        finally
        {
            try
            {
                Directory.Delete(tempDir, true);
            }
            catch (IOException ex)
            {
                Console.Error.WriteLine($"[Test cleanup] {ex.Message}");
            }
        }
    }

    [Fact]
    public async Task ResolveModelPathAsync_KnownVoiceWithCachedOnnx_ReturnsCachedPath()
    {
        // Simulate a cached ONNX file for a known voice.
        VoiceInfo? voice = ModelManager.FindVoice("tsukuyomi");
        Assert.NotNull(voice);

        VoiceFileInfo? onnxFile = voice!.Files
            .FirstOrDefault(f => f.RelativePath.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase));
        Assert.NotNull(onnxFile);

        var tempDir = Path.Combine(Path.GetTempPath(), $"resolve_cache_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            // Create a fake cached ONNX file with the expected name
            var cachedPath = Path.Combine(tempDir, Path.GetFileName(onnxFile!.RelativePath));
            await File.WriteAllBytesAsync(cachedPath, new byte[] { 0 },
                TestContext.Current.CancellationToken);

            string result = await ModelManager.ResolveModelPathAsync(
                "tsukuyomi", tempDir, TestContext.Current.CancellationToken);

            Assert.Equal(cachedPath, result);
        }
        finally
        {
            try
            {
                Directory.Delete(tempDir, true);
            }
            catch (IOException ex)
            {
                Console.Error.WriteLine($"[Test cleanup] {ex.Message}");
            }
        }
    }

    [Fact]
    public async Task ResolveModelPathAsync_AliasResolvesToCachedFile()
    {
        // Resolve using an alias (e.g., "css10") with a cached ONNX file.
        VoiceInfo? voice = ModelManager.FindVoice("css10");
        Assert.NotNull(voice);

        VoiceFileInfo? onnxFile = voice!.Files
            .FirstOrDefault(f => f.RelativePath.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase));
        Assert.NotNull(onnxFile);

        var tempDir = Path.Combine(Path.GetTempPath(), $"resolve_alias_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            var cachedPath = Path.Combine(tempDir, Path.GetFileName(onnxFile!.RelativePath));
            await File.WriteAllBytesAsync(cachedPath, new byte[] { 0 },
                TestContext.Current.CancellationToken);

            string result = await ModelManager.ResolveModelPathAsync(
                "css10", tempDir, TestContext.Current.CancellationToken);

            Assert.Equal(cachedPath, result);
        }
        finally
        {
            try
            {
                Directory.Delete(tempDir, true);
            }
            catch (IOException ex)
            {
                Console.Error.WriteLine($"[Test cleanup] {ex.Message}");
            }
        }
    }

    [Fact]
    public async Task ResolveModelPathAsync_NullModelDir_UsesDefault()
    {
        VoiceInfo? voice = ModelManager.FindVoice("css10");
        Assert.NotNull(voice);

        VoiceFileInfo? onnxFile = voice!.Files
            .FirstOrDefault(f => f.RelativePath.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase));
        Assert.NotNull(onnxFile);

        var tempDir = Path.Combine(Path.GetTempPath(), $"resolve_default_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);

        var originalEnv = Environment.GetEnvironmentVariable(ModelDirEnv);
        Environment.SetEnvironmentVariable(ModelDirEnv, tempDir);
        try
        {
            var cachedPath = Path.Combine(tempDir, Path.GetFileName(onnxFile!.RelativePath));
            await File.WriteAllBytesAsync(cachedPath, new byte[] { 0 },
                TestContext.Current.CancellationToken);

            string result = await ModelManager.ResolveModelPathAsync(
                "css10", null, TestContext.Current.CancellationToken);

            Assert.Equal(cachedPath, result);
        }
        finally
        {
            Environment.SetEnvironmentVariable(ModelDirEnv, originalEnv);
            try
            {
                Directory.Delete(tempDir, true);
            }
            catch (IOException ex)
            {
                Console.Error.WriteLine($"[Test cleanup] {ex.Message}");
            }
        }
    }

    [Fact]
    public async Task ResolveModelPathAsync_FilePathPrioritizedOverModelName()
    {
        // If a file exists on disk AND matches a model name, the file path
        // should be returned (file check happens first).
        var tempDir = Path.Combine(Path.GetTempPath(), $"resolve_priority_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        var tempFile = Path.Combine(tempDir, "tsukuyomi");  // matches alias name
        try
        {
            await File.WriteAllBytesAsync(tempFile, new byte[] { 0 },
                TestContext.Current.CancellationToken);

            string result = await ModelManager.ResolveModelPathAsync(
                tempFile, null, TestContext.Current.CancellationToken);

            // Should return the file path, not resolve as a model name
            Assert.Equal(Path.GetFullPath(tempFile), result);
        }
        finally
        {
            try
            {
                Directory.Delete(tempDir, true);
            }
            catch (IOException ex)
            {
                Console.Error.WriteLine($"[Test cleanup] {ex.Message}");
            }
        }
    }
}
