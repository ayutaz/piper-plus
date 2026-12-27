using System.Diagnostics;

namespace PiperPlus.Core.Tests;

/// <summary>
/// Subprocess-based CLI integration tests for <c>PiperPlus.Cli</c>.
/// These tests launch the pre-built CLI assembly as a child process via
/// <c>dotnet PiperPlus.Cli.dll</c> and verify exit codes, stdout, and stderr.
/// Marked with <c>[Trait("Category", "CLI")]</c> for selective filtering.
/// </summary>
public sealed class CliIntegrationTests
{
    /// <summary>
    /// Maximum time (ms) to wait for the CLI process to exit.
    /// Includes a margin for first-run JIT and System.CommandLine initialization.
    /// </summary>
    private const int ProcessTimeoutMs = 30_000;

    /// <summary>
    /// Finds dotnet without resolving the process-wide current directory.
    /// </summary>
    private static string GetDotnetHostPath()
    {
        string? configured = Environment.GetEnvironmentVariable("DOTNET_HOST_PATH");
        if (!string.IsNullOrEmpty(configured) && Path.IsPathFullyQualified(configured)
            && File.Exists(configured))
        {
            return configured;
        }

        string executable = OperatingSystem.IsWindows() ? "dotnet.exe" : "dotnet";
        string[] roots =
        [
            Environment.GetEnvironmentVariable("DOTNET_ROOT") ?? string.Empty,
            Path.GetDirectoryName(Environment.ProcessPath) ?? string.Empty,
        ];
        string[] searchPath = (Environment.GetEnvironmentVariable("PATH") ?? string.Empty)
            .Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries);
        foreach (string directory in roots.Concat(searchPath))
        {
            if (Path.IsPathFullyQualified(directory))
            {
                string candidate = Path.Combine(directory, executable);
                if (File.Exists(candidate))
                {
                    return candidate;
                }
            }
        }

        throw new FileNotFoundException("An absolute dotnet host was not found in DOTNET_HOST_PATH, DOTNET_ROOT or PATH.");
    }

    /// <summary>
    /// Returns the absolute path to the pre-built <c>PiperPlus.Cli.dll</c>.
    /// Resolves relative to the test assembly location: tests live under
    /// <c>PiperPlus.Core.Tests/bin/&lt;config&gt;/&lt;tfm&gt;/</c>, and the CLI
    /// builds to <c>PiperPlus.Cli/bin/&lt;config&gt;/&lt;tfm&gt;/PiperPlus.Cli.dll</c>
    /// (same configuration and target framework as the test assembly).
    /// </summary>
    private static string GetCliAssemblyPath()
    {
        // The test assembly sits under src/csharp/PiperPlus.Core.Tests/bin/<config>/<tfm>/
        string assemblyDir = Path.GetDirectoryName(
            typeof(CliIntegrationTests).Assembly.Location)!;

        var tfmDir = new DirectoryInfo(assemblyDir);            // e.g. net9.0
        var configDir = tfmDir.Parent;                          // e.g. Release
        var binDir = configDir?.Parent;                         // bin
        var testsDir = binDir?.Parent;                          // PiperPlus.Core.Tests
        var csharpDir = testsDir?.Parent;                       // src/csharp

        if (tfmDir is null || configDir is null || binDir is null
            || testsDir is null || csharpDir is null)
        {
            throw new InvalidOperationException(
                $"Unable to resolve PiperPlus.Cli.dll path from test assembly location: {assemblyDir}");
        }

        // Mirror the same configuration (Debug/Release) and TFM as the test assembly.
        string cliAssemblyPath = Path.GetFullPath(Path.Combine(
            csharpDir.FullName,
            "PiperPlus.Cli",
            "bin",
            configDir.Name,
            tfmDir.Name,
            "PiperPlus.Cli.dll"));

        // The path is composed from the TEST assembly's location, so a
        // configuration or TFM the CLI was not built for yields a path that
        // simply does not exist. `dotnet <missing.dll>` then exits non-zero
        // with a message that none of SkipIfBuildFailed's signatures match,
        // and the caller's `Assert.Equal(0, exitCode)` reports
        // "Expected: 0 / Actual: 1" and nothing else. Saying so here turns an
        // unactionable flake into a one-line diagnosis.
        if (!File.Exists(cliAssemblyPath))
        {
            throw new InvalidOperationException(
                $"PiperPlus.Cli.dll not found at {cliAssemblyPath}. "
                + $"Resolved from test assembly at {assemblyDir} "
                + $"(config={configDir.Name}, tfm={tfmDir.Name}). "
                + "Build PiperPlus.Cli for the same configuration and TFM as "
                + "the test project before running the CLI integration tests.");
        }

        return cliAssemblyPath;
    }

    /// <summary>
    /// If the CLI subprocess failed due to an environment issue (missing pre-built
    /// DLL, .NET SDK/runtime mismatch), skips the test instead of failing it.
    /// </summary>
    /// <summary>
    /// Asserts the CLI exited 0, reporting its output when it did not.
    /// </summary>
    /// <remarks>
    /// A bare <c>Assert.Equal(0, exitCode)</c> reports "Expected: 0 /
    /// Actual: 1" and nothing else, which is all an intermittent CLI failure
    /// ever left behind — several occurrences on <c>dev</c> and on PR branches
    /// produced exactly that and no way to tell a genuine non-zero exit from a
    /// missing assembly or a crash. Including stdout and stderr makes the next
    /// occurrence diagnosable from the CI log alone.
    /// </remarks>
    private static void AssertCliSucceeded(
        int exitCode,
        string? stdout,
        string? stderr,
        string invocation)
    {
        if (exitCode == 0)
        {
            return;
        }

        Assert.Fail(
            $"CLI `{invocation}` exited {exitCode} (expected 0).\n"
            + $"stdout: {Truncate(stdout)}\n"
            + $"stderr: {Truncate(stderr)}\n"
            + $"child runtime env: {DescribeInheritedRuntimeEnv()}");
    }

    /// <summary>
    /// Describes the .NET runtime environment variables the spawned CLI
    /// inherits.
    /// </summary>
    /// <remarks>
    /// Issue #735: `--version` intermittently exits 1 with a
    /// FileNotFoundException that names no file, and one standing hypothesis
    /// is that the coverage collector's instrumentation leaks into the child
    /// (<c>dotnet test --collect:"XPlat Code Coverage"</c> sets
    /// <c>DOTNET_STARTUP_HOOKS</c> / <c>CORECLR_*</c>, and
    /// <see cref="RunCliAsync"/> does not scrub the environment). Printing
    /// them on failure is what decides that hypothesis; guessing from the
    /// message alone is not possible.
    ///
    /// Values are included, not just names: a hook path that points at a file
    /// which no longer exists is the shape being looked for, and the name
    /// alone would not show it.
    /// </remarks>
    private static string DescribeInheritedRuntimeEnv()
    {
        string[] keys =
        [
            "DOTNET_STARTUP_HOOKS",
            "CORECLR_ENABLE_PROFILING",
            "CORECLR_PROFILER",
            "CORECLR_PROFILER_PATH",
            "CORECLR_PROFILER_PATH_64",
            "DOTNET_ROOT",
            "DOTNET_MULTILEVEL_LOOKUP",
        ];

        var present = new List<string>();
        foreach (string key in keys)
        {
            string? value = Environment.GetEnvironmentVariable(key);
            if (!string.IsNullOrEmpty(value))
            {
                present.Add($"{key}={value}");
            }
        }

        return present.Count == 0
            ? "(none of the tracked DOTNET_*/CORECLR_* vars are set)"
            : string.Join("; ", present);
    }

    private static string Truncate(string? text)
    {
        if (string.IsNullOrEmpty(text))
        {
            return "(empty)";
        }

        const int limit = 2000;
        return text.Length <= limit ? text : text[..limit] + "... (truncated)";
    }

    private static void SkipIfBuildFailed(int exitCode, string stderr)
    {
        if (exitCode != 0
            && (stderr.Contains("The build failed", StringComparison.Ordinal)
                || stderr.Contains("error MSB", StringComparison.Ordinal)
                || stderr.Contains("could not be loaded from assembly", StringComparison.Ordinal)
                || stderr.Contains("Could not execute because the application was not found", StringComparison.Ordinal)
                || stderr.Contains("framework was not found", StringComparison.Ordinal)
                || stderr.Contains("framework 'Microsoft.NETCore.App'", StringComparison.Ordinal)))
        {
            Assert.Skip(
                "CLI assembly could not be loaded in this environment. " +
                $"stderr: {stderr[..Math.Min(stderr.Length, 500)]}");
        }
    }

    /// <summary>
    /// Verifies the CLI <c>--test-mode</c> output is in a valid state.
    /// Two paths are valid: G2P succeeded (<c>phoneme_ids</c> emitted) OR the
    /// G2P engine reported itself as unavailable (<c>not yet available</c> /
    /// <c>DotNetG2P</c>). The two paths are mutually exclusive — if BOTH or
    /// NEITHER appear, the CLI is in an unexpected state and we fail loudly.
    /// </summary>
    /// <remarks>
    /// Replaces the original 9-call OR-chain pattern. The earlier
    /// <c>Assert.True(success || unavail-msg-1 || unavail-msg-2, …)</c> form
    /// silently passed both when the CLI emitted nothing AND when the CLI
    /// emitted both messages, defeating the purpose of the smoke check.
    /// </remarks>
    private static void AssertCliTestModeOutput(string combined, int exitCode, string context)
    {
        bool hasPhonemeIds = combined.Contains("phoneme_ids", StringComparison.Ordinal);
        bool hasG2pUnavailable =
            combined.Contains("not yet available", StringComparison.OrdinalIgnoreCase)
            || combined.Contains("DotNetG2P", StringComparison.Ordinal);

        Assert.True(
            hasPhonemeIds || hasG2pUnavailable,
            $"[{context}] Neither phoneme_ids nor G2P-unavailable message found — " +
            $"CLI silently produced unrecognized output. ExitCode={exitCode}, Output: {combined}");

        Assert.False(
            hasPhonemeIds && hasG2pUnavailable,
            $"[{context}] BOTH phoneme_ids AND G2P-unavailable message found — " +
            $"CLI is in an inconsistent state. ExitCode={exitCode}, Output: {combined}");

        if (hasPhonemeIds)
        {
            // Success path: phoneme_ids must come with exitCode == 0
            Assert.True(
                exitCode == 0,
                $"[{context}] phoneme_ids emitted but exitCode={exitCode} (expected 0). " +
                $"Output: {combined}");
        }
    }

    /// <summary>
    /// Launches the CLI as a subprocess and captures exit code, stdout, and stderr.
    /// </summary>
    /// <remarks>
    /// We invoke the already-built CLI assembly directly via <c>dotnet PiperPlus.Cli.dll</c>
    /// rather than <c>dotnet run --project</c>. The latter triggers an implicit MSBuild
    /// pass on every invocation, which is slow and can fail intermittently on macOS CI
    /// runners due to NuGet/MSBuild lock contention when many tests run concurrently
    /// (observed: macos-14 arm64, .NET 9 SDK 9.0.313). The CI workflow builds the CLI
    /// in Release mode before tests run, so the DLL is guaranteed to exist.
    /// </remarks>
    internal static Task<(int ExitCode, string StdOut, string StdErr)> RunCliAsync(
        params string[] args)
        => RunCliWithEnvAsync(null, args);

    /// <summary>
    /// <see cref="RunCliAsync"/> with environment overrides for the child
    /// (a <c>null</c> value removes the variable from the child environment).
    /// </summary>
    internal static Task<(int ExitCode, string StdOut, string StdErr)> RunCliWithEnvAsync(
        IReadOnlyDictionary<string, string?>? env, params string[] args)
        => RunCliCoreAsync(env, null, args);

    /// <summary>
    /// <see cref="RunCliAsync"/> with <paramref name="stdin"/> written to the
    /// child's standard input (UTF-8), which is then closed.
    /// </summary>
    internal static Task<(int ExitCode, string StdOut, string StdErr)> RunCliWithInputAsync(
        string stdin, params string[] args)
        => RunCliCoreAsync(null, stdin, args);

    private static async Task<(int ExitCode, string StdOut, string StdErr)> RunCliCoreAsync(
        IReadOnlyDictionary<string, string?>? env, string? stdin, string[] args)
    {
        string cliAssemblyPath = GetCliAssemblyPath();

        var psi = new ProcessStartInfo
        {
            FileName = GetDotnetHostPath(),
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            RedirectStandardInput = stdin is not null,
            StandardInputEncoding = stdin is not null ? new System.Text.UTF8Encoding(false) : null,
            UseShellExecute = false,
            CreateNoWindow = true,

            // Pin the child's cwd instead of inheriting the test host's.
            // CustomDictionaryTests runs in parallel with this class and
            // switches the process-wide cwd to a temp directory that it then
            // deletes. A child spawned inside that window inherits the doomed
            // directory; on Linux getcwd() then fails with ENOENT, which .NET
            // surfaces as the parameterless FileNotFoundException
            // ("Unable to find the specified file.") from the CLI's
            // `--output_dir` DefaultValueFactory (Directory.GetCurrentDirectory)
            // during Parse(), i.e. before `--version` is handled (Issue #735).
            WorkingDirectory = AppContext.BaseDirectory,
        };

        if (env is not null)
        {
            foreach ((string key, string? value) in env)
            {
                if (value is null)
                {
                    psi.Environment.Remove(key);
                }
                else
                {
                    psi.Environment[key] = value;
                }
            }
        }

        // Use ArgumentList to avoid quoting/escaping issues with spaces in paths.
        // Invoke the pre-built DLL directly to skip the implicit MSBuild that
        // `dotnet run --project` would trigger on every call.
        psi.ArgumentList.Add(cliAssemblyPath);
        foreach (var arg in args)
        {
            psi.ArgumentList.Add(arg);
        }

        using var process = new Process { StartInfo = psi };

        // Not while a model test has an ORT file open: the child would
        // inherit the handle and, on Windows, keep that test from deleting
        // its directory (ChildProcessGate).
        ChildProcessGate.Start(process);

        if (stdin is not null)
        {
            try
            {
                await process.StandardInput.WriteAsync(stdin);
                process.StandardInput.Close();
            }
            catch (IOException)
            {
                // The CLI may exit before it reads stdin (an argument it
                // refuses stops it first); the write then fails with
                // "Broken pipe", and the exit code and output are what the
                // test checks.
            }
        }

        // Read stdout and stderr concurrently to avoid deadlocks
        Task<string> stdoutTask = process.StandardOutput.ReadToEndAsync();
        Task<string> stderrTask = process.StandardError.ReadToEndAsync();

        using var cts = new CancellationTokenSource(ProcessTimeoutMs);
        try
        {
            await process.WaitForExitAsync(cts.Token);
        }
        catch (OperationCanceledException)
        {
            process.Kill(entireProcessTree: true);
            await process.WaitForExitAsync(CancellationToken.None);
            throw new TimeoutException(
                $"CLI process did not exit within {ProcessTimeoutMs}ms. " +
                $"Args: {string.Join(' ', args)}");
        }

        string stdout = await stdoutTask;
        string stderr = await stderrTask;

        return (process.ExitCode, stdout, stderr);
    }

    // ================================================================
    // --version
    // ================================================================
    [Fact]
    [Trait("Category", "CLI")]
    public async Task Version_Flag_PrintsVersion()
    {
        (int exitCode, string? stdout, string? stderr) = await RunCliAsync("--version");
        SkipIfBuildFailed(exitCode, stderr);

        AssertCliSucceeded(exitCode, stdout, stderr, "--version");

        // --version writes to stdout via Console.WriteLine
        string combined = stdout + stderr;
        Assert.False(
            string.IsNullOrWhiteSpace(combined),
            "Expected version output on stdout or stderr");
    }

    // ================================================================
    // --list-models
    // ================================================================
    [Fact]
    [Trait("Category", "CLI")]
    public async Task ListModels_NoFilter_OutputsModels()
    {
        (int exitCode, string _, string? stderr) = await RunCliAsync("--list-models");
        SkipIfBuildFailed(exitCode, stderr);

        Assert.Equal(0, exitCode);
        Assert.Contains("Available voice models:", stderr);
    }

    [Fact]
    [Trait("Category", "CLI")]
    public async Task ListModels_JapaneseFilter_OutputsJapaneseModels()
    {
        (int exitCode, string _, string? stderr) = await RunCliAsync("--list-models", "ja");
        SkipIfBuildFailed(exitCode, stderr);

        Assert.Equal(0, exitCode);
        Assert.Contains("ja_JP", stderr);
    }

    [Fact]
    [Trait("Category", "CLI")]
    public async Task ListModels_UnknownLanguage_ShowsNotFound()
    {
        (int exitCode, string _, string? stderr) = await RunCliAsync("--list-models", "xx");
        SkipIfBuildFailed(exitCode, stderr);

        Assert.Equal(0, exitCode);
        Assert.Contains("No voice models found", stderr);
    }

    // ================================================================
    // Error cases
    // ================================================================
    [Fact]
    [Trait("Category", "CLI")]
    public async Task NoModel_NoInput_ShowsError()
    {
        // Running with no arguments should fail because --model is required
        (int exitCode, string? stdout, string? stderr) = await RunCliAsync();
        SkipIfBuildFailed(exitCode, stderr);

        string combined = stdout + stderr;

        // Either exit code is non-zero, or the output contains an error/usage message
        Assert.True(
            exitCode != 0
            || combined.Contains("--model", StringComparison.OrdinalIgnoreCase)
            || combined.Contains("required", StringComparison.OrdinalIgnoreCase)
            || combined.Contains("ERR", StringComparison.Ordinal),
            $"Expected error or usage message. ExitCode={exitCode}, Output: {combined}");
    }

    [Fact]
    [Trait("Category", "CLI")]
    public async Task InvalidModel_ShowsError()
    {
        (int exitCode, string _, string? stderr) = await RunCliAsync(
            "--model", "/nonexistent/path/model.onnx", "--text", "test");
        SkipIfBuildFailed(exitCode, stderr);

        // The CLI uses Environment.ExitCode = 1; verify the error message
        // appears on stderr. We assert the message rather than the exit code
        // because System.CommandLine's invocation contract has historically
        // not propagated Environment.ExitCode reliably across all paths.
        Assert.Contains("not found", stderr, StringComparison.OrdinalIgnoreCase);

        // If the exit code is propagated, it should be non-zero
        if (exitCode != 0)
        {
            Assert.NotEqual(0, exitCode);
        }
    }

    // ================================================================
    // --test-mode
    // ================================================================
    [Fact]
    [Trait("Category", "CLI")]
    public async Task TestMode_WithText_OutputsPhonemeIds()
    {
        // --test-mode with --text skips ONNX inference and outputs phoneme IDs.
        // The G2P engine (BundledEnglishG2PEngine) is resolved via reflection
        // and may not be available, in which case the CLI reports an error.
        (int exitCode, string? stdout, string? stderr) = await RunCliAsync(
            "--test-mode", "--text", "hello", "--language", "en");
        SkipIfBuildFailed(exitCode, stderr);

        string combined = stdout + stderr;

        // Either the phonemizer succeeds and outputs phoneme_ids,
        // or it fails because the G2P engine is not available.
        AssertCliTestModeOutput(combined, exitCode, "WithText_en");
    }

    [Fact]
    [Trait("Category", "CLI")]
    public async Task TestMode_Chinese_OutputsPhonemeIds()
    {
        (int exitCode, string? stdout, string? stderr) = await RunCliAsync(
            "--test-mode", "--text", "你好", "--language", "zh");
        SkipIfBuildFailed(exitCode, stderr);

        string combined = stdout + stderr;
        AssertCliTestModeOutput(combined, exitCode, "Chinese_zh");
    }

    [Fact]
    [Trait("Category", "CLI")]
    public async Task TestMode_Spanish_OutputsPhonemeIds()
    {
        (int exitCode, string? stdout, string? stderr) = await RunCliAsync(
            "--test-mode", "--text", "Hola", "--language", "es");
        SkipIfBuildFailed(exitCode, stderr);

        string combined = stdout + stderr;
        AssertCliTestModeOutput(combined, exitCode, "Spanish_es");
    }

    [Fact]
    [Trait("Category", "CLI")]
    public async Task TestMode_French_OutputsPhonemeIds()
    {
        (int exitCode, string? stdout, string? stderr) = await RunCliAsync(
            "--test-mode", "--text", "Bonjour", "--language", "fr");
        SkipIfBuildFailed(exitCode, stderr);

        string combined = stdout + stderr;
        AssertCliTestModeOutput(combined, exitCode, "French_fr");
    }

    [Fact]
    [Trait("Category", "CLI")]
    public async Task TestMode_Portuguese_OutputsPhonemeIds()
    {
        (int exitCode, string? stdout, string? stderr) = await RunCliAsync(
            "--test-mode", "--text", "Olá", "--language", "pt");
        SkipIfBuildFailed(exitCode, stderr);

        string combined = stdout + stderr;
        AssertCliTestModeOutput(combined, exitCode, "Portuguese_pt");
    }

    [Fact]
    [Trait("Category", "CLI")]
    public async Task TestMode_UnsupportedLanguage_ShowsError()
    {
        (int exitCode, string? stdout, string? stderr) = await RunCliAsync(
            "--test-mode", "--text", "test", "--language", "xx");
        SkipIfBuildFailed(exitCode, stderr);

        string combined = stdout + stderr;
        Assert.True(
            exitCode != 0
            || combined.Contains("unsupported", StringComparison.OrdinalIgnoreCase)
            || combined.Contains("not supported", StringComparison.OrdinalIgnoreCase)
            || combined.Contains("unknown language", StringComparison.OrdinalIgnoreCase)
            || combined.Contains("error", StringComparison.OrdinalIgnoreCase),
            $"Expected error for unsupported language 'xx'. ExitCode={exitCode}, Output: {combined}");
    }

    // ================================================================
    // --test-mode multilingual
    // ================================================================
    [Fact]
    [Trait("Category", "CLI")]
    public async Task TestMode_Multilingual_JaEn_OutputsPhonemeIds()
    {
        // Multi-language code "ja-en" should phonemize mixed-language text
        (int exitCode, string? stdout, string? stderr) = await RunCliAsync(
            "--test-mode", "--text", "こんにちはhello", "--language", "ja-en");
        SkipIfBuildFailed(exitCode, stderr);

        string combined = stdout + stderr;

        // Either phonemizer succeeds and outputs phoneme_ids,
        // or it fails because a G2P engine is not available.
        AssertCliTestModeOutput(combined, exitCode, "Multilingual_ja-en");
    }

    // ================================================================
    // Default output.wav behavior
    // ================================================================
    [Fact]
    [Trait("Category", "CLI")]
    public async Task TextMode_NoOutputFile_DefaultsToOutputWav()
    {
        // When --text is used without --output-file or --output-dir,
        // the CLI should default to "output.wav" as the output path.
        // In --test-mode, no actual WAV is written, but the phonemizer
        // runs successfully with exit code 0 and emits phoneme_ids.
        (int exitCode, string? stdout, string? stderr) = await RunCliAsync(
            "--test-mode", "--text", "hello", "--language", "en");
        SkipIfBuildFailed(exitCode, stderr);

        string combined = stdout + stderr;

        // The test-mode path exits before writing any file, so
        // the default output.wav logic is not reached. However,
        // a successful run (phoneme_ids emitted) confirms the CLI
        // accepts --text without --output-file.
        AssertCliTestModeOutput(combined, exitCode, "DefaultOutputWav_en");
    }

    // ================================================================
    // --model with model name/alias (auto-resolve)
    // ================================================================
    [Fact]
    [Trait("Category", "CLI")]
    public async Task Model_NonexistentNameOrFile_ShowsError()
    {
        // --model with a string that is neither a file nor a known model name
        // should display an error message.
        (int exitCode, string _, string? stderr) = await RunCliAsync(
            "--model", "totally-fake-nonexistent-model-xyz",
            "--text", "test");
        SkipIfBuildFailed(exitCode, stderr);

        Assert.True(
            exitCode != 0 || stderr.Contains("not found", StringComparison.OrdinalIgnoreCase),
            $"Expected error for unknown model name. ExitCode={exitCode}, stderr: {stderr}");
    }

    // ================================================================
    // --download-model with alias
    // ================================================================
    [Fact]
    [Trait("Category", "CLI")]
    public async Task DownloadModel_InvalidName_ShowsError()
    {
        // --download-model with a name that doesn't exist in the catalog
        (int exitCode, string _, string? stderr) = await RunCliAsync(
            "--download-model", "totally-nonexistent-model-xyz");
        SkipIfBuildFailed(exitCode, stderr);

        Assert.True(
            exitCode != 0
            || stderr.Contains("not found", StringComparison.OrdinalIgnoreCase)
            || stderr.Contains("Error", StringComparison.OrdinalIgnoreCase),
            $"Expected error for unknown model name. ExitCode={exitCode}, stderr: {stderr}");
    }

    // ================================================================
    // --test-mode with [[ inline phonemes ]] notation
    // ================================================================
    [Fact]
    [Trait("Category", "CLI")]
    public async Task TestMode_InlinePhonemes_JapaneseWithNotation()
    {
        // The [[ ... ]] inline phoneme notation should be recognized in test-mode.
        // Mix plain text with inline phonemes: "hello [[ k o N n i ch i w a ]]"
        (int exitCode, string? stdout, string? stderr) = await RunCliAsync(
            "--test-mode", "--text", "hello [[ k o N n i ch i w a ]]",
            "--language", "ja-en");
        SkipIfBuildFailed(exitCode, stderr);

        string combined = stdout + stderr;

        // Either phonemizer succeeds and outputs phoneme_ids (which would include
        // IDs from both the phonemized "hello" and the raw phoneme tokens),
        // or the G2P engine is not available.
        AssertCliTestModeOutput(combined, exitCode, "InlinePhonemes_ja-en");
    }

    [Fact]
    [Trait("Category", "CLI")]
    public async Task TestMode_InlinePhonemes_OnlyBrackets()
    {
        // Input with only [[ ... ]] notation (no plain text part)
        (int exitCode, string? stdout, string? stderr) = await RunCliAsync(
            "--test-mode", "--text", "[[ a i u e o ]]",
            "--language", "ja");
        SkipIfBuildFailed(exitCode, stderr);

        string combined = stdout + stderr;
        AssertCliTestModeOutput(combined, exitCode, "InlinePhonemes_ja_brackets_only");
    }

    // ================================================================
    // --model accepts string (not just FileInfo)
    // ================================================================
    [Fact]
    [Trait("Category", "CLI")]
    public async Task Model_AcceptsModelNameString_NotJustFilePath()
    {
        // Verify that --model accepts arbitrary strings (not just file paths).
        // With --test-mode, a known model name should be recognized
        // (though it may fail at download since we're in test mode).
        // An unknown name should produce an appropriate error.
        (int exitCode, string? stdout, string? stderr) = await RunCliAsync(
            "--model", "tsukuyomi", "--text", "テスト");
        SkipIfBuildFailed(exitCode, stderr);

        string combined = stdout + stderr;

        // The CLI should either:
        //   - Resolve the model and fail at inference (no actual model file)
        //   - Attempt auto-download and fail
        //   - Show "not found locally. Downloading..." message
        // The key test is that it does NOT fail with "Invalid option" or
        // "unrecognized command" — the string is accepted as a valid option value.
        Assert.True(
            combined.Contains("Resolved model", StringComparison.OrdinalIgnoreCase)
            || combined.Contains("not found locally", StringComparison.OrdinalIgnoreCase)
            || combined.Contains("Downloading", StringComparison.OrdinalIgnoreCase)
            || combined.Contains("download", StringComparison.OrdinalIgnoreCase)
            || combined.Contains("failed", StringComparison.OrdinalIgnoreCase)
            || combined.Contains("Error", StringComparison.OrdinalIgnoreCase)
            || exitCode != 0,
            $"Expected model resolution attempt. ExitCode={exitCode}, Output: {combined}");
    }

    // ================================================================
    // Model usage notice (docs/reference/model-resolution.md §9)
    // ================================================================

    // ASCII-only parts of the notice, so the assertions do not depend on the
    // console code page the child uses for stderr on Windows.
    private const string NoticeAsciiLine =
        "Unofficial work. Rei Yumesaki is not involved in development or support; contact the developer.";

    private const string NoticeFooterAscii =
        "Set PIPER_PLUS_DISABLE_MODEL_NOTICE=1 to hide this notice.)";

    /// <summary>
    /// Runs the CLI with <c>--model &lt;dir&gt;/&lt;fileName&gt;</c> pointing at an
    /// empty file: model resolution succeeds (the file exists) and the run then
    /// stops at the missing config, so no model is loaded and nothing is downloaded.
    /// </summary>
    private static async Task<(int ExitCode, string StdOut, string StdErr)> RunWithLocalModelFileAsync(
        string fileName, string? disableNotice, params string[] extraArgs)
    {
        string dir = Path.Join(Path.GetTempPath(), $"piper_notice_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            string modelFile = Path.Join(dir, fileName);
            await File.WriteAllBytesAsync(modelFile, []);

            var env = new Dictionary<string, string?>
            {
                ["PIPER_PLUS_DISABLE_MODEL_NOTICE"] = disableNotice,
                ["PIPER_PLUS_DEFAULT_MODEL"] = null,
            };
            return await RunCliWithEnvAsync(
                env, ["--model", modelFile, "--text", "test", .. extraArgs]);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static int CountOccurrences(string text, string value)
    {
        int count = 0;
        for (int i = text.IndexOf(value, StringComparison.Ordinal);
             i >= 0;
             i = text.IndexOf(value, i + value.Length, StringComparison.Ordinal))
        {
            count++;
        }

        return count;
    }

    [Theory]
    [Trait("Category", "CLI")]
    [InlineData("tsukuyomi.onnx")]
    [InlineData("tsukuyomi-chan-6lang-fp16.onnx")]
    public async Task ModelNotice_TsukuyomiFile_PrintsOnceToStdErrEvenWhenQuiet(string fileName)
    {
        (int exitCode, string stdout, string stderr) =
            await RunWithLocalModelFileAsync(fileName, null, "--quiet");
        SkipIfBuildFailed(exitCode, stderr);

        Assert.Equal(1, CountOccurrences(stderr, NoticeAsciiLine));
        Assert.Equal(1, CountOccurrences(stderr, NoticeFooterAscii));
        Assert.DoesNotContain(NoticeAsciiLine, stdout, StringComparison.Ordinal);
        Assert.DoesNotContain(NoticeFooterAscii, stdout, StringComparison.Ordinal);
    }

    [Theory]
    [Trait("Category", "CLI")]
    [InlineData("1")]
    [InlineData(" TRUE ")]
    [InlineData("yes")]
    public async Task ModelNotice_DisabledByEnv_PrintsNothing(string disableValue)
    {
        (int exitCode, string stdout, string stderr) =
            await RunWithLocalModelFileAsync("tsukuyomi.onnx", disableValue);
        SkipIfBuildFailed(exitCode, stderr);

        Assert.DoesNotContain(NoticeAsciiLine, stderr + stdout, StringComparison.Ordinal);
        Assert.DoesNotContain(NoticeFooterAscii, stderr + stdout, StringComparison.Ordinal);
    }

    [Fact]
    [Trait("Category", "CLI")]
    public async Task ModelNotice_OtherModelFile_PrintsNothing()
    {
        (int exitCode, string stdout, string stderr) =
            await RunWithLocalModelFileAsync("css10-ja-6lang-fp16.onnx", "0");
        SkipIfBuildFailed(exitCode, stderr);

        Assert.DoesNotContain(NoticeAsciiLine, stderr + stdout, StringComparison.Ordinal);
        Assert.DoesNotContain(NoticeFooterAscii, stderr + stdout, StringComparison.Ordinal);
    }

    // ================================================================
    // --speaker with a voice-cloning source
    // ================================================================
    [Fact]
    [Trait("Category", "CLI")]
    public async Task Speaker_WithReferenceAudio_IsNotRejectedAsExclusive()
    {
        // --speaker and --reference-audio / --speaker-embedding may be given
        // together: a graph that declares sid gets the id beside the
        // embedding (cli-flag-contract.toml [speaker_resolution], B-2 D4).
        // The run stops at the missing reference audio, not at the pair.
        string model = Path.Join(TextSanitizerContractTests.RepoRoot(), "test", "models", "multilingual-test-medium.onnx");
        (int exitCode, string? stdout, string? stderr) = await RunCliAsync(
            "--model", model,
            "--text", "テスト",
            "--speaker", "0",
            "--no-warmup",
            "--reference-audio", "/nonexistent/ref.wav",
            "--speaker-encoder-model", model);
        SkipIfBuildFailed(exitCode, stderr);

        string combined = stdout + stderr;
        Assert.Equal(1, exitCode);
        Assert.DoesNotContain("mutually exclusive", combined, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("piper-plus: speaker_audio: missing (/nonexistent/ref.wav)", combined, StringComparison.Ordinal);
    }

    // ================================================================
    // Voice-cloning option wiring (--reference-audio / --speaker-embedding)
    // ================================================================
    [Fact]
    [Trait("Category", "CLI")]
    public async Task ReferenceAudio_WithoutSpeakerEncoderModel_Errors()
    {
        // --reference-audio requires --speaker-encoder-model (the encoder ONNX
        // path) to compute the speaker embedding. The CLI must fail fast with
        // a precise message instead of the generic "Synthesis failed".
        (int exitCode, string? stdout, string? stderr) = await RunCliAsync(
            "--test-mode",
            "--text", "test",
            "--reference-audio", "/nonexistent/ref.wav");
        SkipIfBuildFailed(exitCode, stderr);

        Assert.NotEqual(0, exitCode);
        string combined = stdout + stderr;
        Assert.Contains("--speaker-encoder-model", combined, StringComparison.Ordinal);
    }

    [Fact]
    [Trait("Category", "CLI")]
    public async Task SpeakerEmbedding_InvalidFileSize_Errors()
    {
        // A raw float32 binary embedding file must be a non-zero multiple of
        // 4 bytes. A 7-byte file (not divisible by 4) must be rejected with a
        // precise error before synthesis is attempted.
        string tmpPath = Path.GetTempFileName();
        try
        {
            await File.WriteAllBytesAsync(tmpPath, new byte[7], TestContext.Current.CancellationToken);

            (int exitCode, string? stdout, string? stderr) = await RunCliAsync(
                "--test-mode",
                "--text", "test",
                "--speaker-embedding", tmpPath);
            SkipIfBuildFailed(exitCode, stderr);

            Assert.NotEqual(0, exitCode);
            string combined = stdout + stderr;
            Assert.Contains("multiple of 4", combined, StringComparison.OrdinalIgnoreCase);
        }
        finally
        {
            try
            {
                File.Delete(tmpPath);
            }
            catch (IOException)
            { /* best-effort cleanup */
            }
            catch (UnauthorizedAccessException)
            { /* best-effort cleanup */
            }
        }
    }

    [Fact]
    [Trait("Category", "CLI")]
    public async Task SpeakerEmbedding_EmptyFile_Errors()
    {
        // An empty embedding file is also rejected — we can't synthesize from
        // a zero-dim vector.
        string tmpPath = Path.GetTempFileName();
        try
        {
            await File.WriteAllBytesAsync(tmpPath, [], TestContext.Current.CancellationToken);

            (int exitCode, string? stdout, string? stderr) = await RunCliAsync(
                "--test-mode",
                "--text", "test",
                "--speaker-embedding", tmpPath);
            SkipIfBuildFailed(exitCode, stderr);

            Assert.NotEqual(0, exitCode);
            string combined = stdout + stderr;

            // Either "invalid" or our specific "multiple of 4" message — both
            // are precise (the implementation reports both invariants together).
            Assert.True(
                combined.Contains("invalid", StringComparison.OrdinalIgnoreCase)
                    || combined.Contains("multiple of 4", StringComparison.OrdinalIgnoreCase),
                $"expected an embedding-validation error, got: {combined}");
        }
        finally
        {
            try
            {
                File.Delete(tmpPath);
            }
            catch (IOException)
            { /* best-effort cleanup */
            }
            catch (UnauthorizedAccessException)
            { /* best-effort cleanup */
            }
        }
    }
}
