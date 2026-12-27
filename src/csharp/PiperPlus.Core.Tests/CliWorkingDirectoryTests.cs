using System.Diagnostics;

namespace PiperPlus.Core.Tests;

/// <summary>
/// The CLI started from a deleted working directory (#784 / #735). There
/// getcwd fails (ENOENT on Linux and macOS), which .NET raises from
/// <c>Directory.GetCurrentDirectory</c> as the parameterless
/// FileNotFoundException ("Unable to find the specified file."). The CLI reads
/// the working directory only when a synthesis needs it as the output
/// directory, so <c>--version</c> and <c>--help</c> still work.
/// </summary>
/// <remarks>
/// The child is the built CLI (<c>dotnet exec PiperPlus.Cli.dll</c>), started
/// through <c>/bin/sh</c>, which enters a fresh directory, removes it and then
/// execs the CLI. The test host's own working directory is not touched, and
/// the CLI is not given the pinned working directory of
/// <see cref="CliIntegrationTests.RunCliAsync"/>. Windows refuses to remove a
/// process's working directory, so the case cannot happen there.
/// </remarks>
public sealed class CliWorkingDirectoryTests
{
    private const int ProcessTimeoutMs = 30_000;

    // $1 is the directory to enter and remove; the rest is the CLI command.
    private const string EnterRemoveAndExec = "cd \"$1\" && rmdir \"$1\" && shift && exec \"$@\"";

    [Theory]
    [Trait("Category", "CLI")]
    [InlineData("--version")]
    [InlineData("--help")]
    public async Task Flag_FromDeletedWorkingDirectory_Succeeds(string flag)
    {
        if (OperatingSystem.IsWindows())
        {
            Assert.Skip("Windows cannot remove a process's working directory.");
        }

        string doomedDirectory = Path.Combine(Path.GetTempPath(), $"piper-cwd-{Guid.NewGuid():N}");
        Directory.CreateDirectory(doomedDirectory);
        (int ExitCode, string StdOut, string StdErr) result;
        try
        {
            result = await RunCliFromRemovedDirectoryAsync(doomedDirectory, flag);
        }
        finally
        {
            if (Directory.Exists(doomedDirectory))
            {
                Directory.Delete(doomedDirectory);
            }
        }

        Assert.False(Directory.Exists(doomedDirectory), "the shell did not remove the working directory");
        Assert.True(
            result.ExitCode == 0,
            $"CLI {flag} failed from a deleted working directory. stdout={result.StdOut}; stderr={result.StdErr}");
        Assert.DoesNotContain("Unable to find the specified file", result.StdErr, StringComparison.Ordinal);
        Assert.DoesNotContain("Fatal error", result.StdErr, StringComparison.OrdinalIgnoreCase);
        if (flag == "--version")
        {
            Assert.Matches(@"\d+\.\d+\.\d+", result.StdOut);
        }
        else
        {
            Assert.Contains("--output_dir", result.StdOut, StringComparison.Ordinal);
        }
    }

    private static async Task<(int ExitCode, string StdOut, string StdErr)> RunCliFromRemovedDirectoryAsync(
        string directory, params string[] args)
    {
        var psi = new ProcessStartInfo
        {
            FileName = "/bin/sh",
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        psi.ArgumentList.Add("-c");
        psi.ArgumentList.Add(EnterRemoveAndExec);
        psi.ArgumentList.Add("sh");
        psi.ArgumentList.Add(directory);
        psi.ArgumentList.Add(CliIntegrationTests.GetDotnetHostPath());
        psi.ArgumentList.Add("exec");
        psi.ArgumentList.Add(CliIntegrationTests.GetCliAssemblyPath());
        foreach (string arg in args)
        {
            psi.ArgumentList.Add(arg);
        }

        using var process = new Process { StartInfo = psi };

        // Not while a model test has an ORT file open (ChildProcessGate).
        ChildProcessGate.Start(process);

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
            throw new TimeoutException($"CLI did not exit within {ProcessTimeoutMs}ms. Args: {string.Join(' ', args)}");
        }

        return (process.ExitCode, await stdoutTask, await stderrTask);
    }
}
