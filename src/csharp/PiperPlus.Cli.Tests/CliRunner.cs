using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;

namespace PiperPlus.Cli.Tests;

/// <summary>
/// Runs the built <c>piper-plus</c> CLI in a child process, for tests that
/// read stdin the way the CLI does (<c>Console.OpenStandardInput</c>, which
/// <c>Console.SetIn</c> does not redirect).
/// </summary>
internal static class CliRunner
{
    /// <summary>Feed <paramref name="stdinLines"/> to the CLI and wait for it.</summary>
    /// <returns>The exit code and the whole stderr.</returns>
    internal static (int Exit, string Stderr) Run(IEnumerable<string> stdinLines, params string[] args)
    {
        (int exit, _, string stderr) = RunCapturingStdout(stdinLines, args);
        return (exit, stderr);
    }

    /// <summary>
    /// Like <see cref="Run"/>, and also return the bytes the CLI wrote to
    /// stdout (raw PCM for <c>--streaming</c> / <c>--output-raw</c>).
    /// </summary>
    /// <returns>The exit code, the stdout bytes and the whole stderr.</returns>
    internal static (int Exit, byte[] Stdout, string Stderr) RunCapturingStdout(
        IEnumerable<string> stdinLines, params string[] args)
    {
        // Each line as UTF-8 and "\n", the stdin encoding the CLI reads
        // (docs/spec/inference-input-contract.toml [jsonl] not_utf8_error).
        var stdin = new MemoryStream();
        foreach (string line in stdinLines)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(line + "\n");
            stdin.Write(bytes, 0, bytes.Length);
        }

        return RunWithStdinBytes(stdin.ToArray(), args);
    }

    /// <summary>
    /// Like <see cref="RunCapturingStdout"/>, with <paramref name="stdin"/>
    /// written to the CLI's stdin as it is (bytes that are not UTF-8 too).
    /// </summary>
    /// <returns>The exit code, the stdout bytes and the whole stderr.</returns>
    internal static (int Exit, byte[] Stdout, string Stderr) RunWithStdinBytes(byte[] stdin, params string[] args)
    {
        // The CLI is a ProjectReference, so its assembly sits next to ours.
        string cliDll = Path.Join(AppContext.BaseDirectory, "PiperPlus.Cli.dll");
        string dotnet = Environment.GetEnvironmentVariable("DOTNET_HOST_PATH") is { Length: > 0 } host
            ? host
            : "dotnet";

        var psi = new ProcessStartInfo(dotnet)
        {
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        psi.ArgumentList.Add("exec");
        psi.ArgumentList.Add(cliDll);
        foreach (string a in args)
        {
            psi.ArgumentList.Add(a);
        }

        using Process p = Process.Start(psi)!;
        System.Threading.Tasks.Task<string> stderr = p.StandardError.ReadToEndAsync();
        var stdoutBytes = new MemoryStream();
        System.Threading.Tasks.Task stdout = p.StandardOutput.BaseStream.CopyToAsync(stdoutBytes);
        try
        {
            p.StandardInput.BaseStream.Write(stdin, 0, stdin.Length);
            p.StandardInput.BaseStream.Flush();
            p.StandardInput.Close();
        }
        catch (IOException)
        {
            // The CLI may exit before it reads stdin (a refused flag
            // combination stops it before any input is read); the pipe is
            // then closed and the write fails with "Broken pipe". The exit
            // code and stderr below are what the test checks.
        }

        if (!p.WaitForExit(TimeSpan.FromMinutes(2)))
        {
            p.Kill(entireProcessTree: true);

            // Wait for it to go before the caller deletes its directory: on
            // Windows a running CLI still holds the model open.
            p.WaitForExit();
            throw new TimeoutException("CLI did not exit within 2 minutes");
        }

        stdout.Wait();
        return (p.ExitCode, stdoutBytes.ToArray(), stderr.Result);
    }

    /// <summary>The absolute path of a repository file, found upward from the test binaries.</summary>
    internal static string RepoPath(string relative)
    {
        DirectoryInfo? d = new(AppContext.BaseDirectory);
        while (d is not null)
        {
            string path = Path.Join(d.FullName, relative.Replace('/', Path.DirectorySeparatorChar));
            if (File.Exists(path))
            {
                return path;
            }

            d = d.Parent;
        }

        throw new FileNotFoundException($"Could not locate {relative} from {AppContext.BaseDirectory}");
    }
}
