using System.Collections.Concurrent;
using System.Diagnostics;
using Microsoft.ML.OnnxRuntime;
using PiperPlus.Core.Inference;

namespace PiperPlus.Core.Tests;

/// <summary>
/// <see cref="ChildProcessGate"/>: a child the test host starts while models
/// load through the gate inherits no handle to a model file or to the
/// optimized-model cache ORT writes. Without the gate the children inherit
/// them (on Windows that is the "being used by another process" failure of
/// <c>Directory.Delete</c> in <c>OnnxIoKindsContractTests</c>).
/// </summary>
// SessionFactory.Create reads PIPER_PLUS_DISABLE_CACHE, which other tests in
// this collection set: run with them, not beside them, so the cache is written.
[Collection("EnvVars")]
public sealed class ChildProcessGateTests
{
    private const string ModelFixture = "tests/fixtures/onnx_io_kinds/zero-shot-multilingual-prosody.onnx";

    [Fact]
    public async Task ChildStartedWhileModelsLoad_InheritsNoModelHandle()
    {
        if (OperatingSystem.IsWindows())
        {
            Assert.Skip("The open handles of a child are listed from /proc or lsof; on Windows the OnnxIoKindsContractTests deletes are the check.");
        }

        string root = Path.Join(Path.GetTempPath(), "piper-child-gate-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        var children = new ConcurrentQueue<Process>();
        using var stop = new CancellationTokenSource();
        Task spawner = Task.Run(StartChildrenUntilStopped, TestContext.Current.CancellationToken);

        try
        {
            string source = Path.Join(TextSanitizerContractTests.RepoRoot(), ModelFixture);
            for (int i = 0; i < 15; i++)
            {
                string dir = Path.Join(root, i.ToString(System.Globalization.CultureInfo.InvariantCulture));
                Directory.CreateDirectory(dir);
                string model = Path.Join(dir, "model.onnx");
                File.Copy(source, model);
                using InferenceSession session = ChildProcessGate.Open(() => SessionFactory.Create(model));
            }

            stop.Cancel();
            await spawner;

            int[] alive = children.Where(p => !p.HasExited).Select(p => p.Id).ToArray();
            Assert.NotEmpty(alive);
            string[] held = OpenFilesUnder(root, alive);
            Assert.True(held.Length == 0, $"children hold {held.Length} handles to the model files:\n{string.Join("\n", held.Take(10))}");
        }
        finally
        {
            stop.Cancel();
            foreach (Process child in children)
            {
                try
                {
                    if (!child.HasExited)
                    {
                        child.Kill();
                    }

                    child.WaitForExit();
                }
                catch (InvalidOperationException)
                {
                    // Exited between the check and the kill.
                }

                child.Dispose();
            }

            Directory.Delete(root, recursive: true);
        }

        // A child every few milliseconds, each alive for seconds, so some
        // are started while a load has a file open.
        async Task StartChildrenUntilStopped()
        {
            while (!stop.IsCancellationRequested)
            {
                var child = new Process
                {
                    StartInfo = new ProcessStartInfo("sleep", "4")
                    {
                        UseShellExecute = false,
                        RedirectStandardOutput = true,
                    },
                };
                ChildProcessGate.Start(child);
                children.Enqueue(child);
                await Task.Delay(5, TestContext.Current.CancellationToken);
            }
        }
    }

    /// <summary>The files under <paramref name="root"/> the processes hold open.</summary>
    private static string[] OpenFilesUnder(string root, int[] pids)
    {
        string marker = Path.GetFileName(root);
        if (OperatingSystem.IsLinux())
        {
            var held = new List<string>();
            foreach (int pid in pids)
            {
                try
                {
                    foreach (string fd in Directory.GetFiles($"/proc/{pid}/fd"))
                    {
                        string? target = new FileInfo(fd).LinkTarget;
                        if (target is not null && target.Contains(marker, StringComparison.Ordinal))
                        {
                            held.Add($"{pid}: {target}");
                        }
                    }
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                {
                    // The child exited while it was listed.
                }
            }

            return [.. held];
        }

        var psi = new ProcessStartInfo("lsof", ["-n", "-P", "-p", string.Join(",", pids)])
        {
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        };
        using Process lsof = Process.Start(psi)!;
        Task<string> stderr = lsof.StandardError.ReadToEndAsync(TestContext.Current.CancellationToken);
        string output = lsof.StandardOutput.ReadToEnd();
        lsof.WaitForExit();
        _ = stderr.Result;
        return output.Split('\n').Where(l => l.Contains(marker, StringComparison.Ordinal)).ToArray();
    }
}
