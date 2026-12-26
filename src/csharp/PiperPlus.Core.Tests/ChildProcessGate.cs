using System.Diagnostics;

namespace PiperPlus.Core.Tests;

/// <summary>
/// Keeps the test host from starting a child process while native
/// ONNX Runtime has a model file open.
/// </summary>
/// <remarks>
/// <para>
/// ORT opens the model it loads, and the optimized-model cache it writes
/// (<c>model.cpu.opt.onnx.&lt;pid&gt;.&lt;n&gt;.tmp</c>), with native handles a
/// child process inherits: <c>_wsopen_s</c> without <c>_O_NOINHERIT</c> on
/// Windows, <c>open</c> without <c>O_CLOEXEC</c> on POSIX. A child started in
/// that window (the CLI tests start <c>dotnet exec PiperPlus.Cli.dll</c> from
/// classes that run in parallel with the model tests) keeps the file open
/// until it exits. On Windows the handle denies delete and rename, so the
/// test's <c>Directory.Delete</c> fails with "The process cannot access the
/// file 'model.onnx' because it is being used by another process", and the
/// cache temp is not renamed into place (it is left behind, and the
/// directory cannot be removed either). The session itself holds no file once
/// it is created, so disposing it does not help.
/// </para>
/// <para>
/// The tests that start a child and the tests that load a model from a
/// directory they then delete go through this gate: no child is started
/// while a gated load has a file open. <c>ChildProcessGateTests</c> checks it.
/// </para>
/// </remarks>
internal static class ChildProcessGate
{
    private static readonly Lock S_gate = new();

    /// <summary>Start <paramref name="process"/> while no gated load is running.</summary>
    internal static void Start(Process process)
    {
        lock (S_gate)
        {
            process.Start();
        }
    }

    /// <summary>Run <paramref name="open"/> (a model load) while no gated child is being started.</summary>
    /// <returns>What <paramref name="open"/> returns.</returns>
    internal static T Open<T>(Func<T> open)
    {
        lock (S_gate)
        {
            return open();
        }
    }
}
