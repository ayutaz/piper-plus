using Microsoft.ML.OnnxRuntime;
using PiperPlus.Cli;
using Xunit;

namespace PiperPlus.Cli.Tests;

/// <summary>
/// The CLI's ONNX Runtime environment logs nothing below fatal
/// (docs/spec/output-file-contract.toml [ort_log]).
/// </summary>
/// <remarks>
/// The session's LogSeverityLevel does not cover the environment: on a Linux
/// host without a GPU, OrtEnv.Instance() at its default level printed
/// "[W:onnxruntime:CSharpOnnxRuntime, device_discovery.cc ...] GPU device
/// discovery failed" on every CLI run (the CircleCI run of
/// OutputFileCliTests). macOS and the GitHub-hosted runners do not print the
/// line, so this checks the level itself.
/// </remarks>
public class QuietOrtEnvironmentTests
{
    [Fact]
    public void Ensure_LeavesTheEnvironmentAtFatal()
    {
        QuietOrtEnvironment.Ensure();

        Assert.True(OrtEnv.IsCreated);
        Assert.Equal(OrtLoggingLevel.ORT_LOGGING_LEVEL_FATAL, OrtEnv.Instance().EnvLogLevel);
    }

    [Fact]
    public void Ensure_CanBeCalledAgain()
    {
        QuietOrtEnvironment.Ensure();
        QuietOrtEnvironment.Ensure();

        Assert.Equal(OrtLoggingLevel.ORT_LOGGING_LEVEL_FATAL, OrtEnv.Instance().EnvLogLevel);
    }
}
