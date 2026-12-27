using Microsoft.ML.OnnxRuntime;

namespace PiperPlus.Cli;

/// <summary>
/// Creates ONNX Runtime's process-wide environment with log level fatal before
/// the CLI's first session (docs/spec/output-file-contract.toml [ort_log]).
/// </summary>
/// <remarks>
/// The session's <c>LogSeverityLevel</c> does not cover what ONNX Runtime logs
/// while it creates the environment: <c>OrtEnv.Instance()</c> uses the default
/// level (warning), and on a Linux host without a GPU (a container) ONNX
/// Runtime 1.22+ then prints "[W:onnxruntime:CSharpOnnxRuntime,
/// device_discovery.cc ...] GPU device discovery failed" to stderr on every
/// run. Called right before a session is created, not at startup, so that
/// <c>--help</c> and <c>--version</c> do not load the native library. If the
/// environment already exists, its level is set to fatal as well.
/// </remarks>
internal static class QuietOrtEnvironment
{
    private static readonly object Gate = new();

    internal static void Ensure()
    {
        lock (Gate)
        {
            if (OrtEnv.IsCreated)
            {
                OrtEnv.Instance().EnvLogLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_FATAL;
                return;
            }

            var options = new EnvironmentCreationOptions
            {
                logId = "piper-plus",
                logLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_FATAL,
            };
            OrtEnv.CreateInstanceWithOptions(ref options);
        }
    }
}
