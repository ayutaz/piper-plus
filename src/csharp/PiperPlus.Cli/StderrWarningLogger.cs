// The ILogger the CLI hands to PiperPlus.Core calls that report through a
// logger (SessionFactory.Warmup): warnings and errors go to stderr with the
// CLI's "[WRN]" / "[ERR]" prefixes, the rest is dropped. Without it the core
// logged to NullLogger, so a warmup that met a non-float32 audio output
// ("piper-plus: output: wrong-dtype") said nothing before the synthesis
// failed (docs/spec/onnx-io-signature.toml [runtime_feed]).

using System;
using System.IO;
using Microsoft.Extensions.Logging;

namespace PiperPlus.Cli;

internal sealed class StderrWarningLogger : ILogger
{
    private readonly TextWriter _output;

    internal StderrWarningLogger(TextWriter output)
    {
        _output = output;
    }

    public IDisposable? BeginScope<TState>(TState state)
        where TState : notnull => null;

    public bool IsEnabled(LogLevel logLevel) =>
        logLevel >= LogLevel.Warning && logLevel != LogLevel.None;

    public void Log<TState>(
        LogLevel logLevel,
        EventId eventId,
        TState state,
        Exception? exception,
        Func<TState, Exception?, string> formatter)
    {
        if (!IsEnabled(logLevel))
        {
            return;
        }

        string prefix = logLevel == LogLevel.Warning ? "[WRN]" : "[ERR]";
        _output.WriteLine($"{prefix} {formatter(state, exception)}");
    }
}
