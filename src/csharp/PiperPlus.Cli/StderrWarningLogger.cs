// The ILogger the CLI hands to PiperPlus.Core calls that report through a
// logger (SessionFactory.Warmup, PiperSession.Logger): warnings and errors go
// to stderr, with --debug also the debug messages (the "ONNX feed: ..." line
// of each run), and the rest is dropped. Without it the core logged to
// NullLogger, so a warmup that met a non-float32 audio output
// ("piper-plus: output: wrong-dtype") said nothing before the synthesis
// failed (docs/spec/onnx-io-signature.toml [runtime_feed]).
//
// A message that starts with "piper-plus: " (a contract code, such as the
// "piper-plus: durations: wrong-dtype" warning) is written as it is, so the
// line starts with the code; any other message gets the CLI's "[WRN]" /
// "[ERR]" / "[DBG]" prefix.

using System;
using System.IO;
using Microsoft.Extensions.Logging;

namespace PiperPlus.Cli;

internal sealed class StderrWarningLogger : ILogger
{
    /// <summary>The prefix of a contract message, written without a level prefix.</summary>
    internal const string ContractPrefix = "piper-plus: ";

    /// <summary>The prefix of the core's durations warning (<c>piper-plus: durations: wrong-dtype</c>).</summary>
    internal const string DurationsPrefix = "piper-plus: durations:";

    private readonly TextWriter _output;
    private readonly bool _debug;

    internal StderrWarningLogger(TextWriter output, bool debug = false)
    {
        _output = output;
        _debug = debug;
    }

    /// <summary>
    /// Leave out the core's <c>piper-plus: durations:</c> warnings. Set with
    /// <c>--output-timing</c>: the CLI then prints one
    /// <c>piper-plus: durations: &lt;code&gt; (...); no timing written to &lt;path&gt;</c>
    /// line per timing file it could not write, which replaces the warning of
    /// each synthesis (<c>docs/spec/onnx-io-signature.toml</c> <c>[runtime_feed.cli]</c>).
    /// </summary>
    internal bool DropDurationsWarnings { get; init; }

    public IDisposable? BeginScope<TState>(TState state)
        where TState : notnull => null;

    public bool IsEnabled(LogLevel logLevel) =>
        logLevel != LogLevel.None
        && (logLevel >= LogLevel.Warning || (_debug && logLevel == LogLevel.Debug));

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

        string message = formatter(state, exception);
        if (DropDurationsWarnings && message.StartsWith(DurationsPrefix, StringComparison.Ordinal))
        {
            return;
        }

        if (message.StartsWith(ContractPrefix, StringComparison.Ordinal))
        {
            _output.WriteLine(message);
            return;
        }

        string prefix = logLevel switch
        {
            LogLevel.Debug => "[DBG]",
            LogLevel.Warning => "[WRN]",
            _ => "[ERR]",
        };
        _output.WriteLine($"{prefix} {message}");
    }
}
