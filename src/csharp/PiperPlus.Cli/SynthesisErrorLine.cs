// How the CLI reports a synthesis that failed
// (docs/spec/onnx-io-signature.toml [runtime_feed.cli]).
//
// In its own file, not in Program.cs, so PiperPlus.Cli.Tests can source-link
// it (Program.cs cannot be: its Main would collide with the test host's).

using System;
using System.IO;

namespace PiperPlus.Cli;

internal static partial class Program
{
    /// <summary>The prefix of a contract error, written as the whole line.</summary>
    internal const string ContractErrorPrefix = "piper-plus: ";

    /// <summary>
    /// The line to write for a failed synthesis. A contract error (a message
    /// that starts with <c>piper-plus: </c>, such as
    /// <c>piper-plus: output: wrong-dtype</c>, <c>piper-plus: output: missing</c>
    /// or <c>piper-plus: speaker_embedding: wrong-dim</c>, also when wrapped in
    /// another exception) is that message alone, on one line, followed by
    /// <c> on line N</c> for an input line (<c> [JSONL line N]</c> for a
    /// JSONL line, <c>docs/spec/inference-input-contract.toml</c> <c>[jsonl]</c>
    /// <c>line_suffix</c>), without the
    /// <c> (Parameter '...')</c> .NET appends to an argument error and without
    /// a stack trace. Any other error keeps <c>[ERR] {context}: {message}</c>.
    /// </summary>
    /// <param name="ex">The exception the synthesis threw.</param>
    /// <param name="context">The wording before a non-contract message, e.g. <c>Synthesis failed on line 2</c>.</param>
    /// <param name="line">The 1-based input line, or <c>null</c>.</param>
    /// <param name="jsonl"><c>true</c> when <paramref name="line"/> is a physical JSONL line.</param>
    /// <returns>The line, without the newline.</returns>
    internal static string SynthesisErrorLine(Exception ex, string context, int? line, bool jsonl = false)
    {
        ArgumentNullException.ThrowIfNull(ex);

        for (Exception? e = ex; e is not null; e = e.InnerException)
        {
            string message = e.Message;
            if (!message.StartsWith(ContractErrorPrefix, StringComparison.Ordinal))
            {
                continue;
            }

            if (e is ArgumentException { ParamName: { } param }
                && message.EndsWith($" (Parameter '{param}')", StringComparison.Ordinal))
            {
                message = message[..^$" (Parameter '{param}')".Length];
            }

            int newline = message.AsSpan().IndexOfAny('\r', '\n');
            if (newline >= 0)
            {
                message = message[..newline];
            }

            return message + LineSuffix(line, jsonl);
        }

        // ONNX Runtime's run failed: "piper-plus: inference: run-failed (<reason>)"
        // on one line (docs/spec/output-file-contract.toml [error_line]).
        for (Exception? e = ex; e is not null; e = e.InnerException)
        {
            if (e is Microsoft.ML.OnnxRuntime.OnnxRuntimeException)
            {
                string reason = e.Message.ReplaceLineEndings(" ");
                return line is int n && !jsonl
                    ? $"piper-plus: inference: run-failed ({reason} on line {n})"
                    : $"piper-plus: inference: run-failed ({reason})" + LineSuffix(line, jsonl);
            }
        }

        // ONNX Runtime's run failed: "piper-plus: inference: run-failed (<reason>)"
        // on one line (docs/spec/output-file-contract.toml [error_line]).
        for (Exception? e = ex; e is not null; e = e.InnerException)
        {
            if (e is Microsoft.ML.OnnxRuntime.OnnxRuntimeException)
            {
                string reason = e.Message.ReplaceLineEndings(" ");
                return line is int n
                    ? $"piper-plus: inference: run-failed ({reason} on line {n})"
                    : $"piper-plus: inference: run-failed ({reason})";
            }
        }

        return $"[ERR] {context}: {ex.Message}";
    }

    /// <summary>
    /// Writes <see cref="SynthesisErrorLine"/> to stderr.
    /// </summary>
    /// <param name="ex">The exception the synthesis threw.</param>
    /// <param name="context">The wording before a non-contract message.</param>
    /// <param name="line">The 1-based input line, or <c>null</c>.</param>
    /// <param name="output">Where to write; stderr when <c>null</c>.</param>
    /// <param name="jsonl"><c>true</c> when <paramref name="line"/> is a physical JSONL line.</param>
    internal static void ReportSynthesisError(Exception ex, string context, int? line, TextWriter? output = null, bool jsonl = false)
    {
        (output ?? Console.Error).WriteLine(SynthesisErrorLine(ex, context, line, jsonl));
    }

    private static string LineSuffix(int? line, bool jsonl) => line switch
    {
        null => string.Empty,
        int n when jsonl => JsonlInput.LineSuffix(n),
        int n => $" on line {n}",
    };
}
