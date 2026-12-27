using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using PiperPlus.Core.Inference;

namespace PiperPlus.Cli;

internal static partial class Program
{
    internal static string? TimingPathForUtterance(string? path, int index)
    {
        // A std device name (-, /dev/stdout, ...) is the stream itself, not a
        // file name to number.
        if (string.IsNullOrEmpty(path) || ClassifyOutputPath(path) != StdStream.None)
        {
            return path;
        }

        string extension = Path.GetExtension(path);
        return path[..^extension.Length] + $"_{index:D3}" + extension;
    }

    /// <summary>
    /// Prefix of the one stderr line for a timing file <c>--output-timing</c>
    /// could not write (<c>docs/spec/onnx-io-signature.toml</c>
    /// <c>[runtime_feed.cli]</c>).
    /// </summary>
    internal const string DurationsLinePrefix = "piper-plus: durations: ";

    /// <summary>
    /// Why no timing can be made with this model at all:
    /// <c>missing (...)</c> for a graph without a <c>durations</c> output,
    /// <c>wrong-dtype (...)</c> for one that is not float32, or <c>null</c>
    /// when the model has a float32 <c>durations</c> output.
    /// </summary>
    /// <param name="outputs">The session's output metadata.</param>
    /// <returns>The code and reason, or <c>null</c>.</returns>
    internal static string? DurationsProblem(IReadOnlyDictionary<string, NodeMetadata> outputs)
    {
        ArgumentNullException.ThrowIfNull(outputs);
        if (!outputs.TryGetValue("durations", out NodeMetadata? durations))
        {
            return "missing (the model has no durations output)";
        }

        TensorElementType type = durations.ElementDataType;
        return type == TensorElementType.Float
            ? null
            : $"wrong-dtype (the model's durations output is {OnnxDtypeName(type)}, expected float32)";
    }

    /// <summary>
    /// The line for a timing file that is not written:
    /// <c>piper-plus: durations: &lt;code&gt; (&lt;reason&gt;); no timing written to &lt;path&gt;</c>.
    /// The model's problem (<see cref="DurationsProblem"/>) wins over
    /// <paramref name="unavailableReason"/>, which is the reason of the
    /// <c>unavailable</c> code.
    /// </summary>
    /// <param name="durationsProblem">From <see cref="DurationsProblem"/>.</param>
    /// <param name="unavailableReason">Why this synthesis has no aligned durations.</param>
    /// <param name="path">The timing path that was not written.</param>
    /// <returns>The line, without the newline.</returns>
    internal static string DurationsLine(string? durationsProblem, string unavailableReason, string path) =>
        $"{DurationsLinePrefix}{durationsProblem ?? $"unavailable ({unavailableReason})"}; no timing written to {path}";

    /// <summary>
    /// Writes the timing file, or, when the synthesis had no usable durations
    /// (<paramref name="unavailableReason"/> is set), writes none and prints
    /// one <see cref="DurationsLine"/> to stderr, also under <c>--quiet</c>.
    /// The audio is written by the caller and the exit code stays 0. The
    /// session's own per-synthesis wrong-dtype warning is left out with
    /// <c>--output-timing</c> (<see cref="StderrWarningLogger.DropDurationsWarnings"/>),
    /// so this is the only <c>piper-plus: durations:</c> line per file.
    /// </summary>
    /// <param name="path">The timing path, or <c>null</c> / empty without <c>--output-timing</c>.</param>
    /// <param name="format">json, tsv or srt.</param>
    /// <param name="entries">The timing entries.</param>
    /// <param name="sampleRate">The audio sample rate.</param>
    /// <param name="unavailableReason"><c>null</c> when the entries are complete, else why there are none.</param>
    /// <param name="durationsProblem">From <see cref="DurationsProblem"/>.</param>
    internal static void WriteTimingOutput(
        string? path,
        string format,
        List<TimingWriter.PhonemeTimingEntry> entries,
        int sampleRate,
        string? unavailableReason,
        string? durationsProblem)
    {
        if (string.IsNullOrEmpty(path))
        {
            return;
        }

        if (unavailableReason is null)
        {
            WriteTimingOutput(path, format, entries, sampleRate);
            return;
        }

        Console.Error.WriteLine(DurationsLine(durationsProblem, unavailableReason, path));
    }

    internal static void WriteTimingOutput(string? path, string format, List<TimingWriter.PhonemeTimingEntry> entries, int sampleRate)
    {
        if (string.IsNullOrEmpty(path))
        {
            return;
        }

        // Written like the WAV (output-file-contract [timing]): a std device
        // is the stream, any other path is opened after the WAV was written,
        // truncated, its parent not created; a failure is one
        // "piper-plus: output-timing: <code> (<path>)" line.
        string kind = format.ToLowerInvariant();
        if (kind is not ("json" or "tsv" or "srt"))
        {
            throw new ArgumentException($"Unknown timing format: {format}");
        }

        WriteOutput(OutputTimingSubsystem, path, output =>
        {
            switch (kind)
            {
                case "json": TimingWriter.WriteJson(output, entries, sampleRate); break;
                case "tsv": TimingWriter.WriteTsv(output, entries); break;
                default: TimingWriter.WriteSrt(output, entries); break;
            }
        });
    }

    /// <summary>The ONNX name of an element type (<c>float16</c>, <c>int64</c>, ...).</summary>
    private static string OnnxDtypeName(TensorElementType type) => type switch
    {
        TensorElementType.Float => "float32",
        TensorElementType.Float16 => "float16",
        TensorElementType.Double => "float64",
        TensorElementType.Int64 => "int64",
        TensorElementType.Int32 => "int32",
        _ => type.ToString().ToLowerInvariant(),
    };
}
