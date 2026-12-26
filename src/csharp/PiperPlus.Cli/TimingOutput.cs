using PiperPlus.Core.Inference;

namespace PiperPlus.Cli;

internal static partial class Program
{
    internal static string? TimingPathForUtterance(string? path, int index)
    {
        if (string.IsNullOrEmpty(path) || path == "-")
        {
            return path;
        }

        string extension = Path.GetExtension(path);
        return path[..^extension.Length] + $"_{index:D3}" + extension;
    }

    /// <summary>Prefix of the warning for <c>--output-timing</c> with a model that has no durations output.</summary>
    internal const string DurationsMissingWarning = "piper-plus: durations: missing";

    /// <summary>
    /// Writes the timing file, or, when the synthesis had no durations
    /// (<paramref name="timingUnavailable"/>), writes none and exits 0 with
    /// the audio already written. A model without a durations output gets one
    /// <see cref="DurationsMissingWarning"/> line here; one whose durations
    /// are not float32 already got <c>piper-plus: durations: wrong-dtype</c>
    /// from the session, so nothing more is said.
    /// </summary>
    internal static void WriteTimingOutput(
        string? path,
        string format,
        List<TimingWriter.PhonemeTimingEntry> entries,
        int sampleRate,
        bool timingUnavailable,
        bool modelHasDurations)
    {
        if (string.IsNullOrEmpty(path))
        {
            return;
        }

        if (!timingUnavailable)
        {
            WriteTimingOutput(path, format, entries, sampleRate);
            return;
        }

        if (!modelHasDurations)
        {
            Console.Error.WriteLine(
                $"{DurationsMissingWarning} (the model has no durations output, so the timing file {path} was not written)");
        }
    }

    internal static void WriteTimingOutput(string? path, string format, List<TimingWriter.PhonemeTimingEntry> entries, int sampleRate)
    {
        if (string.IsNullOrEmpty(path))
        {
            return;
        }

        using Stream output = path == "-" ? Console.OpenStandardOutput() : File.Create(path);
        switch (format.ToLowerInvariant())
        {
            case "json": TimingWriter.WriteJson(output, entries, sampleRate); break;
            case "tsv": TimingWriter.WriteTsv(output, entries); break;
            case "srt": TimingWriter.WriteSrt(output, entries); break;
            default: throw new ArgumentException($"Unknown timing format: {format}");
        }
    }
}
