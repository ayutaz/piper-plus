// How the CLI writes the files it is asked for
// (docs/spec/output-file-contract.toml).

using PiperPlus.Core.Inference;

namespace PiperPlus.Cli;

/// <summary>Which of the process's own streams an output path names.</summary>
internal enum StdStream
{
    /// <summary>A regular path, opened as a file.</summary>
    None,

    /// <summary>The CLI's stdout (fd 1).</summary>
    Stdout,

    /// <summary>The CLI's stderr (fd 2).</summary>
    Stderr,
}

/// <summary>
/// An output the CLI could not write: <c>Program.Main</c> prints
/// <see cref="Line"/> as the one stderr line and exits 1
/// (<c>[error_line]</c> of docs/spec/output-file-contract.toml).
/// </summary>
public sealed class OutputFileException : Exception
{
    public OutputFileException()
    {
    }

    public OutputFileException(string message)
        : base(message)
    {
    }

    public OutputFileException(string message, Exception innerException)
        : base(message, innerException)
    {
    }

    internal OutputFileException(string subsystem, string code, string path, string? detail = null, Exception? inner = null)
        : base($"piper-plus: {subsystem}: {code} ({path}{(detail is null ? string.Empty : ": " + detail.ReplaceLineEndings(" "))})", inner)
    {
    }

    /// <summary>Gets the error line, without the newline.</summary>
    internal string Line => Message;
}

/// <summary>
/// The reader of stdout or stderr went away while the CLI was writing an
/// output there (EPIPE): the CLI stops, prints nothing and exits 0
/// (<c>[std_device] broken_pipe</c>).
/// </summary>
public sealed class StdStreamClosedException : Exception
{
    public StdStreamClosedException()
    {
    }

    public StdStreamClosedException(string message)
        : base(message)
    {
    }

    public StdStreamClosedException(string message, Exception innerException)
        : base(message, innerException)
    {
    }
}

internal static partial class Program
{
    /// <summary>The subsystem of <c>--output-file</c>, <c>-f</c> and a JSONL line's <c>output_file</c>.</summary>
    internal const string OutputFileSubsystem = "output-file";

    /// <summary>The subsystem of <c>--output-dir</c> and the files in it.</summary>
    internal const string OutputDirSubsystem = "output-dir";

    /// <summary>The subsystem of <c>--output-timing</c>.</summary>
    internal const string OutputTimingSubsystem = "output-timing";

    private static readonly string[] S_stdoutPosix = ["-", "/dev/stdout", "/dev/fd/1", "/proc/self/fd/1"];
    private static readonly string[] S_stderrPosix = ["/dev/stderr", "/dev/fd/2", "/proc/self/fd/2"];

    /// <summary>
    /// The stream an output path names, compared as an exact string
    /// (<c>[std_device]</c>): on Windows only <c>-</c> is stdout and stderr
    /// has no name.
    /// </summary>
    /// <param name="path">The path as the user gave it.</param>
    /// <returns>The stream, or <see cref="StdStream.None"/> for a regular path.</returns>
    internal static StdStream ClassifyOutputPath(string? path)
    {
        if (path is null)
        {
            return StdStream.None;
        }

        if (path == "-")
        {
            return StdStream.Stdout;
        }

        if (OperatingSystem.IsWindows())
        {
            return StdStream.None;
        }

        if (Array.IndexOf(S_stdoutPosix, path) >= 0)
        {
            return StdStream.Stdout;
        }

        return Array.IndexOf(S_stderrPosix, path) >= 0 ? StdStream.Stderr : StdStream.None;
    }

    /// <summary>
    /// Writes one output to <paramref name="path"/>
    /// (<c>[regular_path]</c> / <c>[std_device]</c>). A std device name is
    /// not opened: the bytes go to the process's stdout / stderr stream in
    /// order. Any other path is opened now (after the synthesis), created if
    /// missing and truncated if present, following a symlink and keeping an
    /// existing file's mode and hard links, and written from the start with
    /// no seek. The parent directory is not created.
    /// </summary>
    /// <param name="subsystem">The flag that named the path (<see cref="OutputFileSubsystem"/>, ...).</param>
    /// <param name="path">The path as the user gave it.</param>
    /// <param name="write">Writes the complete bytes to the stream.</param>
    /// <exception cref="OutputFileException">The path cannot be opened or written.</exception>
    /// <exception cref="StdStreamClosedException">The reader of stdout / stderr went away.</exception>
    internal static void WriteOutput(string subsystem, string path, Action<Stream> write)
    {
        switch (ClassifyOutputPath(path))
        {
            case StdStream.Stdout:
                WriteStdStream(Console.OpenStandardOutput(), subsystem, path, write);
                return;
            case StdStream.Stderr:
                WriteStdStream(Console.OpenStandardError(), subsystem, path, write);
                return;
        }

        CheckBeforeOpen(subsystem, path);

        FileStream file;
        try
        {
            // FileMode.Create opens the path itself (no temporary file, no
            // rename) and truncates it after the open; a new file gets
            // 0666 & ~umask.
            file = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.Read);
        }
        catch (UnauthorizedAccessException ex)
        {
            throw new OutputFileException(subsystem, "permission-denied", path, inner: ex);
        }
        catch (IOException ex)
        {
            // A race with the checks above, or an error the checks do not see.
            CheckBeforeOpen(subsystem, path);
            throw new OutputFileException(subsystem, "open-failed", path, ex.Message, ex);
        }

        try
        {
            using (file)
            {
                write(file);
                file.Flush();
            }
        }
        catch (IOException ex)
        {
            throw new OutputFileException(subsystem, "write-failed", path, ex.Message, ex);
        }
    }

    /// <summary>
    /// Writes a WAV to <paramref name="path"/> with <see cref="WriteOutput"/>
    /// and logs the path of a regular file (nothing for a std device).
    /// </summary>
    /// <param name="subsystem">The flag that named the path.</param>
    /// <param name="path">The path as the user gave it (or the file in --output-dir).</param>
    /// <param name="audio">Mono int16 PCM.</param>
    /// <param name="sampleRate">The sample rate.</param>
    /// <param name="quiet">--quiet.</param>
    internal static void WriteWavOutput(string subsystem, string path, short[] audio, int sampleRate, bool quiet)
    {
        WriteOutput(subsystem, path, stream => WavWriter.Write(stream, audio, sampleRate));
        if (ClassifyOutputPath(path) == StdStream.None)
        {
            LogInfo(quiet, path);
        }
    }

    /// <summary>Writes one output to stdout (<c>-</c> and the other stdout names).</summary>
    /// <param name="write">Writes the complete bytes to the stream.</param>
    internal static void WriteStdout(Action<Stream> write) =>
        WriteStdStream(Console.OpenStandardOutput(), OutputFileSubsystem, "-", write);

    /// <summary>
    /// Creates <c>--output-dir</c> with its parents when it is missing
    /// (<c>[output_dir]</c>); a path that exists and is not a directory is
    /// <c>piper-plus: output-dir: not-a-directory</c>.
    /// </summary>
    /// <param name="dir">The directory.</param>
    /// <param name="given">The path as the user gave it.</param>
    /// <exception cref="OutputFileException">It cannot be created.</exception>
    internal static void EnsureOutputDir(DirectoryInfo dir, string given)
    {
        ArgumentNullException.ThrowIfNull(dir);
        string path = dir.FullName;
        if (Directory.Exists(path))
        {
            return;
        }

        if (File.Exists(path) || AncestorIsFile(path))
        {
            throw new OutputFileException(OutputDirSubsystem, "not-a-directory", given);
        }

        try
        {
            Directory.CreateDirectory(path);
        }
        catch (UnauthorizedAccessException ex)
        {
            throw new OutputFileException(OutputDirSubsystem, "permission-denied", given, inner: ex);
        }
        catch (IOException ex)
        {
            if (File.Exists(path) || AncestorIsFile(path))
            {
                throw new OutputFileException(OutputDirSubsystem, "not-a-directory", given, inner: ex);
            }

            throw new OutputFileException(OutputDirSubsystem, "open-failed", given, ex.Message, ex);
        }

        dir.Refresh();
    }

    private static void WriteStdStream(Stream stream, string subsystem, string path, Action<Stream> write)
    {
        try
        {
            using (stream)
            {
                write(stream);
                stream.Flush();
            }
        }
        catch (IOException ex) when (IsBrokenPipe(ex))
        {
            throw new StdStreamClosedException("the reader of the output stream went away", ex);
        }
        catch (IOException ex)
        {
            throw new OutputFileException(subsystem, "write-failed", path, ex.Message, ex);
        }
    }

    /// <summary>
    /// EPIPE (32 on Linux and macOS), or ERROR_BROKEN_PIPE / ERROR_NO_DATA on
    /// Windows. .NET's console streams already drop these; a stream that does
    /// not is handled the same way.
    /// </summary>
    private static bool IsBrokenPipe(IOException ex)
    {
        int code = ex.HResult;
        return OperatingSystem.IsWindows()
            ? (code & 0xFFFF) is 109 or 232
            : code == 32;
    }

    /// <summary>
    /// The checks before a path is opened, so the code is the same word on
    /// every OS (Windows reports a directory as access denied, and .NET
    /// reports ENOTDIR as a missing directory).
    /// </summary>
    private static void CheckBeforeOpen(string subsystem, string path)
    {
        if (Directory.Exists(path))
        {
            throw new OutputFileException(subsystem, "is-directory", path);
        }

        string? parent = Path.GetDirectoryName(Path.GetFullPath(path));
        if (string.IsNullOrEmpty(parent) || Directory.Exists(parent))
        {
            return;
        }

        string code = File.Exists(parent) || AncestorIsFile(parent) ? "not-a-directory" : "parent-missing";
        throw new OutputFileException(subsystem, code, path);
    }

    /// <summary>The nearest existing ancestor of <paramref name="path"/> is not a directory.</summary>
    private static bool AncestorIsFile(string path)
    {
        for (string? p = Path.GetDirectoryName(path); !string.IsNullOrEmpty(p); p = Path.GetDirectoryName(p))
        {
            if (Directory.Exists(p))
            {
                return false;
            }

            if (File.Exists(p))
            {
                return true;
            }
        }

        return false;
    }
}
