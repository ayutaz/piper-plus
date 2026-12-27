using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using Xunit;

namespace PiperPlus.Cli.Tests;

/// <summary>
/// Shared model copies for <see cref="OutputFileCliTests"/>: the fixture's
/// <c>ok</c> and <c>run-error</c> models with their configs, copied once into
/// a temporary directory (the ORT optimized-model cache would be written next
/// to the model; the cases also turn it off with <c>PIPER_PLUS_DISABLE_CACHE</c>).
/// </summary>
public sealed class OutputFileModels : IDisposable
{
    public OutputFileModels()
    {
        Dir = Path.Join(Path.GetTempPath(), "piper-output-file-models-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(Dir);
        foreach (JsonProperty model in OutputFileCliTests.S_fixture.Value.RootElement.GetProperty("models").EnumerateObject())
        {
            string onnx = Path.Join(Dir, model.Name + ".onnx");
            File.Copy(CliRunner.RepoPath(model.Value.GetProperty("model").GetString()!), onnx);
            File.Copy(CliRunner.RepoPath(model.Value.GetProperty("config").GetString()!), onnx + ".json");
        }
    }

    internal string Dir { get; }

    internal string Model(string name) => Path.Join(Dir, name + ".onnx");

    public void Dispose() => Directory.Delete(Dir, recursive: true);
}

/// <summary>
/// The output file contract (<c>docs/spec/output-file-contract.toml</c>)
/// through the built CLI: every case of
/// <c>tests/fixtures/output_file/output_file_cases.json</c> for this
/// platform, one CLI run per case, compared with the case's <c>expect</c>
/// (exit code, the one <c>piper-plus: &lt;subsystem&gt;: &lt;code&gt; (...)</c>
/// line, no stack trace or ONNX Runtime log line, stdout, and the files left
/// in the case root).
/// </summary>
public sealed partial class OutputFileCliTests : IClassFixture<OutputFileModels>
{
    internal const string CasesFixture = "tests/fixtures/output_file/output_file_cases.json";

    internal static readonly Lazy<JsonDocument> S_fixture = new(
        () => JsonDocument.Parse(File.ReadAllText(CliRunner.RepoPath(CasesFixture))));

    /// <summary>The CLI flag of each fixture flag name.</summary>
    private static readonly Dictionary<string, string> S_flags = new(StringComparer.Ordinal)
    {
        ["output-file"] = "--output-file",
        ["output-dir"] = "--output-dir",
        ["output-timing"] = "--output-timing",
    };

    /// <summary>The flags of the C# CLI (contract <c>[cli.runtimes.csharp]</c>).</summary>
    private static readonly string[] S_csharpFlags = ["output-file", "output-dir", "output-timing", "json-input"];

    private readonly OutputFileModels _models;

    public OutputFileCliTests(OutputFileModels models)
    {
        _models = models;
    }

    private static JsonElement Root => S_fixture.Value.RootElement;

    private static string Platform => OperatingSystem.IsWindows() ? "windows" : "posix";

    /// <summary>The cases for this platform whose flags the C# CLI has.</summary>
    public static TheoryData<string> Cases()
    {
        var data = new TheoryData<string>();
        foreach (JsonElement c in Root.GetProperty("cases").EnumerateArray())
        {
            bool onPlatform = c.GetProperty("platforms").EnumerateArray().Any(p => p.GetString() == Platform);
            bool hasFlags = c.GetProperty("requires").EnumerateArray().All(f => S_csharpFlags.Contains(f.GetString()));
            if (onPlatform && hasFlags)
            {
                data.Add(c.GetProperty("id").GetString()!);
            }
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Case_MatchesTheContract(string id)
    {
        JsonElement c = Root.GetProperty("cases").EnumerateArray().Single(x => x.GetProperty("id").GetString() == id);
        if (c.GetProperty("skip_as_root").GetBoolean() && Environment.UserName == "root")
        {
            Assert.Skip("permission bits do not stop root");
        }

        using var dir = new CaseRoot();
        Setup(c, dir.Path);

        CaseRun run = Run(c, dir.Path);
        JsonElement expect = c.GetProperty("expect");
        string label = $"{id}: exit {run.Exit}, stderr:\n{Encoding.UTF8.GetString(run.Stderr)}";

        Assert.True(expect.GetProperty("exit_code").GetInt32() == run.Exit, label);
        AssertStderr(expect, run.Stderr, c, label);
        AssertStdout(expect.GetProperty("stdout").GetString()!, c, run.Stdout, label);
        if (expect.GetProperty("stderr_contains_wav").GetBoolean())
        {
            Assert.True(ContainsWav(run.Stderr, SampleRate(c)), $"no WAV on stderr. {label}");
        }

        foreach (JsonElement f in expect.GetProperty("files").EnumerateArray())
        {
            AssertFile(f, c, dir.Path, run.Fifo, label);
        }
    }

    /// <summary>The fixture's std device names, read as the CLI reads them on this platform.</summary>
    [Fact]
    public void PathClassification_MatchesTheFixture()
    {
        foreach (JsonElement row in Root.GetProperty("path_classification").EnumerateArray())
        {
            string path = row.GetProperty("path").GetString()!;
            string want = row.GetProperty(Platform).GetString()!;
            string got = Program.ClassifyOutputPath(path) switch
            {
                StdStream.Stdout => "stdout",
                StdStream.Stderr => "stderr",
                _ => "regular",
            };
            Assert.True(want == got, $"{path}: {got}, expected {want}");
        }
    }

    // ------------------------------------------------------------------
    // Setup
    // ------------------------------------------------------------------
    private static void Setup(JsonElement c, string root)
    {
        foreach (JsonElement op in c.GetProperty("setup").EnumerateArray())
        {
            string path = Path.Join(root, op.GetProperty("path").GetString()!);
            switch (op.GetProperty("op").GetString())
            {
                case "file":
                    File.WriteAllBytes(path, SetupBytes(op));
                    SetMode(op, path);
                    break;
                case "dir":
                    Directory.CreateDirectory(path);
                    SetMode(op, path);
                    break;
                case "symlink":
                    File.CreateSymbolicLink(path, op.GetProperty("target").GetString()!);
                    break;
                case "hardlink":
                    Tool("ln", Path.Join(root, op.GetProperty("target").GetString()!), path);
                    break;
                case "fifo":
                    Tool("mkfifo", path);
                    break;
                default:
                    throw new InvalidOperationException($"unknown setup op {op.GetProperty("op").GetString()}");
            }
        }
    }

    private static byte[] SetupBytes(JsonElement op)
    {
        byte[] content = Encoding.UTF8.GetBytes(op.GetProperty("content").GetString()!);
        int size = op.TryGetProperty("size", out JsonElement s) ? s.GetInt32() : 0;
        return [.. content, .. Enumerable.Repeat((byte)'x', size)];
    }

    private static void SetMode(JsonElement op, string path)
    {
        if (!OperatingSystem.IsWindows() && op.TryGetProperty("mode", out JsonElement m))
        {
            File.SetUnixFileMode(path, (UnixFileMode)Convert.ToInt32(m.GetString(), 8));
        }
    }

    private static void Tool(string name, params string[] args)
    {
        var psi = new ProcessStartInfo(name) { UseShellExecute = false };
        foreach (string a in args)
        {
            psi.ArgumentList.Add(a);
        }

        using Process p = Process.Start(psi)!;
        p.WaitForExit();
        Assert.True(p.ExitCode == 0, $"{name} failed");
    }

    // ------------------------------------------------------------------
    // Running the CLI
    // ------------------------------------------------------------------
    private sealed record CaseRun(int Exit, byte[] Stdout, byte[] Stderr, byte[]? Fifo);

    private CaseRun Run(JsonElement c, string root)
    {
        string model = _models.Model(c.GetProperty("model").GetString()!);
        var args = new List<string> { "--model", model, "--config", model + ".json" };
        string? stdinLine = null;
        if (c.GetProperty("input").GetString() == "jsonl")
        {
            args.Add("--json-input");
            stdinLine = Root.GetProperty("input").GetProperty("jsonl").GetString();
        }
        else
        {
            args.AddRange(["--text", Root.GetProperty("input").GetProperty("text").GetString()!,
                "--language", Root.GetProperty("input").GetProperty("language").GetString()!]);
        }

        foreach (JsonProperty a in c.GetProperty("args").EnumerateObject())
        {
            args.Add(S_flags[a.Name]);
            args.Add(a.Value.GetString()!);
        }

        string dotnet = Environment.GetEnvironmentVariable("DOTNET_HOST_PATH") is { Length: > 0 } host ? host : "dotnet";
        string[] cli = [dotnet, "exec", Path.Join(AppContext.BaseDirectory, "PiperPlus.Cli.dll"), .. args];

        JsonElement stdout = c.GetProperty("stdout");
        string kind = stdout.GetProperty("kind").GetString()!;
        string? prefix = stdout.TryGetProperty("prefix", out JsonElement p) ? p.GetString() : null;
        string? umask = c.GetProperty("umask").GetString();
        string stdoutFile = Path.Join(Path.GetDirectoryName(root)!, Path.GetFileName(root) + ".stdout");

        ProcessStartInfo psi;
        if (kind is "file" or "append")
        {
            psi = RedirectingStdout(cli, kind, prefix!, stdoutFile, umask);
        }
        else if (kind == "socket")
        {
            psi = OnSocket(cli);
        }
        else if (umask is not null && !OperatingSystem.IsWindows())
        {
            psi = Posix($"umask {umask}; exec \"$@\"", cli);
        }
        else
        {
            psi = new ProcessStartInfo(cli[0]);
            foreach (string a in cli[1..])
            {
                psi.ArgumentList.Add(a);
            }
        }

        psi.WorkingDirectory = root;
        psi.UseShellExecute = false;
        psi.RedirectStandardInput = true;
        psi.RedirectStandardOutput = true;
        psi.RedirectStandardError = true;
        foreach (JsonProperty e in Root.GetProperty("env").EnumerateObject())
        {
            psi.Environment[e.Name] = e.Value.GetString();
        }

        // A named pipe at the output path is read from before the CLI starts.
        string? fifo = c.GetProperty("setup").EnumerateArray()
            .Where(op => op.GetProperty("op").GetString() == "fifo")
            .Select(op => Path.Join(root, op.GetProperty("path").GetString()!))
            .FirstOrDefault();
        Task<byte[]>? fifoRead = fifo is null ? null : Task.Run(() =>
        {
            using var fs = new FileStream(fifo, FileMode.Open, FileAccess.Read);
            using var ms = new MemoryStream();
            fs.CopyTo(ms);
            return ms.ToArray();
        });

        using Process proc = Process.Start(psi)!;
        using var stderr = new MemoryStream();
        Task errCopy = proc.StandardError.BaseStream.CopyToAsync(stderr);
        using var stdoutBytes = new MemoryStream();
        Task outCopy;
        if (kind == "closed")
        {
            // The reader went away: every write to fd 1 fails with EPIPE.
            proc.StandardOutput.Close();
            outCopy = Task.CompletedTask;
        }
        else
        {
            outCopy = proc.StandardOutput.BaseStream.CopyToAsync(stdoutBytes);
        }

        try
        {
            if (stdinLine is not null)
            {
                proc.StandardInput.WriteLine(stdinLine);
            }

            proc.StandardInput.Close();
        }
        catch (IOException)
        {
            // The CLI exited before reading stdin.
        }

        if (!proc.WaitForExit(TimeSpan.FromMinutes(2)))
        {
            proc.Kill(entireProcessTree: true);
            proc.WaitForExit();
            throw new TimeoutException("CLI did not exit within 2 minutes");
        }

        Task.WaitAll(errCopy, outCopy);

        byte[]? fifoBytes = null;
        if (fifoRead is not null)
        {
            if (!fifoRead.Wait(TimeSpan.FromSeconds(2)))
            {
                // The CLI never opened it: open the write end so the reader sees EOF.
                using (new FileStream(fifo!, FileMode.Open, FileAccess.Write))
                {
                }
            }

            fifoBytes = fifoRead.Result;
        }

        byte[] outBytes = kind is "file" or "append" ? File.ReadAllBytes(stdoutFile) : stdoutBytes.ToArray();
        if (File.Exists(stdoutFile))
        {
            File.Delete(stdoutFile);
        }

        return new CaseRun(proc.ExitCode, outBytes, stderr.ToArray(), fifoBytes);
    }

    /// <summary>
    /// fd 1 is a regular file holding <paramref name="prefix"/>: opened
    /// write-only and positioned at its end (<c>file</c>), or opened with
    /// O_APPEND (<c>append</c>).
    /// </summary>
    private static ProcessStartInfo RedirectingStdout(string[] cli, string kind, string prefix, string file, string? umask)
    {
        if (OperatingSystem.IsWindows())
        {
            Assert.Equal("append", kind);
            File.WriteAllText(file, prefix);
            static string Quote(string s) => "\"" + s + "\"";
            return new ProcessStartInfo("cmd.exe")
            {
                Arguments = "/d /s /c \"" + string.Join(" ", cli.Select(Quote)) + " >> " + Quote(file) + "\"",
            };
        }

        string mask = umask is null ? string.Empty : $"umask {umask}; ";
        ProcessStartInfo psi;
        if (kind == "append")
        {
            File.WriteAllText(file, prefix);
            psi = Posix(mask + "exec \"$@\" >>\"$PIPER_TEST_STDOUT\"", cli);
        }
        else
        {
            // The shell opens the file with > and writes the prefix through
            // the same open file, so the CLI inherits fd 1 at its end.
            psi = Posix(mask + "exec >\"$PIPER_TEST_STDOUT\"; printf '%s' \"$PIPER_TEST_PREFIX\"; exec \"$@\"", cli);
            psi.Environment["PIPER_TEST_PREFIX"] = prefix;
        }

        psi.Environment["PIPER_TEST_STDOUT"] = file;
        return psi;
    }

    /// <summary>fd 1 is one end of a Unix socketpair; the helper relays the other end to its stdout.</summary>
    private static ProcessStartInfo OnSocket(string[] cli)
    {
        if (!CommandExists("python3"))
        {
            Assert.Skip("python3 is needed to give the CLI a socket as fd 1");
        }

        const string helper =
            "import socket,subprocess,sys\n" +
            "a,b=socket.socketpair()\n" +
            "p=subprocess.Popen(sys.argv[1:],stdout=a)\n" +
            "a.close()\n" +
            "data=bytearray()\n" +
            "while True:\n" +
            "    d=b.recv(65536)\n" +
            "    if not d: break\n" +
            "    data+=d\n" +
            "rc=p.wait()\n" +
            "sys.stdout.buffer.write(bytes(data))\n" +
            "sys.exit(rc)\n";
        var psi = new ProcessStartInfo("python3");
        psi.ArgumentList.Add("-I");
        psi.ArgumentList.Add("-c");
        psi.ArgumentList.Add(helper);
        foreach (string a in cli)
        {
            psi.ArgumentList.Add(a);
        }

        return psi;
    }

    private static ProcessStartInfo Posix(string script, string[] cli)
    {
        var psi = new ProcessStartInfo("/bin/sh");
        psi.ArgumentList.Add("-c");
        psi.ArgumentList.Add(script);
        psi.ArgumentList.Add("sh");
        foreach (string a in cli)
        {
            psi.ArgumentList.Add(a);
        }

        return psi;
    }

    private static bool CommandExists(string name) =>
        (Environment.GetEnvironmentVariable("PATH") ?? string.Empty)
            .Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries)
            .Any(d => File.Exists(Path.Join(d, name)));

    // ------------------------------------------------------------------
    // Checks
    // ------------------------------------------------------------------
    private static void AssertStderr(JsonElement expect, byte[] stderrBytes, JsonElement c, string label)
    {
        var ansi = new Regex(Root.GetProperty("ansi_escape_regex").GetString()!);
        string[] lines = Encoding.UTF8.GetString(stderrBytes).Split('\n')
            .Select(l => ansi.Replace(l.TrimEnd('\r'), string.Empty))
            .ToArray();
        foreach (string pattern in Root.GetProperty("forbidden_stderr").EnumerateArray().Select(p => p.GetString()!))
        {
            var re = new Regex(pattern);
            Assert.False(lines.Any(re.IsMatch), $"stderr has a line matching {pattern}. {label}");
        }

        var errorLine = new Regex(Root.GetProperty("error_line").GetProperty("regex").GetString()!);
        Match[] matches = lines.Select(l => errorLine.Match(l)).Where(m => m.Success).ToArray();
        JsonElement error = expect.GetProperty("error");
        if (error.ValueKind == JsonValueKind.Null)
        {
            Assert.True(matches.Length == 0, $"an error line on a run with none expected. {label}");
            return;
        }

        Assert.True(matches.Length == 1, $"{matches.Length} error lines, expected 1. {label}");
        Match m = matches[0];
        string subsystem = error.GetProperty("subsystem").GetString()!;
        Assert.True(subsystem == m.Groups[1].Value, $"subsystem {m.Groups[1].Value}, expected {subsystem}. {label}");
        Assert.True(error.GetProperty("code").GetString() == m.Groups[2].Value, $"code {m.Groups[2].Value}. {label}");
        if (subsystem != "inference")
        {
            string path = c.GetProperty("args").GetProperty(subsystem).GetString()!;
            string inParens = m.Groups[3].Value;
            Assert.True(
                inParens == path || inParens.StartsWith(path + ": ", StringComparison.Ordinal),
                $"the line names \"{inParens}\", expected the path {path}. {label}");
        }
    }

    private static void AssertStdout(string expect, JsonElement c, byte[] stdout, string label)
    {
        int rate = SampleRate(c);
        switch (expect)
        {
            case "any":
                break;
            case "empty":
                Assert.True(stdout.Length == 0, $"stdout holds {stdout.Length} bytes. {label}");
                break;
            case "wav":
                Assert.True(IsWav(stdout, rate), $"stdout is not one complete WAV ({stdout.Length} bytes). {label}");
                break;
            case "prefix-then-wav":
                byte[] prefix = Encoding.UTF8.GetBytes(c.GetProperty("stdout").GetProperty("prefix").GetString()!);
                Assert.True(stdout.AsSpan().StartsWith(prefix), $"the prefix of stdout was lost. {label}");
                Assert.True(IsWav(stdout[prefix.Length..], rate), $"stdout after the prefix is not one complete WAV. {label}");
                break;
            case "timing":
                Assert.True(stdout.Length > 0 && !LooksLikeWav(stdout), $"stdout is not a timing. {label}");
                break;
            default:
                throw new InvalidOperationException($"unknown stdout expectation {expect}");
        }
    }

    private static void AssertFile(JsonElement f, JsonElement c, string root, byte[]? fifo, string label)
    {
        string rel = f.GetProperty("path").GetString()!;
        string path = rel.StartsWith('/') && OperatingSystem.IsWindows()
            ? Path.Join(Path.GetPathRoot(root), rel)
            : Path.Join(root, rel);
        int rate = SampleRate(c);
        string where = $"{rel}: ";
        switch (f.GetProperty("expect").GetString())
        {
            case "wav":
                Assert.True(File.Exists(path) && IsWav(File.ReadAllBytes(path), rate), $"{where}not a complete WAV. {label}");
                break;
            case "unchanged":
                JsonElement op = c.GetProperty("setup").EnumerateArray().Single(o => o.GetProperty("path").GetString() == rel);
                Assert.True(File.Exists(path) && File.ReadAllBytes(path).SequenceEqual(SetupBytes(op)), $"{where}changed. {label}");
                break;
            case "absent":
                Assert.False(Exists(path), $"{where}exists. {label}");
                break;
            case "timing":
                Assert.True(File.Exists(path), $"{where}no timing file. {label}");
                byte[] timing = File.ReadAllBytes(path);
                Assert.True(timing.Length > 0 && !LooksLikeWav(timing), $"{where}not a timing. {label}");
                break;
            case "directory":
                Assert.True(Directory.Exists(path), $"{where}not a directory. {label}");
                break;
            case "dir-with-one-wav":
                Assert.True(Directory.Exists(path), $"{where}not a directory. {label}");
                string[] entries = Directory.GetFileSystemEntries(path);
                bool oneWav = entries.Length == 1 && File.Exists(entries[0]) && IsWav(File.ReadAllBytes(entries[0]), rate);
                Assert.True(
                    oneWav,
                    $"{where}holds [{string.Join(", ", entries.Select(Path.GetFileName))}], expected one WAV. {label}");
                break;
            case "fifo-wav":
                Assert.True(fifo is not null && IsWav(fifo, rate), $"{where}the named pipe did not get one complete WAV. {label}");
                break;
            default:
                throw new InvalidOperationException($"unknown file expectation {f.GetProperty("expect").GetString()}");
        }

        if (f.TryGetProperty("mode", out JsonElement mode) && !OperatingSystem.IsWindows())
        {
            int want = Convert.ToInt32(mode.GetString(), 8);
            int got = (int)File.GetUnixFileMode(path) & 0x1FF;
            Assert.True(want == got, $"{where}mode {Convert.ToString(got, 8)}, expected {mode.GetString()}. {label}");
        }

        if (f.TryGetProperty("symlink_to", out JsonElement target))
        {
            Assert.True(new FileInfo(path).LinkTarget == target.GetString(), $"{where}is no longer a link to {target.GetString()}. {label}");
        }

        if (f.TryGetProperty("same_file_as", out JsonElement other))
        {
            // A hard link kept: a byte added through one name shows through
            // the other. The byte is taken off again for the next checks.
            string otherPath = Path.Join(root, other.GetString()!);
            long before = new FileInfo(otherPath).Length;
            long own = new FileInfo(path).Length;
            using (var fs = new FileStream(path, FileMode.Append, FileAccess.Write))
            {
                fs.WriteByte(0);
            }

            long after = new FileInfo(otherPath).Length;
            using (var fs = new FileStream(path, FileMode.Open, FileAccess.Write))
            {
                fs.SetLength(own);
            }

            Assert.True(after == before + 1, $"{where}is no longer the same file as {other.GetString()}. {label}");
        }
    }

    private static bool Exists(string path)
    {
        var info = new FileInfo(path);
        return info.Exists || Directory.Exists(path) || info.LinkTarget is not null;
    }

    private static int SampleRate(JsonElement c)
    {
        string config = Root.GetProperty("models").GetProperty(c.GetProperty("model").GetString()!).GetProperty("config").GetString()!;
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(CliRunner.RepoPath(config)));
        return doc.RootElement.GetProperty("audio").GetProperty("sample_rate").GetInt32();
    }

    private static bool LooksLikeWav(byte[] b) =>
        b.Length >= 12 && b.AsSpan(0, 4).SequenceEqual("RIFF"u8) && b.AsSpan(8, 4).SequenceEqual("WAVE"u8);

    /// <summary>
    /// One complete WAV and nothing else: RIFF/WAVE, RIFF size + 8 = length,
    /// PCM 16-bit mono at <paramref name="rate"/>, a data chunk that is not empty.
    /// </summary>
    private static bool IsWav(ReadOnlySpan<byte> b, int rate)
    {
        if (b.Length < 12 || !b[..4].SequenceEqual("RIFF"u8) || !b.Slice(8, 4).SequenceEqual("WAVE"u8))
        {
            return false;
        }

        if (BitConverter.ToUInt32(b.Slice(4, 4)) + 8L != b.Length)
        {
            return false;
        }

        bool fmtOk = false;
        bool dataOk = false;
        int pos = 12;
        while (pos + 8 <= b.Length)
        {
            ReadOnlySpan<byte> id = b.Slice(pos, 4);
            long size = BitConverter.ToUInt32(b.Slice(pos + 4, 4));
            if (pos + 8 + size > b.Length)
            {
                return false;
            }

            ReadOnlySpan<byte> body = b.Slice(pos + 8, (int)size);
            if (id.SequenceEqual("fmt "u8) && size >= 16)
            {
                fmtOk = BitConverter.ToUInt16(body[..2]) == 1
                    && BitConverter.ToUInt16(body.Slice(2, 2)) == 1
                    && BitConverter.ToInt32(body.Slice(4, 4)) == rate
                    && BitConverter.ToUInt16(body.Slice(14, 2)) == 16;
            }
            else if (id.SequenceEqual("data"u8))
            {
                dataOk = size > 0;
            }

            pos += 8 + (int)size + (int)(size & 1);
        }

        return fmtOk && dataOk;
    }

    /// <summary>Some run of <paramref name="b"/> is one complete WAV.</summary>
    private static bool ContainsWav(byte[] b, int rate)
    {
        for (int i = b.AsSpan().IndexOf("RIFF"u8); i >= 0 && i + 8 <= b.Length;)
        {
            long length = BitConverter.ToUInt32(b, i + 4) + 8L;
            if (i + length <= b.Length && IsWav(b.AsSpan(i, (int)length), rate))
            {
                return true;
            }

            int next = b.AsSpan(i + 1).IndexOf("RIFF"u8);
            i = next < 0 ? -1 : i + 1 + next;
        }

        return false;
    }

    /// <summary>A fresh case root, the CLI's working directory; made writable again before it is removed.</summary>
    private sealed class CaseRoot : IDisposable
    {
        internal CaseRoot()
        {
            Path = System.IO.Path.Join(System.IO.Path.GetTempPath(), "piper-output-file-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(Path);
        }

        internal string Path { get; }

        public void Dispose()
        {
            if (!OperatingSystem.IsWindows())
            {
                IEnumerable<string> realDirectories = Directory
                    .GetDirectories(Path, "*", SearchOption.AllDirectories)
                    .Where(d => new DirectoryInfo(d).LinkTarget is null);
                foreach (string d in realDirectories)
                {
                    File.SetUnixFileMode(d, (UnixFileMode)Convert.ToInt32("755", 8));
                }
            }

            Directory.Delete(Path, recursive: true);
        }
    }
}
