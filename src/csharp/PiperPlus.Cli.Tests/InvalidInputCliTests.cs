using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;
using Xunit;
using static PiperPlus.Cli.Tests.OnnxIoKindsCliTests;

namespace PiperPlus.Cli.Tests;

/// <summary>
/// Invalid inference input through the built CLI
/// (<c>docs/spec/onnx-io-signature.toml</c> <c>[runtime_feed.jsonl_ids]</c> /
/// <c>[runtime_feed.jsonl_speaker_embedding]</c> / <c>[runtime_feed.cli]</c>,
/// <c>docs/spec/inference-input-contract.toml</c> <c>[speaker_id]</c> /
/// <c>[phoneme_ids.jsonl]</c> / <c>[jsonl]</c> / <c>[config_file]</c>,
/// <c>docs/spec/cli-flag-contract.toml</c> <c>[speaker_resolution]</c>):
/// every CLI case of <c>tests/fixtures/onnx_io_kinds/invalid_input_cases.json</c>
/// whose <c>applies_to</c> names <c>csharp</c>, run as the fixture describes
/// it and compared with its <c>expect</c>, which the generator took from the
/// training-side <c>python -m piper_train.infer_onnx</c>.
/// <para>
/// An error case: exit 1, exactly one stderr line that starts with
/// <c>piper-plus: </c> and with the case's <c>line_prefix</c>, no
/// <c>[ERR]</c> line, no stack trace, no run of the model when the case says
/// <c>inference: false</c> (no <c>[DBG] ONNX feed:</c> line), no file in the
/// output directory, the physical stdin line in <c>[JSONL line N]</c> when
/// the case gives <c>jsonl_line</c>, and with <c>--quiet</c> the error line
/// as the whole stderr when the case gives <c>quiet_stderr_lines</c>. A
/// success case: exit 0, one WAV, the case's <c>feed</c>.
/// </para>
/// <para>
/// The CLI stops at the first bad line, so each case is its own run. The runs
/// are started together the first time a row needs one, a few at a time
/// (<see cref="S_runs"/>), and each row waits for its own: the class costs
/// about the slowest batch, not the sum of the runs. The runs pass
/// <c>--no-warmup</c> (the warmup is <see cref="OnnxIoKindsCliTests"/>'s).
/// </para>
/// </summary>
public sealed class InvalidInputCliTests
{
    internal const string Fixture = "tests/fixtures/onnx_io_kinds/invalid_input_cases.json";
    private const string Runtime = "csharp";

    /// <summary>
    /// Config cases that also run with <c>--quiet</c>: the wrong-dtype and
    /// out-of-range lines are printed whatever the log level.
    /// </summary>
    private static readonly string[] S_quietConfigCases = ["config-num-speakers-string", "config-sample-rate-zero"];

    /// <summary>The bytes the fixture's <c>model_file: not-onnx</c> names (the generator's NOT_ONNX).</summary>
    private const string NotOnnx = "this file is not an ONNX model\n";

    internal static readonly Lazy<JsonDocument> S_invalid = new(
        () => JsonDocument.Parse(File.ReadAllText(CliRunner.RepoPath(Fixture))));

    /// <summary>The run of every case, started together on first use.</summary>
    private static readonly Lazy<Dictionary<string, Task<CaseRun>>> S_runs = new(StartAll);

    // A few runs at a time: each is a dotnet process that loads a model. A
    // static field and not a local, as the runs outlive StartAll.
    private static readonly SemaphoreSlim S_gate = new(Math.Clamp(Environment.ProcessorCount, 2, 6));

    /// <summary>The ids of the CLI cases whose <c>applies_to</c> names <c>csharp</c>.</summary>
    public static TheoryData<string> CsharpCases() =>
        new(S_invalid.Value.RootElement.GetProperty("cases").EnumerateArray()
            .Where(AppliesToCsharp)
            .Select(c => c.GetProperty("id").GetString()!));

    /// <summary>
    /// The fixture still has the cases this class was written for: a case
    /// that drops csharp from <c>applies_to</c> must be a decision, not a
    /// silent loss of coverage.
    /// </summary>
    [Fact]
    public void Fixture_NamesCsharpForTheSharedCases()
    {
        string[] ids = CsharpCases().Select(r => r.Data).ToArray();
        Assert.True(ids.Length >= 60, $"only {ids.Length} cases name csharp");
        foreach (string id in new[]
        {
            "emb-empty-zero-shot", "emb-string", "emb-non-finite", "emb-empty-with-flag-sid-mask", "emb-line-over-flag",
            "sid-flag-with-embedding", "sid-line-negative", "sid-line-at-num-speakers-zero-shot", "sid-line-single-speaker",
            "sid-flag-negative-text", "lid-line-out-of-map", "lang-flag-unknown", "config-unreadable", "config-missing-text",
            "model-missing", "speaker-audio-missing", "pid-float-element", "pid-at-num-symbols",
            "jsonl-invalid-json-after-blank-lines", "jsonl-invalid-utf8", "prosody-2p63", "output-missing",
            "config-invalid-json", "config-top-level-null", "config-num-speakers-string", "config-num-symbols-past-int32",
            "config-pid-map-element-string-text", "config-audio-null", "config-ignored-espeak", "config-key-case-differs",
        })
        {
            Assert.Contains(id, ids);
        }
    }

    /// <summary>One case through the CLI, compared with the case's <c>expect</c>.</summary>
    [Theory]
    [MemberData(nameof(CsharpCases))]
    public async Task Case_EndsAsTheCanonicalDoes(string id)
    {
        JsonElement c = InvalidCase(id);
        JsonElement expect = c.GetProperty("expect");
        CaseRun run = await S_runs.Value[id];
        string[] lines = Lines(run.Stderr);
        string label = $"{id}: exit {run.Exit}, stderr:\n{run.Stderr}";

        Assert.DoesNotContain(lines, l => l.StartsWith("[ERR]", StringComparison.Ordinal));
        Assert.DoesNotContain(lines, l => l.TrimStart().StartsWith("at ", StringComparison.Ordinal));
        Assert.DoesNotContain("(Parameter '", run.Stderr, StringComparison.Ordinal);

        if (expect.GetProperty("exit").GetInt32() == 0)
        {
            Assert.True(run.Exit == 0, label);
            Assert.DoesNotContain(lines, l => l.StartsWith(ContractPrefix, StringComparison.Ordinal));
            AssertWav(Path.Join(run.OutDir, "0.wav"), label);
            AssertFeed(expect.GetProperty("feed"), Assert.Single(FeedLines(run.Stderr, warmup: false)), id);
            return;
        }

        Assert.True(run.Exit == expect.GetProperty("exit").GetInt32(), label);
        string[] errors = lines.Where(l => l.StartsWith(ContractPrefix, StringComparison.Ordinal)).ToArray();
        Assert.True(errors.Length == expect.GetProperty("stderr_error_lines").GetInt32(), label);
        string error = errors[0];
        string[] prefixes = AcceptedPrefixes(expect);
        Assert.True(
            prefixes.Any(p => error.StartsWith(p, StringComparison.Ordinal)),
            $"{id}: \"{error}\" does not start with {string.Join(" / ", prefixes)}\n{run.Stderr}");

        if (!expect.GetProperty("inference").GetBoolean())
        {
            Assert.True(FeedLines(run.Stderr, warmup: false).Count == 0, $"{id}: the model ran\n{run.Stderr}");
        }

        if (!expect.GetProperty("output_written").GetBoolean())
        {
            Assert.True(
                Directory.GetFiles(run.OutDir, "*", SearchOption.AllDirectories).Length == 0,
                $"{id}: files written: {string.Join(", ", Directory.GetFiles(run.OutDir))}");
        }

        if (expect.TryGetProperty("jsonl_line", out JsonElement jsonlLine))
        {
            Assert.EndsWith($"[JSONL line {jsonlLine.GetInt32()}]", error, StringComparison.Ordinal);
        }

        if (expect.TryGetProperty("keypath", out _))
        {
            // [config_file.wrong_dtype]: the line ends with the config path the CLI read.
            Assert.Equal($"{expect.GetProperty("line_prefix").GetString()} [{run.ConfigPath}]", error);
        }

        if (expect.TryGetProperty("quiet_stderr_lines", out JsonElement quietLines) || run.QuietStderr is not null)
        {
            Assert.NotNull(run.QuietStderr);
            string[] quiet = Lines(run.QuietStderr!);
            int expectedQuiet = quietLines.ValueKind == JsonValueKind.Number ? quietLines.GetInt32() : 1;
            Assert.True(quiet.Length == expectedQuiet, $"{id} --quiet:\n{run.QuietStderr}");
            Assert.True(
                prefixes.Any(p => quiet[0].StartsWith(p, StringComparison.Ordinal)),
                $"{id} --quiet: \"{quiet[0]}\"");
        }
    }

    // ------------------------------------------------------------------
    // Helpers
    // ------------------------------------------------------------------
    internal static bool AppliesToCsharp(JsonElement c) =>
        c.TryGetProperty("applies_to", out JsonElement a)
        && a.EnumerateArray().Any(r => r.GetString() == Runtime);

    internal static JsonElement InvalidCase(string id) =>
        S_invalid.Value.RootElement.GetProperty("cases").EnumerateArray()
            .Single(c => c.GetProperty("id").GetString() == id);

    /// <summary><c>line_prefix</c>, and the <c>expect_any</c> prefixes when they name csharp.</summary>
    private static string[] AcceptedPrefixes(JsonElement expect)
    {
        var prefixes = new List<string> { expect.GetProperty("line_prefix").GetString()! };
        if (expect.TryGetProperty("expect_any", out JsonElement any)
            && any.GetProperty("runtimes").EnumerateArray().Any(r => r.GetString() == Runtime))
        {
            prefixes.AddRange(any.GetProperty("line_prefixes").EnumerateArray().Select(p => p.GetString()!));
        }

        return [.. prefixes];
    }

    private static Dictionary<string, Task<CaseRun>> StartAll()
    {
        var runs = new Dictionary<string, Task<CaseRun>>(StringComparer.Ordinal);
        foreach (JsonElement c in S_invalid.Value.RootElement.GetProperty("cases").EnumerateArray().Where(AppliesToCsharp))
        {
            JsonElement theCase = c;
            runs[c.GetProperty("id").GetString()!] = Task.Run(async () =>
            {
                await S_gate.WaitAsync();
                try
                {
                    return RunCase(theCase);
                }
                finally
                {
                    S_gate.Release();
                }
            });
        }

        return runs;
    }

    /// <summary>
    /// Runs one case as the fixture's description says: the model and config
    /// (or the variant the case names), the flags spelled for csharp
    /// (<c>flag_names</c>), <c>--json-input</c> on the JSONL text (or the
    /// stdin bytes), or <c>--text</c> with <c>--language</c>; always
    /// <c>--output-dir</c>, <c>--debug</c> and <c>--no-warmup</c>. A case with
    /// <c>quiet_stderr_lines</c> runs once more with <c>--quiet</c> instead of
    /// <c>--debug</c>.
    /// </summary>
    private static CaseRun RunCase(JsonElement c)
    {
        string root = SharedModels.NewDir("invalid-" + c.GetProperty("id").GetString());
        string outDir = Path.Join(root, "out");
        Directory.CreateDirectory(outDir);
        string model = SharedModels.Model(OnnxIoKindsCliTests.Case(c.GetProperty("model").GetString()!));
        string? config = model + ".json";

        if (c.TryGetProperty("config_text", out JsonElement configText))
        {
            config = Path.Join(root, "config.json");
            File.WriteAllText(config, configText.GetString());
        }

        if (c.TryGetProperty("config_drop", out JsonElement drop))
        {
            var node = (JsonObject)JsonNode.Parse(File.ReadAllText(config))!;
            foreach (JsonElement key in drop.EnumerateArray())
            {
                node.Remove(key.GetString()!);
            }

            config = Path.Join(root, "config.json");
            File.WriteAllText(config, node.ToJsonString());
        }

        switch (c.TryGetProperty("model_file", out JsonElement mf) ? mf.GetString() : null)
        {
            case "not-onnx":
                model = Path.Join(root, "model.onnx");
                File.WriteAllBytes(model, Encoding.ASCII.GetBytes(NotOnnx));
                break;
            case "nonexistent":
                model = Path.Join(root, "none", "model.onnx");
                break;
        }

        switch (c.TryGetProperty("config", out JsonElement kind) ? kind.GetString() : null)
        {
            case "directory":
                config = Path.Join(root, "config.json");
                Directory.CreateDirectory(config);
                break;
            case "nonexistent":
                config = Path.Join(root, "none", "config.json");
                break;
            case "absent":
                string modelDir = Path.Join(root, "model");
                Directory.CreateDirectory(modelDir);
                string copied = Path.Join(modelDir, "model.onnx");
                File.Copy(CliRunner.RepoPath($"tests/fixtures/onnx_io_kinds/{c.GetProperty("model").GetString()}.onnx"), copied);
                model = copied;
                config = null;
                break;
        }

        var args = new List<string> { "--model", model };
        if (config is not null)
        {
            args.Add("--config");
            args.Add(config);
        }

        args.AddRange(["--output-dir", outDir, "--no-warmup"]);
        JsonElement flagNames = S_invalid.Value.RootElement.GetProperty("flag_names");
        if (c.TryGetProperty("flags", out JsonElement flags))
        {
            foreach (JsonProperty flag in flags.EnumerateObject())
            {
                string name = flagNames.GetProperty(FlagName(flag.Name)).GetProperty(Runtime).GetString()!;
                args.Add(name);
                args.Add(FlagValue(flag, root, model));
            }
        }

        byte[] stdin = [];
        if (c.GetProperty("entry").GetString() == "text")
        {
            args.AddRange(["--text", c.GetProperty("text").GetString()!, "--language", c.GetProperty("language").GetString()!]);
        }
        else
        {
            args.Add("--json-input");
            stdin = c.TryGetProperty("stdin_hex", out JsonElement hex)
                ? Convert.FromHexString(hex.GetString()!)
                : Encoding.UTF8.GetBytes(c.GetProperty("jsonl_text").GetString()! + "\n");
        }

        (int exit, _, string stderr) = CliRunner.RunWithStdinBytes(stdin, [.. args, "--debug"]);
        string? quietStderr = null;
        if (c.GetProperty("expect").TryGetProperty("quiet_stderr_lines", out _)
            || S_quietConfigCases.Contains(c.GetProperty("id").GetString()))
        {
            string quietOut = Path.Join(root, "quiet-out");
            Directory.CreateDirectory(quietOut);
            string[] quietArgs = [.. args.Select(a => a == outDir ? quietOut : a), "--quiet"];
            (_, _, quietStderr) = CliRunner.RunWithStdinBytes(stdin, quietArgs);
        }

        return new CaseRun(exit, stderr, outDir, quietStderr, config);
    }

    /// <summary>The <c>flag_names</c> key of a <c>flags</c> entry.</summary>
    private static string FlagName(string flag) => flag == "speaker_embedding_file" ? "speaker_embedding" : flag;

    /// <summary>The CLI value of a <c>flags</c> entry; files it names are written under <paramref name="root"/>.</summary>
    private static string FlagValue(JsonProperty flag, string root, string model)
    {
        switch (flag.Name)
        {
            case "speaker":
                return flag.Value.GetRawText();
            case "speaker_embedding_file":
                string emb = Path.Join(root, "embedding.npy");
                float value = (flag.Value.GetString() == "caller" ? 1f : -1f) / MathF.Sqrt(192);
                WriteNpy(emb, Enumerable.Repeat(value, 192).ToArray());
                return emb;
            case "speaker_audio":
                string audio = Path.Join(root, "reference.wav");
                if (flag.Value.GetString() == "file")
                {
                    WriteSilentWav(audio);
                }

                return audio;
            case "speaker_encoder":
                return flag.Value.GetString() == "exists" ? model : Path.Join(root, "campplus.onnx");
            default:
                throw new InvalidOperationException($"flag {flag.Name} has no csharp spelling in this test");
        }
    }

    /// <summary>A 1-D little-endian float32 .npy (version 1.0).</summary>
    private static void WriteNpy(string path, float[] values)
    {
        string header = $"{{'descr': '<f4', 'fortran_order': False, 'shape': ({values.Length},), }}";
        header = header.PadRight(64 - 10 - 1) + "\n";
        using var stream = new MemoryStream();
        stream.Write([0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y', 1, 0, (byte)header.Length, 0]);
        stream.Write(Encoding.ASCII.GetBytes(header));
        foreach (float v in values)
        {
            stream.Write(BitConverter.GetBytes(v));
        }

        File.WriteAllBytes(path, stream.ToArray());
    }

    /// <summary>0.5 s of 16 kHz mono int16 silence.</summary>
    private static void WriteSilentWav(string path)
    {
        const int samples = 8000;
        using var stream = new MemoryStream();
        using (var w = new BinaryWriter(stream, Encoding.ASCII, leaveOpen: true))
        {
            w.Write(Encoding.ASCII.GetBytes("RIFF"));
            w.Write(36 + (samples * 2));
            w.Write(Encoding.ASCII.GetBytes("WAVEfmt "));
            w.Write(16);
            w.Write((short)1);
            w.Write((short)1);
            w.Write(16000);
            w.Write(32000);
            w.Write((short)2);
            w.Write((short)16);
            w.Write(Encoding.ASCII.GetBytes("data"));
            w.Write(samples * 2);
            w.Write(new byte[samples * 2]);
        }

        File.WriteAllBytes(path, stream.ToArray());
    }

    /// <summary>
    /// What one case's run left: exit code, stderr, its output directory, the
    /// <c>--quiet</c> stderr, the <c>--config</c> path it was given.
    /// </summary>
    private sealed record CaseRun(int Exit, string Stderr, string OutDir, string? QuietStderr, string? ConfigPath);
}
