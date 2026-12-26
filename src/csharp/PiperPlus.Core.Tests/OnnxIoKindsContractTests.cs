// The ONNX feed rule (docs/spec/onnx-io-signature.toml [runtime_feed]):
// feed exactly the inputs the graph declares, with the declared dtype and
// width, and read the audio output by name, checking that it is float32.
//
//   sid                     declared -> speaker id or 0 (also with an embedding)
//   lid                     declared -> language id or 0
//   speaker_embedding       declared -> embedding, else zeros of the graph width
//   speaker_embedding_mask  declared -> 1 with an embedding, 0 for the fallback
//   audio output            float32, else "piper-plus: output: wrong-dtype"
//
// Cases: tests/fixtures/onnx_io_kinds/cases.json (one small ONNX + config per
// model kind, built from export_onnx.py by build_fixtures.py). Every case
// goes through the production entry points: SessionFactory.Create +
// SessionFactory.Warmup, then the public PiperSession synthesis methods.

using System.Text.Json;
using Microsoft.Extensions.Logging;
using Microsoft.ML.OnnxRuntime;
using PiperPlus.Core.Config;
using PiperPlus.Core.Inference;

namespace PiperPlus.Core.Tests;

// Warmup and SessionFactory.Create read PIPER_PLUS_* environment variables
// that other tests in this collection set.
[Collection("EnvVars")]
public sealed class OnnxIoKindsContractTests
{
    internal const string FixtureRelativePath = "tests/fixtures/onnx_io_kinds/cases.json";
    internal const string WrongDtypePrefix = "piper-plus: output: wrong-dtype";
    internal const string WrongDimPrefix = "piper-plus: speaker_embedding: wrong-dim";

    private static readonly Lazy<JsonDocument> S_fixture = new(
        () => JsonDocument.Parse(File.ReadAllText(RepoFile(FixtureRelativePath))));

    public static TheoryData<string> AllCases()
    {
        var data = new TheoryData<string>();
        foreach (JsonElement c in S_fixture.Value.RootElement.GetProperty("cases").EnumerateArray())
        {
            data.Add(c.GetProperty("name").GetString()!);
        }

        return data;
    }

    public static TheoryData<string> AudioCases() => CasesWhere(c => c.GetProperty("expect").GetString() == "audio");

    public static TheoryData<string> EmbeddingCases() => CasesWhere(c => c.TryGetProperty("speaker_embedding_dim", out JsonElement d)
        && d.ValueKind == JsonValueKind.Number);

    [Fact]
    public void Fixture_CoversTheKindsTheRuleNames()
    {
        var names = AllCases().Select(row => (string)row.Data).ToHashSet(StringComparer.Ordinal);
        Assert.Contains("zero-shot-multilingual-prosody", names);
        Assert.Contains("multilingual-prosody", names);
        Assert.Contains("v1.12-voice-cloning-multilingual-prosody", names);
        Assert.Contains("fixture-426-sid-mask", names);
        Assert.Contains("legacy-upstream-multispeaker", names);
        Assert.Contains("fp16-output", names);
    }

    /// <summary>
    /// Warmup builds its own feed from the graph; a missing or extra input
    /// makes ORT throw, which Warmup only logs. The log must say it completed,
    /// or, for the FP16 output, that it failed with the wrong-dtype error
    /// (never a silent pass or a crash).
    /// </summary>
    [Theory]
    [MemberData(nameof(AllCases))]
    public void Warmup_FeedsWhatTheGraphDeclares(string name)
    {
        using var model = Load(name, out JsonElement c, out string dir);
        try
        {
            var log = new RecordingLogger();
            SessionFactory.Warmup(model.Session, runs: 1, logger: log);

            if (c.GetProperty("expect").GetString() == "error")
            {
                Assert.DoesNotContain(log.Entries, e => e.Message.Contains("Warmup completed", StringComparison.Ordinal));
                Assert.Contains(log.Entries, e => e.Level == LogLevel.Warning
                    && e.Message.Contains("Warmup failed", StringComparison.Ordinal)
                    && e.Message.Contains(WrongDtypePrefix, StringComparison.Ordinal));
                return;
            }

            Assert.DoesNotContain(log.Entries, e => e.Message.Contains("Warmup failed", StringComparison.Ordinal));
            Assert.Contains(log.Entries, e => e.Message.Contains("Warmup completed", StringComparison.Ordinal));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// No embedding: sid / lid are fed whenever declared, the embedding falls
    /// back to zeros of the graph width with mask 0.
    /// </summary>
    [Theory]
    [MemberData(nameof(AudioCases))]
    public async Task PublicApi_NoEmbedding_GivesAudio(string name)
    {
        using var model = Load(name, out JsonElement c, out string dir);
        try
        {
            var session = new PiperSession(model) { SentenceSilenceSeconds = 0 };
            SynthesisInput input = Input(c, embedding: null);

            AssertAudio(session.Synthesize(input));
            Assert.NotEmpty(session.SynthesizeToFloat(input));
            AssertAudio(session.SynthesizeWithDurations(input).Audio);

            var chunks = new List<SentenceAudio>();
            await foreach (SentenceAudio chunk in session.SynthesizeStreamAsync("One.", _ => input, TestContext.Current.CancellationToken))
            {
                chunks.Add(chunk);
            }

            AssertAudio(Assert.Single(chunks).Audio);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// With an embedding of the graph width: sid is still fed when declared
    /// (fixture-426-sid-mask requires it), and the mask is 1.
    /// </summary>
    [Theory]
    [MemberData(nameof(EmbeddingCases))]
    public void PublicApi_WithEmbedding_FeedsSidLidAndMask(string name)
    {
        using var model = Load(name, out JsonElement c, out string dir);
        try
        {
            int dim = c.GetProperty("speaker_embedding_dim").GetInt32();
            float[] embedding = Enumerable.Repeat(1f / MathF.Sqrt(dim), dim).ToArray();
            var session = new PiperSession(model) { SentenceSilenceSeconds = 0 };
            SynthesisInput input = Input(c, embedding);

            if (c.GetProperty("expect").GetString() == "error")
            {
                AssertWrongDtype(() => session.Synthesize(input));
                return;
            }

            AssertAudio(session.Synthesize(input));
            AssertAudio(session.SynthesizeWithDurations(input).Audio);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// An embedding of another width than the one the graph declares is
    /// rejected before the run with <c>piper-plus: speaker_embedding: wrong-dim</c>
    /// (docs/spec/inference-input-contract.toml [speaker_embedding.error_codes]),
    /// on every public synthesis method.
    /// </summary>
    [Theory]
    [MemberData(nameof(EmbeddingCases))]
    public async Task PublicApi_EmbeddingOfAnotherWidth_IsWrongDim(string name)
    {
        using var model = Load(name, out JsonElement c, out string dir);
        try
        {
            int dim = c.GetProperty("speaker_embedding_dim").GetInt32();
            int other = dim == 192 ? 256 : 192;
            var session = new PiperSession(model);
            SynthesisInput input = Input(c, Enumerable.Repeat(1f / MathF.Sqrt(other), other).ToArray());

            AssertWrongDim(() => session.Synthesize(input), other, dim);
            AssertWrongDim(() => session.SynthesizeToFloat(input), other, dim);
            AssertWrongDim(() => session.SynthesizeWithDurations(input), other, dim);

            ArgumentException ex = await Assert.ThrowsAsync<ArgumentException>(async () =>
            {
                await foreach (SentenceAudio _ in session.SynthesizeStreamAsync(
                    "One.", _ => input, TestContext.Current.CancellationToken))
                {
                }
            });
            Assert.StartsWith(WrongDimPrefix, ex.Message, StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// An audio output that is not float32 is an error with the contract
    /// prefix on every public synthesis method, never misread bytes.
    /// </summary>
    [Fact]
    public async Task PublicApi_Float16Output_IsWrongDtype()
    {
        using var model = Load("fp16-output", out JsonElement c, out string dir);
        try
        {
            Assert.Equal("error", c.GetProperty("expect").GetString());
            var session = new PiperSession(model);
            SynthesisInput input = Input(c, embedding: null);

            AssertWrongDtype(() => session.Synthesize(input));
            AssertWrongDtype(() => session.SynthesizeToFloat(input));
            AssertWrongDtype(() => session.SynthesizeWithDurations(input));

            Exception ex = await Assert.ThrowsAnyAsync<Exception>(async () =>
            {
                await foreach (SentenceAudio _ in session.SynthesizeStreamAsync("One.", _ => input, TestContext.Current.CancellationToken))
                {
                }
            });
            Assert.StartsWith(WrongDtypePrefix, ex.Message, StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    // ------------------------------------------------------------------
    // Helpers
    // ------------------------------------------------------------------
    private static TheoryData<string> CasesWhere(Func<JsonElement, bool> predicate)
    {
        var data = new TheoryData<string>();
        foreach (JsonElement c in S_fixture.Value.RootElement.GetProperty("cases").EnumerateArray())
        {
            if (predicate(c))
            {
                data.Add(c.GetProperty("name").GetString()!);
            }
        }

        return data;
    }

    private static string RepoFile(string relative) =>
        Path.Join([TextSanitizerContractTests.RepoRoot(), .. relative.Split('/')]);

    private static JsonElement Case(string name) =>
        S_fixture.Value.RootElement.GetProperty("cases").EnumerateArray()
            .Single(c => c.GetProperty("name").GetString() == name);

    /// <summary>
    /// Copies the case's model and config into a fresh directory (so the
    /// optimized-model cache SessionFactory.Create writes stays out of the
    /// fixture directory) and loads them through SessionFactory.Create.
    /// </summary>
    private static PiperModel Load(string name, out JsonElement c, out string dir)
    {
        c = Case(name);
        dir = Path.Join(Path.GetTempPath(), "piper-onnx-io-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        string modelPath = Path.Join(dir, "model.onnx");
        string configPath = Path.Join(dir, "model.onnx.json");
        File.Copy(RepoFile(c.GetProperty("model").GetString()!), modelPath);
        File.Copy(RepoFile(c.GetProperty("config").GetString()!), configPath);

        InferenceSession session = SessionFactory.Create(modelPath);
        return new PiperModel(session, PiperConfig.LoadFromFile(configPath));
    }

    private static SynthesisInput Input(JsonElement c, float[]? embedding)
    {
        long[] ids = S_fixture.Value.RootElement.GetProperty("phoneme_ids").EnumerateArray()
            .Select(v => v.GetInt64()).ToArray();
        int languageId = c.TryGetProperty("language_id", out JsonElement l) && l.ValueKind == JsonValueKind.Number
            ? l.GetInt32()
            : 0;
        return new SynthesisInput(ids, LanguageId: languageId, SpeakerEmbedding: embedding);
    }

    private static void AssertAudio(short[] audio)
    {
        Assert.NotEmpty(audio);
    }

    private static void AssertWrongDtype(Action act)
    {
        Exception ex = Assert.ThrowsAny<Exception>(act);
        Assert.StartsWith(WrongDtypePrefix, ex.Message, StringComparison.Ordinal);
    }

    private static void AssertWrongDim(Action act, int got, int expected)
    {
        ArgumentException ex = Assert.Throws<ArgumentException>(act);
        Assert.StartsWith(WrongDimPrefix, ex.Message, StringComparison.Ordinal);
        Assert.Contains($"got {got} values", ex.Message, StringComparison.Ordinal);
        Assert.Contains($"takes {expected}", ex.Message, StringComparison.Ordinal);
    }

    private sealed class RecordingLogger : ILogger
    {
        public List<(LogLevel Level, string Message)> Entries { get; } = [];

        public IDisposable? BeginScope<TState>(TState state)
            where TState : notnull => null;

        public bool IsEnabled(LogLevel logLevel) => true;

        public void Log<TState>(
            LogLevel logLevel,
            EventId eventId,
            TState state,
            Exception? exception,
            Func<TState, Exception?, string> formatter)
        {
            lock (Entries)
            {
                Entries.Add((logLevel, formatter(state, exception)));
            }
        }
    }
}
