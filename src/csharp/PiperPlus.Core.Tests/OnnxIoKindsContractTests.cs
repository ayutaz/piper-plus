// The ONNX feed rule (docs/spec/onnx-io-signature.toml [runtime_feed]):
// feed exactly the inputs the graph declares, with the declared dtype and
// width, and read the outputs by name.
//
//   sid                     declared -> speaker id or 0 (also with an embedding,
//                           whatever config num_speakers says)
//   lid                     declared -> language id or 0 (also without a
//                           language_id_map in the config, and in the warmup)
//   speaker_embedding       declared -> embedding, else zeros of the width
//                           resolved at load (the graph's axis, else config.json
//                           speaker_embedding_dim, else the load fails with
//                           dim-unknown); another width is
//                           "piper-plus: speaker_embedding: wrong-dim"
//   speaker_embedding_mask  declared -> 1 with an embedding, 0 for the fallback
//   audio output            named "output" (else "piper-plus: output: missing"),
//                           float32 (else "piper-plus: output: wrong-dtype")
//   durations output        not float32 -> treated as absent, warning
//                           "piper-plus: durations: wrong-dtype"
//
// Cases: tests/fixtures/onnx_io_kinds/cases.json (one small ONNX + config per
// model kind, built from export_onnx.py by build_fixtures.py). Every case
// goes through the production entry points: SessionFactory.Create +
// PiperModel.Warmup, then the public PiperSession synthesis methods.
// The values fed are captured at the run (PiperSession.FeedObserver, the
// warmup's feed observer) and compared with the case's expected_feed, which
// build_fixtures.py computed with the training-side reference
// (piper_train.ort_utils.build_conditioning_feed).

using System.Text.Json;
using Microsoft.Extensions.Logging;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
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
    internal const string MissingOutputPrefix = "piper-plus: output: missing";
    internal const string WrongDimPrefix = "piper-plus: speaker_embedding: wrong-dim";
    internal const string DurationsDtypePrefix = "piper-plus: durations: wrong-dtype";

    private static readonly string[] S_conditioningInputs =
        ["sid", "lid", "speaker_embedding", "speaker_embedding_mask"];

    private static readonly Lazy<JsonDocument> S_fixture = new(
        () => JsonDocument.Parse(File.ReadAllText(RepoFile(FixtureRelativePath))));

    public static TheoryData<string> AllCases() => CasesWhere(_ => true);

    /// <summary>The cases whose model loads (every case but <c>expect: load-error</c>).</summary>
    public static TheoryData<string> LoadableCases() => CasesWhere(c => c.GetProperty("expect").GetString() != "load-error");

    public static TheoryData<string> LoadErrorCases() => CasesWhere(c => c.GetProperty("expect").GetString() == "load-error");

    public static TheoryData<string> ErrorCases() => CasesWhere(c => c.GetProperty("expect").GetString() == "error");

    public static TheoryData<string> EmbeddingCases() => CasesWhere(c => c.TryGetProperty("speaker_embedding_width", out JsonElement d)
        && d.ValueKind == JsonValueKind.Number);

    /// <summary>Every (case, scenario) pair of <c>expected_feed</c>.</summary>
    public static TheoryData<string, string> FeedScenarios()
    {
        var data = new TheoryData<string, string>();
        foreach (JsonElement c in S_fixture.Value.RootElement.GetProperty("cases").EnumerateArray())
        {
            if (!c.TryGetProperty("expected_feed", out JsonElement feeds))
            {
                continue;
            }

            foreach (JsonProperty scenario in feeds.EnumerateObject())
            {
                data.Add(c.GetProperty("name").GetString()!, scenario.Name);
            }
        }

        return data;
    }

    [Fact]
    public void Fixture_CoversTheKindsTheRuleNames()
    {
        var names = AllCases().Select(row => (string)row.Data).ToHashSet(StringComparer.Ordinal);
        string[] expected =
        [
            "zero-shot-multilingual-prosody",
            "multilingual-prosody",
            "v1.12-voice-cloning-multilingual-prosody",
            "fixture-426-sid-mask",
            "legacy-upstream-multispeaker",
            "fp16-output",
            "reversed-output-order",
            "sid-single-speaker-config",
            "lid-without-language-map",
            "symbolic-embedding-width",
            "symbolic-embedding-width-no-config-dim",
            "int64-durations",
            "missing-output",
        ];
        foreach (string name in expected)
        {
            Assert.Contains(name, names);
        }

        Assert.Equal(2, S_fixture.Value.RootElement.GetProperty("schema_version").GetInt32());
        Assert.Equal(expected.Length, names.Count);
    }

    /// <summary>
    /// The warmup builds its feed from the graph with no speaker, language or
    /// embedding: sid / lid 0 when declared, zeros of the graph width, mask 0.
    /// The log says it completed, or, for an error case, that it failed with
    /// the case's error prefix (never a silent pass or a crash); the load goes
    /// on either way.
    /// </summary>
    [Theory]
    [MemberData(nameof(LoadableCases))]
    public void Warmup_FeedsWhatTheGraphDeclares(string name)
    {
        using var model = Load(name, out JsonElement c, out string dir);
        try
        {
            var log = new RecordingLogger();
            var feeds = new List<Dictionary<string, Captured>>();
            model.Warmup(runs: 1, logger: log, feedObserver: (n, v) => feeds.Add(Capture(n, v)));

            if (c.GetProperty("expect").GetString() == "error")
            {
                string prefix = ErrorPrefix(c);
                Assert.DoesNotContain(log.Entries, e => e.Message.Contains("Warmup completed", StringComparison.Ordinal));
                Assert.Contains(log.Entries, e => e.Level == LogLevel.Warning
                    && e.Message.Contains("Warmup failed", StringComparison.Ordinal)
                    && e.Message.Contains(prefix, StringComparison.Ordinal));
                if (c.GetProperty("error").GetString() == "output-missing")
                {
                    // Refused before the run: no other output is read as the audio.
                    Assert.Empty(feeds);
                    return;
                }
            }
            else
            {
                Assert.DoesNotContain(log.Entries, e => e.Message.Contains("Warmup failed", StringComparison.Ordinal));
                Assert.Contains(log.Entries, e => e.Message.Contains("Warmup completed", StringComparison.Ordinal));
            }

            AssertFeed(WarmupExpectation(c), Assert.Single(feeds), $"{name} warmup");
        }
        finally
        {
            // Before the delete: the using above disposes only after this finally.
            model.Dispose();
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// A <c>load-error</c> case (a symbolic <c>speaker_embedding</c> width and
    /// no <c>speaker_embedding_dim</c> in config.json) fails the load, in the
    /// <see cref="PiperModel"/> constructor, with the case's error prefix: no
    /// width is assumed.
    /// </summary>
    [Theory]
    [MemberData(nameof(LoadErrorCases))]
    public void PublicApi_LoadErrorCase_FailsTheLoad(string name)
    {
        JsonElement c = Case(name);
        string prefix = ErrorPrefix(c);
        string dir = CopyCase(c, out string modelPath, out string configPath);
        try
        {
            PiperConfig config = PiperConfig.LoadFromFile(configPath);
            using InferenceSession session = CreateSession(modelPath);
            InvalidOperationException ex = Assert.Throws<InvalidOperationException>(() => new PiperModel(session, config));
            Assert.StartsWith(prefix, ex.Message, StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// With a symbolic axis the width is config.json's
    /// <c>speaker_embedding_dim</c>, whatever it is (193 here, which this graph
    /// cannot run): the zero fallback of the warmup is that wide. Without a
    /// config (<see cref="SessionFactory.Warmup(InferenceSession, int, ILogger?)"/>)
    /// the width is unknown and the warmup fails with dim-unknown before any
    /// run, instead of assuming 192.
    /// </summary>
    [Fact]
    public void SymbolicWidth_ComesFromTheConfig_AndIsNeverAssumed()
    {
        JsonElement c = Case("symbolic-embedding-width");
        string dir = CopyCase(c, out string modelPath, out string configPath, dim: "193");
        try
        {
            using var model = new PiperModel(CreateSession(modelPath), PiperConfig.LoadFromFile(configPath));
            Assert.Equal(193, model.SpeakerEmbeddingDim);

            var feeds = new List<Dictionary<string, Captured>>();
            model.Warmup(runs: 1, logger: new RecordingLogger(), feedObserver: (n, v) => feeds.Add(Capture(n, v)));
            Assert.Equal([1L, 193L], Assert.Single(feeds)["speaker_embedding"].Shape);

            var log = new RecordingLogger();
            SessionFactory.Warmup(model.Session, runs: 1, logger: log);
            Assert.Contains(log.Entries, e => e.Level == LogLevel.Warning
                && e.Message.Contains("Warmup failed", StringComparison.Ordinal)
                && e.Message.Contains("piper-plus: speaker_embedding: dim-unknown", StringComparison.Ordinal));
            Assert.DoesNotContain(log.Entries, e => e.Message.Contains("Warmup completed", StringComparison.Ordinal));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// config.json's <c>speaker_embedding_dim</c> at load: equal to a static
    /// axis or absent is fine; another value is <c>config-dim-mismatch</c>; a
    /// value that is not a positive JSON integer is <c>invalid-config-dim</c>
    /// (not a JSON type error); a graph without <c>speaker_embedding</c>
    /// ignores the key.
    /// </summary>
    [Theory]
    [InlineData("zero-shot-multilingual-prosody", "192", null, 192)]
    [InlineData("zero-shot-multilingual-prosody", "null", null, 192)]
    [InlineData("zero-shot-multilingual-prosody", "256", "config-dim-mismatch", null)]
    [InlineData("zero-shot-multilingual-prosody", "0", "invalid-config-dim", null)]
    [InlineData("zero-shot-multilingual-prosody", "-1", "invalid-config-dim", null)]
    [InlineData("zero-shot-multilingual-prosody", "192.5", "invalid-config-dim", null)]
    [InlineData("zero-shot-multilingual-prosody", "\"192\"", "invalid-config-dim", null)]
    [InlineData("zero-shot-multilingual-prosody", "true", "invalid-config-dim", null)]
    [InlineData("v1.12-voice-cloning-multilingual-prosody", "256", null, 256)]
    [InlineData("v1.12-voice-cloning-multilingual-prosody", "192", "config-dim-mismatch", null)]
    [InlineData("symbolic-embedding-width", "0", "invalid-config-dim", null)]
    [InlineData("symbolic-embedding-width", "\"192\"", "invalid-config-dim", null)]
    [InlineData("symbolic-embedding-width", "false", "invalid-config-dim", null)]
    [InlineData("multilingual-prosody", "\"x\"", null, null)]
    public void ConfigSpeakerEmbeddingDim_IsCheckedAtLoad(string name, string dimJson, string? code, int? width)
    {
        string dir = CopyCase(Case(name), out string modelPath, out string configPath, dim: dimJson);
        try
        {
            PiperConfig config = PiperConfig.LoadFromFile(configPath);
            using InferenceSession session = CreateSession(modelPath);
            if (code is null)
            {
                using var model = new PiperModel(session, config);
                Assert.Equal(width, model.SpeakerEmbeddingDim);
                return;
            }

            InvalidOperationException ex = Assert.Throws<InvalidOperationException>(() => new PiperModel(session, config));
            Assert.StartsWith($"piper-plus: speaker_embedding: {code} (", ex.Message, StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// A graph that declares both <c>sid</c> and <c>speaker_embedding</c>
    /// gets both when the caller gives both: speaker id 1 and the embedding
    /// go to the run, with mask 1 (<c>[runtime_feed]</c> <c>sid</c>: declared
    /// -&gt; the speaker id, also with an embedding). The expected values are
    /// the fixture's <c>with_embedding</c> feed with the <c>sid</c> of
    /// <c>with_speaker_id_1</c>.
    /// </summary>
    [Fact]
    public void PublicApi_SpeakerIdWithEmbedding_FeedsBoth()
    {
        using var model = Load("fixture-426-sid-mask", out JsonElement c, out string dir);
        try
        {
            var feeds = new List<Dictionary<string, Captured>>();
            var session = new PiperSession(model)
            {
                SentenceSilenceSeconds = 0,
                FeedObserver = (n, v) => feeds.Add(Capture(n, v)),
            };
            int width = c.GetProperty("speaker_embedding_width").GetInt32();
            SynthesisInput input = Input(c, Enumerable.Repeat(1f / MathF.Sqrt(width), width).ToArray(), speakerId: 1);
            input.Validate();

            AssertAudio(session.Synthesize(input));
            AssertAudio(session.SynthesizeWithDurations(input).Audio);

            JsonElement feedsOfCase = c.GetProperty("expected_feed");
            IEnumerable<string> members = feedsOfCase.GetProperty("with_embedding").EnumerateObject().Select(p => p.Name == "sid"
                ? $"\"sid\": {feedsOfCase.GetProperty("with_speaker_id_1").GetProperty("sid").GetRawText()}"
                : $"\"{p.Name}\": {p.Value.GetRawText()}");
            JsonElement expected = JsonDocument.Parse("{" + string.Join(", ", members) + "}").RootElement;
            Assert.Equal(2, feeds.Count);
            foreach (Dictionary<string, Captured> feed in feeds)
            {
                AssertFeed(expected, feed, "sid 1 + embedding");
                Assert.Equal([1.0], feed["sid"].Values);
            }
        }
        finally
        {
            // Before the delete: the using above disposes only after this finally.
            model.Dispose();
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// The values fed for each scenario of the case's <c>expected_feed</c>
    /// (<c>default</c>: no embedding, no speaker id; <c>with_embedding</c>:
    /// an embedding of the graph width with 1/sqrt(width) in every element;
    /// <c>with_speaker_id_1</c>: speaker id 1), through every public
    /// synthesis method.
    /// </summary>
    [Theory]
    [MemberData(nameof(FeedScenarios))]
    public async Task PublicApi_FeedsTheExpectedValues(string name, string scenario)
    {
        using var model = Load(name, out JsonElement c, out string dir);
        try
        {
            var feeds = new List<Dictionary<string, Captured>>();
            var session = new PiperSession(model)
            {
                SentenceSilenceSeconds = 0,
                FeedObserver = (n, v) => feeds.Add(Capture(n, v)),
            };
            SynthesisInput input = ScenarioInput(c, scenario);
            JsonElement expected = c.GetProperty("expected_feed").GetProperty(scenario);

            if (c.GetProperty("expect").GetString() == "error")
            {
                string prefix = ErrorPrefix(c);
                AssertThrowsWithPrefix(() => session.Synthesize(input), prefix);
                AssertThrowsWithPrefix(() => session.SynthesizeWithDurations(input), prefix);
                if (c.GetProperty("error").GetString() == "output-missing")
                {
                    Assert.Empty(feeds);
                    return;
                }

                Assert.Equal(2, feeds.Count);
                foreach (Dictionary<string, Captured> feed in feeds)
                {
                    AssertFeed(expected, feed, $"{name} {scenario}");
                }

                return;
            }

            AssertAudio(session.Synthesize(input));
            Assert.NotEmpty(session.SynthesizeToFloat(input));
            AssertAudio(session.SynthesizeWithDurations(input).Audio);
            AssertAudio(Assert.Single(session.SynthesizeStream("One.", _ => input)).Audio);

            var chunks = new List<SentenceAudio>();
            await foreach (SentenceAudio chunk in session.SynthesizeStreamAsync("One.", _ => input, TestContext.Current.CancellationToken))
            {
                chunks.Add(chunk);
            }

            AssertAudio(Assert.Single(chunks).Audio);

            Assert.Equal(5, feeds.Count);
            foreach (Dictionary<string, Captured> feed in feeds)
            {
                AssertFeed(expected, feed, $"{name} {scenario}");
            }
        }
        finally
        {
            // Before the delete: the using above disposes only after this finally.
            model.Dispose();
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// An embedding of another width than the one resolved at load (the
    /// graph's axis, else config.json's speaker_embedding_dim) is rejected
    /// before the run with
    /// <c>piper-plus: speaker_embedding: wrong-dim</c>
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
            int width = c.GetProperty("speaker_embedding_width").GetInt32();
            int[] wrongWidths = [c.GetProperty("wrong_dim_width").GetInt32(), width == 192 ? 256 : 192];
            int runs = 0;
            var session = new PiperSession(model) { FeedObserver = (_, _) => runs++ };

            foreach (int other in wrongWidths)
            {
                SynthesisInput input = Input(c, Enumerable.Repeat(1f / MathF.Sqrt(other), other).ToArray());

                AssertWrongDim(() => session.Synthesize(input), other, width);
                AssertWrongDim(() => session.SynthesizeToFloat(input), other, width);
                AssertWrongDim(() => session.SynthesizeWithDurations(input), other, width);

                ArgumentException ex = await Assert.ThrowsAsync<ArgumentException>(async () =>
                {
                    await foreach (SentenceAudio _ in session.SynthesizeStreamAsync(
                        "One.", _ => input, TestContext.Current.CancellationToken))
                    {
                    }
                });
                Assert.StartsWith(WrongDimPrefix, ex.Message, StringComparison.Ordinal);
            }

            // Refused before the session ran.
            Assert.Equal(0, runs);
        }
        finally
        {
            // Before the delete: the using above disposes only after this finally.
            model.Dispose();
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// An audio output that is not float32, or a graph without an output
    /// named <c>output</c>, is an error with the case's prefix on every
    /// public synthesis method, never misread bytes or another output.
    /// </summary>
    [Theory]
    [MemberData(nameof(ErrorCases))]
    public async Task PublicApi_ErrorCase_RaisesTheContractError(string name)
    {
        using var model = Load(name, out JsonElement c, out string dir);
        try
        {
            string prefix = ErrorPrefix(c);
            var session = new PiperSession(model);
            SynthesisInput input = Input(c, embedding: null);

            AssertThrowsWithPrefix(() => session.Synthesize(input), prefix);
            AssertThrowsWithPrefix(() => session.SynthesizeToFloat(input), prefix);
            AssertThrowsWithPrefix(() => session.SynthesizeWithDurations(input), prefix);
            AssertThrowsWithPrefix(() => session.SynthesizeStream("One.", _ => input).ToList(), prefix);

            Exception ex = await Assert.ThrowsAnyAsync<Exception>(async () =>
            {
                await foreach (SentenceAudio _ in session.SynthesizeStreamAsync("One.", _ => input, TestContext.Current.CancellationToken))
                {
                }
            });
            Assert.StartsWith(prefix, ex.Message, StringComparison.Ordinal);
        }
        finally
        {
            // Before the delete: the using above disposes only after this finally.
            model.Dispose();
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// A durations output that is not float32 (int64-durations) does not fail
    /// the synthesis: the audio comes back, the durations are absent (no
    /// timing), and the session's logger gets one warning per synthesis that
    /// starts with <c>piper-plus: durations: wrong-dtype</c>. A float32
    /// durations output (the base kind) gets no warning and its durations.
    /// </summary>
    [Fact]
    public void PublicApi_NonFloat32Durations_WarnsAndTreatsThemAsAbsent()
    {
        JsonElement c = Case("int64-durations");
        Assert.Equal("absent", c.GetProperty("durations").GetString());
        Assert.Equal("durations-dtype", c.GetProperty("warning").GetString());
        string prefix = S_fixture.Value.RootElement.GetProperty("warnings").GetProperty("durations-dtype").GetString()!;
        Assert.Equal(DurationsDtypePrefix, prefix);

        using (PiperModel model = Load("int64-durations", out _, out string dir))
        {
            try
            {
                var log = new RecordingLogger();
                var session = new PiperSession(model) { SentenceSilenceSeconds = 0, Logger = log };
                SynthesisInput input = Input(c, embedding: null);

                SynthesisResult result = session.SynthesizeWithDurations(input);
                AssertAudio(result.Audio);
                Assert.Null(result.Durations);
                Assert.Single(log.Entries, e => e.Level == LogLevel.Warning && e.Message.StartsWith(prefix, StringComparison.Ordinal));

                AssertAudio(session.Synthesize(input));
                Assert.Equal(2, log.Entries.Count(e => e.Level == LogLevel.Warning && e.Message.StartsWith(prefix, StringComparison.Ordinal)));
            }
            finally
            {
                // Before the delete: the using above disposes only after this finally.
                model.Dispose();
                Directory.Delete(dir, recursive: true);
            }
        }

        using PiperModel baseModel = Load("zero-shot-multilingual-prosody", out JsonElement baseCase, out string baseDir);
        try
        {
            var log = new RecordingLogger();
            var session = new PiperSession(baseModel) { Logger = log };
            SynthesisResult result = session.SynthesizeWithDurations(Input(baseCase, embedding: null));
            Assert.NotNull(result.Durations);
            Assert.Equal(PhonemeIds().Length, result.Durations!.Length);
            Assert.DoesNotContain(log.Entries, e => e.Message.Contains(prefix, StringComparison.Ordinal));
        }
        finally
        {
            // Before the delete: the using above disposes only after this finally.
            baseModel.Dispose();
            Directory.Delete(baseDir, recursive: true);
        }
    }

    /// <summary>
    /// Outputs declared as durations, output: the audio is the output named
    /// <c>output</c> and the durations the one named <c>durations</c>.
    /// </summary>
    [Fact]
    public void PublicApi_ReversedOutputOrder_ReadsTheOutputsByName()
    {
        using var model = Load("reversed-output-order", out JsonElement c, out string dir);
        try
        {
            Assert.Equal("durations", c.GetProperty("output_order")[0].GetString());
            var session = new PiperSession(model) { SentenceSilenceSeconds = 0 };
            SynthesisResult result = session.SynthesizeWithDurations(Input(c, embedding: null));

            Assert.NotNull(result.Durations);
            Assert.Equal(PhonemeIds().Length, result.Durations!.Length);

            // The audio spans the frames the durations give (hop 256), so it
            // is not the 9-value durations tensor read as audio.
            Assert.True(result.Audio.Length > 10 * PhonemeIds().Length, $"audio of {result.Audio.Length} samples");
        }
        finally
        {
            // Before the delete: the using above disposes only after this finally.
            model.Dispose();
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// A config with num_speakers 1 (graph declares sid) or without
    /// language_id_map / num_languages (graph declares lid) loads; the model
    /// capabilities come from the graph.
    /// </summary>
    [Theory]
    [InlineData("sid-single-speaker-config")]
    [InlineData("lid-without-language-map")]
    public void Config_DoesNotGateTheLoad(string name)
    {
        using var model = Load(name, out JsonElement c, out string dir);
        try
        {
            Assert.Equal(c.GetProperty("inputs").TryGetProperty("sid", out _), model.HasSpeakerId);
            Assert.Equal(c.GetProperty("inputs").TryGetProperty("lid", out _), model.HasLanguageId);
        }
        finally
        {
            // Before the delete: the using above disposes only after this finally.
            model.Dispose();
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// The engine layer does not clamp the language id
    /// (<c>SynthesisInput.LanguageId</c> goes to <c>lid</c> as it is): the
    /// config's <c>num_languages</c> / <c>language_id_map</c> are checked at
    /// the entry points (the CLI's <c>--language</c> and JSONL
    /// <c>language_id</c>), not here. lid 4 on a two-language model and lid
    /// 1 on a model without a map are fed as they are; ORT may then fail on
    /// the out-of-range index, and that error is what the caller gets.
    /// </summary>
    [Theory]
    [InlineData("multilingual-prosody", 4)]
    [InlineData("lid-without-language-map", 1)]
    public void PublicApi_LanguageId_IsFedAsItIs(string name, int languageId)
    {
        using var model = Load(name, out JsonElement _, out string dir);
        try
        {
            var feeds = new List<Dictionary<string, Captured>>();
            var session = new PiperSession(model) { FeedObserver = (n, v) => feeds.Add(Capture(n, v)) };
            var input = new SynthesisInput(PhonemeIds(), LanguageId: languageId);

            try
            {
                AssertAudio(session.Synthesize(input));
            }
            catch (OnnxRuntimeException)
            {
                // The graph's own bounds check: not the runtime's to avoid.
            }

            Captured lid = Assert.Single(feeds)["lid"];
            Assert.Equal("int64", lid.Dtype);
            Assert.Equal([1L], lid.Shape);
            Assert.Equal([(double)languageId], lid.Values);
        }
        finally
        {
            // Before the delete: the using above disposes only after this finally.
            model.Dispose();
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

    private static string ErrorPrefix(JsonElement c) =>
        S_fixture.Value.RootElement.GetProperty("errors").GetProperty(c.GetProperty("error").GetString()!).GetString()!;

    /// <summary>
    /// Copies the case's model and config into a fresh directory (so the
    /// optimized-model cache SessionFactory.Create writes stays out of the
    /// fixture directory) and loads them through SessionFactory.Create.
    /// </summary>
    private static PiperModel Load(string name, out JsonElement c, out string dir)
    {
        c = Case(name);
        dir = CopyCase(c, out string modelPath, out string configPath);
        InferenceSession session = CreateSession(modelPath);
        try
        {
            return new PiperModel(session, PiperConfig.LoadFromFile(configPath));
        }
        catch
        {
            // A failed PiperModel leaves the session to its caller.
            session.Dispose();
            throw;
        }
    }

    /// <summary>
    /// <see cref="SessionFactory.Create"/> through <see cref="ChildProcessGate"/>:
    /// a CLI test that starts a child meanwhile would hand it ORT's open
    /// handle to the model (or to the cache temp), and on Windows the
    /// directory then cannot be deleted.
    /// </summary>
    private static InferenceSession CreateSession(string modelPath) =>
        ChildProcessGate.Open(() => SessionFactory.Create(modelPath));

    /// <summary>
    /// Copies the case's model and config into a fresh directory; with
    /// <paramref name="dim"/>, the config's top-level
    /// <c>speaker_embedding_dim</c> is set to that raw JSON value.
    /// </summary>
    private static string CopyCase(JsonElement c, out string modelPath, out string configPath, string? dim = null)
    {
        string dir = Path.Join(Path.GetTempPath(), "piper-onnx-io-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        modelPath = Path.Join(dir, "model.onnx");
        configPath = Path.Join(dir, "model.onnx.json");
        File.Copy(RepoFile(c.GetProperty("model").GetString()!), modelPath);
        string config = File.ReadAllText(RepoFile(c.GetProperty("config").GetString()!));
        if (dim is not null)
        {
            var node = (System.Text.Json.Nodes.JsonObject)System.Text.Json.Nodes.JsonNode.Parse(config)!;
            node["speaker_embedding_dim"] = System.Text.Json.Nodes.JsonNode.Parse(dim);
            config = node.ToJsonString();
        }

        File.WriteAllText(configPath, config);
        return dir;
    }

    private static long[] PhonemeIds() =>
        S_fixture.Value.RootElement.GetProperty("phoneme_ids").EnumerateArray()
            .Select(v => v.GetInt64()).ToArray();

    private static SynthesisInput Input(JsonElement c, float[]? embedding, int speakerId = 0)
    {
        int languageId = c.TryGetProperty("language_id", out JsonElement l) && l.ValueKind == JsonValueKind.Number
            ? l.GetInt32()
            : 0;
        return new SynthesisInput(PhonemeIds(), SpeakerId: speakerId, LanguageId: languageId, SpeakerEmbedding: embedding);
    }

    private static SynthesisInput ScenarioInput(JsonElement c, string scenario)
    {
        switch (scenario)
        {
            case "default":
                return Input(c, embedding: null);
            case "with_embedding":
                int width = c.GetProperty("speaker_embedding_width").GetInt32();
                return Input(c, Enumerable.Repeat(1f / MathF.Sqrt(width), width).ToArray());
            case "with_speaker_id_1":
                return Input(c, embedding: null, speakerId: 1);
            default:
                throw new InvalidOperationException($"unknown expected_feed scenario {scenario}");
        }
    }

    /// <summary>
    /// The warmup passes no language: <c>expected_feed.default</c> with lid 0
    /// (the rule's "language id or 0").
    /// </summary>
    private static JsonElement WarmupExpectation(JsonElement c)
    {
        JsonElement expected = c.GetProperty("expected_feed").GetProperty("default");
        if (!expected.TryGetProperty("lid", out _))
        {
            return expected;
        }

        IEnumerable<string> members = expected.EnumerateObject().Select(p => p.Name == "lid"
            ? "\"lid\": {\"dtype\": \"int64\", \"shape\": [1], \"fill\": 0}"
            : $"\"{p.Name}\": {p.Value.GetRawText()}");
        return JsonDocument.Parse("{" + string.Join(", ", members) + "}").RootElement;
    }

    private static Dictionary<string, Captured> Capture(IReadOnlyList<string> names, IReadOnlyList<OrtValue> values)
    {
        var feed = new Dictionary<string, Captured>(StringComparer.Ordinal);
        for (int i = 0; i < names.Count; i++)
        {
            OrtTensorTypeAndShapeInfo info = values[i].GetTensorTypeAndShape();
            double[] data = info.ElementDataType switch
            {
                TensorElementType.Int64 => values[i].GetTensorDataAsSpan<long>().ToArray().Select(v => (double)v).ToArray(),
                TensorElementType.Float => values[i].GetTensorDataAsSpan<float>().ToArray().Select(v => (double)v).ToArray(),
                _ => [],
            };
            string dtype = info.ElementDataType switch
            {
                TensorElementType.Int64 => "int64",
                TensorElementType.Float => "float32",
                _ => info.ElementDataType.ToString(),
            };
            feed[names[i]] = new Captured(dtype, info.Shape, data);
        }

        return feed;
    }

    /// <summary>
    /// The fed sid / lid / speaker_embedding / speaker_embedding_mask are
    /// exactly the expected ones, with the expected dtype, shape and values.
    /// </summary>
    private static void AssertFeed(JsonElement expected, Dictionary<string, Captured> feed, string label)
    {
        string[] expectedNames = expected.EnumerateObject().Select(p => p.Name).OrderBy(n => n, StringComparer.Ordinal).ToArray();
        string[] fedNames = feed.Keys.Where(k => S_conditioningInputs.Contains(k)).OrderBy(n => n, StringComparer.Ordinal).ToArray();
        Assert.True(expectedNames.SequenceEqual(fedNames), $"{label}: fed [{string.Join(", ", fedNames)}], expected [{string.Join(", ", expectedNames)}]");

        foreach (JsonProperty p in expected.EnumerateObject())
        {
            Captured got = feed[p.Name];
            Assert.True(p.Value.GetProperty("dtype").GetString() == got.Dtype, $"{label}: {p.Name} dtype {got.Dtype}");
            long[] shape = p.Value.GetProperty("shape").EnumerateArray().Select(v => v.GetInt64()).ToArray();
            Assert.True(shape.SequenceEqual(got.Shape), $"{label}: {p.Name} shape [{string.Join(",", got.Shape)}], expected [{string.Join(",", shape)}]");

            double[] want = p.Value.TryGetProperty("fill", out JsonElement fill)
                ? Enumerable.Repeat(fill.GetDouble(), (int)shape.Aggregate(1L, (a, b) => a * b)).ToArray()
                : p.Value.GetProperty("values").EnumerateArray().Select(v => v.GetDouble()).ToArray();
            Assert.True(want.Length == got.Values.Length, $"{label}: {p.Name} has {got.Values.Length} values, expected {want.Length}");
            for (int i = 0; i < want.Length; i++)
            {
                Assert.True(
                    Math.Abs(want[i] - got.Values[i]) <= 1e-7,
                    $"{label}: {p.Name}[{i}] = {got.Values[i]}, expected {want[i]}");
            }
        }
    }

    private static void AssertAudio(short[] audio)
    {
        Assert.NotEmpty(audio);
    }

    private static void AssertThrowsWithPrefix(Action act, string prefix)
    {
        Exception ex = Assert.ThrowsAny<Exception>(act);
        Assert.StartsWith(prefix, ex.Message, StringComparison.Ordinal);
    }

    private static void AssertWrongDim(Action act, int got, int expected)
    {
        ArgumentException ex = Assert.Throws<ArgumentException>(act);
        Assert.StartsWith(WrongDimPrefix, ex.Message, StringComparison.Ordinal);
        Assert.Contains($"got {got} values", ex.Message, StringComparison.Ordinal);
        Assert.Contains($"speaker_embedding input is {expected} wide", ex.Message, StringComparison.Ordinal);
    }

    private sealed record Captured(string Dtype, long[] Shape, double[] Values);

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
