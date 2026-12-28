// Invalid inference input through the public PiperSession entry points
// (docs/spec/inference-input-contract.toml [speaker_id] and
// [speaker_embedding.error_codes], docs/spec/onnx-io-signature.toml
// [runtime_feed]): every api_case of
// tests/fixtures/onnx_io_kinds/invalid_input_cases.json whose applies_to
// names csharp. An error case throws, on every synthesis method, an exception
// whose message starts with the case's line_prefix, before the session runs
// (no feed reaches PiperSession.FeedObserver); a success case feeds the
// case's values. A case with config_text loads that text as the model's
// config.json: an error case of the config ([config_file.wrong_dtype]) fails
// PiperConfig.LoadFromFile with the case's line and " [<config path>]", before
// any session exists. The expected outcomes are those of the CLI case each
// one is derived_from, taken from the training-side reference by the
// generator.

using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using PiperPlus.Core.Config;
using PiperPlus.Core.Inference;

namespace PiperPlus.Core.Tests;

// SessionFactory.Create reads PIPER_PLUS_* environment variables that other
// tests in this collection set.
[Collection("EnvVars")]
public sealed class InvalidInputApiTests
{
    private const string FixtureRelativePath = "tests/fixtures/onnx_io_kinds/invalid_input_cases.json";
    private const string Runtime = "csharp";

    private static readonly string[] S_conditioningInputs =
        ["sid", "lid", "speaker_embedding", "speaker_embedding_mask"];

    private static readonly Lazy<JsonDocument> S_fixture = new(
        () => JsonDocument.Parse(File.ReadAllText(RepoFile(FixtureRelativePath))));

    public static TheoryData<string> CsharpApiCases() =>
        new(S_fixture.Value.RootElement.GetProperty("api_cases").EnumerateArray()
            .Where(c => c.GetProperty("applies_to").EnumerateArray().Any(r => r.GetString() == Runtime))
            .Select(c => c.GetProperty("id").GetString()!));

    [Fact]
    public void Fixture_NamesCsharpForTheApiCases()
    {
        string[] ids = CsharpApiCases().Select(r => r.Data).ToArray();
        foreach (string id in new[]
        {
            "api-sid-negative", "api-sid-at-num-speakers", "api-sid-at-num-speakers-zero-shot",
            "api-sid-single-speaker", "api-sid-and-embedding", "api-emb-empty",
            "api-config-num-speakers-string", "api-config-sample-rate-zero", "api-config-audio-null",
            "api-config-ignored-piper-version",
        })
        {
            Assert.Contains(id, ids);
        }
    }

    [Theory]
    [MemberData(nameof(CsharpApiCases))]
    public async Task ApiCase_EndsAsTheCanonicalDoes(string id)
    {
        JsonElement c = ApiCase(id);
        JsonElement expect = c.GetProperty("expect");
        string dir = Path.Join(Path.GetTempPath(), "piper-invalid-api-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string modelPath = Path.Join(dir, "model.onnx");
            string model = c.GetProperty("model").GetString()!;
            string configPath = modelPath + ".json";
            File.Copy(RepoFile($"tests/fixtures/onnx_io_kinds/{model}.onnx"), modelPath);
            if (c.TryGetProperty("config_text", out JsonElement configText))
            {
                // Written as is: parsing and writing it again would turn 2.0 into 2.
                File.WriteAllText(configPath, configText.GetString());
            }
            else
            {
                File.Copy(RepoFile($"tests/fixtures/onnx_io_kinds/{model}.onnx.json"), configPath);
            }

            if (expect.TryGetProperty("keypath", out _))
            {
                // A config value of the wrong type fails the load, before any session.
                Exception loadError = Assert.ThrowsAny<Exception>(() => PiperConfig.LoadFromFile(configPath));
                Assert.Equal($"{expect.GetProperty("line_prefix").GetString()} [{configPath}]", loadError.Message);
                return;
            }

            InferenceSession onnx = ChildProcessGate.Open(() => SessionFactory.Create(modelPath));
            using var loaded = new PiperModel(onnx, PiperConfig.LoadFromFile(configPath));
            var feeds = new List<Dictionary<string, double[]>>();
            var session = new PiperSession(loaded)
            {
                SentenceSilenceSeconds = 0,
                FeedObserver = (n, v) => feeds.Add(Capture(n, v)),
            };
            SynthesisInput input = Input(c.GetProperty("call"));

            if (expect.TryGetProperty("line_prefix", out JsonElement prefixElement))
            {
                string prefix = prefixElement.GetString()!;
                AssertThrows(() => session.Synthesize(input), prefix);
                AssertThrows(() => session.SynthesizeToFloat(input), prefix);
                AssertThrows(() => session.SynthesizeWithDurations(input), prefix);
                AssertThrows(() => session.SynthesizeStream("One.", _ => input).ToList(), prefix);
                AssertThrows(() => session.SynthesizeText("One.", _ => input), prefix);
                Exception ex = await Assert.ThrowsAnyAsync<Exception>(async () =>
                {
                    await foreach (SentenceAudio _ in session.SynthesizeStreamAsync(
                        "One.", _ => input, TestContext.Current.CancellationToken))
                    {
                        // Only the enumeration matters: it throws before the first chunk.
                    }
                });
                Assert.StartsWith(prefix, ex.Message, StringComparison.Ordinal);
                Assert.True(feeds.Count == 0, $"{id}: the session ran {feeds.Count} time(s)");
                return;
            }

            Assert.NotEmpty(session.Synthesize(input));
            Assert.NotEmpty(Assert.Single(session.SynthesizeStream("One.", _ => input)).Audio);
            Assert.Equal(2, feeds.Count);
            foreach (Dictionary<string, double[]> feed in feeds)
            {
                AssertFeed(expect.GetProperty("feed"), feed, id);
            }
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static string RepoFile(string relative) =>
        Path.Join([TextSanitizerContractTests.RepoRoot(), .. relative.Split('/')]);

    private static JsonElement ApiCase(string id) =>
        S_fixture.Value.RootElement.GetProperty("api_cases").EnumerateArray()
            .Single(c => c.GetProperty("id").GetString() == id);

    /// <summary>
    /// The call's <c>speaker_id</c> and <c>speaker_embedding</c>, as the
    /// generator describes them (<c>build_invalid_input_cases.py</c>
    /// <c>API_CASES</c>): <c>"caller"</c> / <c>"alternate"</c> is
    /// <c>embedding_files.width</c> values of +-1/sqrt(width);
    /// <c>{"fill": "caller", "first": "+inf"}</c> is that embedding with its
    /// first element replaced; a JSON array is those numbers.
    /// </summary>
    private static SynthesisInput Input(JsonElement call)
    {
        long[] ids = S_fixture.Value.RootElement.GetProperty("phoneme_ids").EnumerateArray().Select(v => v.GetInt64()).ToArray();
        int speakerId = call.TryGetProperty("speaker_id", out JsonElement sid) ? sid.GetInt32() : 0;
        float[]? embedding = null;
        if (call.TryGetProperty("speaker_embedding", out JsonElement emb))
        {
            embedding = emb.ValueKind switch
            {
                JsonValueKind.String => Filled(emb.GetString()!),
                JsonValueKind.Object => FilledWithFirst(emb),
                _ => emb.EnumerateArray().Select(v => v.GetSingle()).ToArray(),
            };
        }

        return new SynthesisInput(ids, SpeakerId: speakerId, SpeakerEmbedding: embedding);
    }

    /// <summary>The fixture's <c>"caller"</c> / <c>"alternate"</c> embedding of the model's width.</summary>
    private static float[] Filled(string which)
    {
        int width = S_fixture.Value.RootElement.GetProperty("embedding_files").GetProperty("width").GetInt32();
        float value = which switch
        {
            "caller" => 1f / MathF.Sqrt(width),
            "alternate" => -1f / MathF.Sqrt(width),
            _ => throw new InvalidOperationException($"unknown embedding fill '{which}'"),
        };
        return Enumerable.Repeat(value, width).ToArray();
    }

    /// <summary><c>{"fill": ..., "first": ...}</c>: the filled embedding with its first element replaced.</summary>
    private static float[] FilledWithFirst(JsonElement spec)
    {
        float[] values = Filled(spec.GetProperty("fill").GetString()!);
        if (spec.TryGetProperty("first", out JsonElement first))
        {
            values[0] = first.ValueKind == JsonValueKind.Number
                ? first.GetSingle()
                : first.GetString() switch
                {
                    "+inf" or "inf" => float.PositiveInfinity,
                    "-inf" => float.NegativeInfinity,
                    "nan" => float.NaN,
                    string other => throw new InvalidOperationException($"unknown first value '{other}'"),
                    null => throw new InvalidOperationException("first is null"),
                };
        }

        return values;
    }

    private static void AssertThrows(Action act, string prefix)
    {
        Exception ex = Assert.ThrowsAny<Exception>(act);
        Assert.StartsWith(prefix, ex.Message, StringComparison.Ordinal);
    }

    private static Dictionary<string, double[]> Capture(IReadOnlyList<string> names, IReadOnlyList<OrtValue> values)
    {
        var feed = new Dictionary<string, double[]>(StringComparer.Ordinal);
        for (int i = 0; i < names.Count; i++)
        {
            OrtTensorTypeAndShapeInfo info = values[i].GetTensorTypeAndShape();
            feed[names[i]] = info.ElementDataType switch
            {
                TensorElementType.Int64 => values[i].GetTensorDataAsSpan<long>().ToArray().Select(v => (double)v).ToArray(),
                TensorElementType.Float => values[i].GetTensorDataAsSpan<float>().ToArray().Select(v => (double)v).ToArray(),
                _ => [],
            };
        }

        return feed;
    }

    /// <summary>The fed conditioning inputs are exactly the expected ones, with the expected values.</summary>
    private static void AssertFeed(JsonElement expected, Dictionary<string, double[]> feed, string label)
    {
        string[] expectedNames = expected.EnumerateObject().Select(p => p.Name).OrderBy(n => n, StringComparer.Ordinal).ToArray();
        string[] fedNames = feed.Keys.Where(k => S_conditioningInputs.Contains(k)).OrderBy(n => n, StringComparer.Ordinal).ToArray();
        Assert.True(expectedNames.SequenceEqual(fedNames), $"{label}: fed [{string.Join(", ", fedNames)}], expected [{string.Join(", ", expectedNames)}]");
        foreach (JsonProperty p in expected.EnumerateObject())
        {
            long count = p.Value.GetProperty("shape").EnumerateArray().Aggregate(1L, (a, v) => a * v.GetInt64());
            double fill = p.Value.GetProperty("fill").GetDouble();
            double[] got = feed[p.Name];
            Assert.True(got.Length == count, $"{label}: {p.Name} has {got.Length} values, expected {count}");
            Assert.All(got, v => Assert.True(Math.Abs(v - fill) <= 1e-7, $"{label}: {p.Name} = {v}, expected {fill}"));
        }
    }
}
