using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using PiperPlus.Core.Ssml;

namespace PiperPlus.Core.Tests.Ssml;

/// <summary>
/// SSML contract parity test (C# runtime, Issue #1091).
///
/// Loads tests/fixtures/ssml/contract.json from the repository (no copy) and
/// checks the constants of <see cref="SsmlParser"/> against it, then parses
/// every entry of <c>cases</c> and compares the segments with the expected
/// output of the Python canonical parser. <c>divergent_cases</c> is not
/// asserted: those inputs are known to differ between runtimes.
/// </summary>
public class SsmlContractFixtureTests
{
    private const int MinCases = 20;
    private const double RateTolerance = 1e-5;

    private static readonly string FixturePath = ResolveFixturePath();

    private static string ResolveFixturePath()
    {
        // Walk up from the test bin directory until we find the fixture.
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null)
        {
            var candidate = Path.Join(dir.FullName, "tests", "fixtures", "ssml", "contract.json");
            if (File.Exists(candidate))
            {
                return candidate;
            }

            dir = dir.Parent;
        }

        throw new FileNotFoundException("Could not locate tests/fixtures/ssml/contract.json");
    }

    private static JsonElement LoadFixture()
    {
        var text = File.ReadAllText(FixturePath);
        return JsonDocument.Parse(text).RootElement.Clone();
    }

    [Fact]
    public void BreakStrength_Map_MatchesContract()
    {
        JsonElement bs = LoadFixture().GetProperty("break_strength");
        JsonElement map = bs.GetProperty("map");

        var expected = map.EnumerateObject().ToDictionary(p => p.Name, p => p.Value.GetInt32());
        Assert.Equal(expected.Count, SsmlParser.BreakStrengthMs.Count);
        foreach (var (name, ms) in expected)
        {
            Assert.True(SsmlParser.BreakStrengthMs.TryGetValue(name, out var actual), $"missing strength '{name}'");
            Assert.Equal(ms, actual);

            // Behaviour: <break strength="x"/> yields the mapped duration.
            // A 0 ms break is dropped by the merge step.
            var segs = SsmlParser.Parse($"<speak>a<break strength=\"{name}\"/>b</speak>");
            var breakMs = segs.Where(s => s.Text.Length == 0).Select(s => s.BreakMs).DefaultIfEmpty(0).Single();
            Assert.Equal(ms, breakMs);
        }
    }

    [Fact]
    public void BreakStrength_CaseInsensitive_MatchesContract()
    {
        JsonElement bs = LoadFixture().GetProperty("break_strength");
        Assert.True(bs.GetProperty("case_insensitive").GetBoolean());
        foreach (JsonProperty p in bs.GetProperty("map").EnumerateObject())
        {
            Assert.True(SsmlParser.BreakStrengthMs.TryGetValue(p.Name.ToUpperInvariant(), out var actual));
            Assert.Equal(p.Value.GetInt32(), actual);
        }
    }

    [Fact]
    public void BreakStrength_DefaultAndFallback_MatchContract()
    {
        JsonElement bs = LoadFixture().GetProperty("break_strength");
        var defaultMs = bs.GetProperty("default_ms").GetInt32();
        var fallbackMs = bs.GetProperty("unknown_strength_fallback_ms").GetInt32();
        var defaultStrength = bs.GetProperty("default_strength").GetString()!;

        Assert.Equal(defaultMs, SsmlParser.BreakStrengthMs[defaultStrength]);

        var noAttr = SsmlParser.Parse("<speak>a<break/>b</speak>");
        Assert.Equal(defaultMs, noAttr.Single(s => s.Text.Length == 0).BreakMs);

        var unknown = SsmlParser.Parse("<speak>a<break strength=\"bogus\"/>b</speak>");
        Assert.Equal(fallbackMs, unknown.Single(s => s.Text.Length == 0).BreakMs);
    }

    [Fact]
    public void ProsodyRate_NamedMap_MatchesContract()
    {
        JsonElement pr = LoadFixture().GetProperty("prosody_rate");
        JsonElement named = pr.GetProperty("named_map");

        Assert.Equal(named.EnumerateObject().Count(), SsmlParser.RateNames.Count);
        foreach (JsonProperty p in named.EnumerateObject())
        {
            var expected = p.Value.GetDouble();
            Assert.True(SsmlParser.RateNames.TryGetValue(p.Name, out var actual), $"missing rate '{p.Name}'");
            Assert.InRange(Math.Abs(actual - expected), 0.0, RateTolerance);

            // Case-insensitive named rate.
            Assert.InRange(Math.Abs(SsmlParser.ParseRate(p.Name.ToUpperInvariant()) - expected), 0.0, RateTolerance);
        }

        var defaultRate = pr.GetProperty("default_rate").GetDouble();
        var fallbackRate = pr.GetProperty("parsing").GetProperty("fallback_rate").GetDouble();
        Assert.InRange(Math.Abs(new SsmlSegment("x").Rate - defaultRate), 0.0, RateTolerance);
        Assert.InRange(Math.Abs(SsmlParser.ParseRate("bogus") - fallbackRate), 0.0, RateTolerance);
        Assert.InRange(Math.Abs(SsmlParser.ParseRate("0%") - fallbackRate), 0.0, RateTolerance);
        Assert.InRange(Math.Abs(SsmlParser.ParseRate("0") - fallbackRate), 0.0, RateTolerance);
        Assert.InRange(Math.Abs(SsmlParser.ParseRate("200%") - (100.0 / 200.0)), 0.0, RateTolerance);
    }

    [Fact]
    public void BreakTime_UnparseableFallback_MatchesContract()
    {
        JsonElement bt = LoadFixture().GetProperty("break_time");
        Assert.Equal(bt.GetProperty("unparseable_fallback_ms").GetInt32(), SsmlParser.ParseBreakTime("abc"));
        Assert.Equal(500, SsmlParser.ParseBreakTime("500" + bt.GetProperty("ms_suffix").GetString()));
        Assert.Equal(1000, SsmlParser.ParseBreakTime("1" + bt.GetProperty("seconds_suffix").GetString()));
        Assert.Equal(250, SsmlParser.ParseBreakTime("250")); // bare number -> ms
        Assert.Equal(500, SsmlParser.ParseBreakTime("500MS")); // case-insensitive suffix
    }

    [Fact]
    public void Detection_AgreesWithContractRegex()
    {
        JsonElement fixture = LoadFixture();
        JsonElement det = fixture.GetProperty("detection");
        Assert.True(det.GetProperty("case_sensitive").GetBoolean());
        var regex = new Regex(det.GetProperty("regex").GetString()!, RegexOptions.Singleline);

        var inputs = new List<string>
        {
            "<speak>x</speak>",
            "  \n<speak version=\"1.0\">x</speak>",
            "<SPEAK>x</SPEAK>",
            "<speakers>x</speakers>",
            "text <speak>x</speak>",
            string.Empty,
        };
        foreach (JsonElement c in fixture.GetProperty("cases").EnumerateArray())
        {
            inputs.Add(c.GetProperty("ssml").GetString()!);
        }

        foreach (var input in inputs)
        {
            Assert.True(
                regex.IsMatch(input) == SsmlParser.IsSsml(input),
                $"IsSsml disagrees with contract regex for input: {input}");
        }
    }

    [Fact]
    public void Cases_AllMatchCanonicalOutput()
    {
        JsonElement cases = LoadFixture().GetProperty("cases");
        var count = cases.GetArrayLength();
        Assert.True(count >= MinCases, $"fixture 'cases' has only {count} entries (expected >= {MinCases})");

        var failures = new List<string>();
        foreach (JsonElement c in cases.EnumerateArray())
        {
            var id = c.GetProperty("id").GetString()!;
            var ssml = c.GetProperty("ssml").GetString()!;
            var expected = c.GetProperty("expected").EnumerateArray()
                .Select(e => (
                    Text: e.GetProperty("text").GetString()!,
                    BreakMs: e.GetProperty("break_ms").GetInt32(),
                    Rate: e.GetProperty("rate").GetDouble()))
                .ToList();

            List<SsmlSegment> actual = SsmlParser.Parse(ssml);

            var ok = actual.Count == expected.Count;
            for (var i = 0; ok && i < expected.Count; i++)
            {
                ok = actual[i].Text == expected[i].Text
                    && actual[i].BreakMs == expected[i].BreakMs
                    && Math.Abs(actual[i].Rate - expected[i].Rate) <= RateTolerance;
            }

            if (!ok)
            {
                failures.Add(
                    $"[{id}] expected {Format(expected.Select(e => (e.Text, e.BreakMs, e.Rate)))}"
                    + $" but got {Format(actual.Select(s => (s.Text, s.BreakMs, (double)s.Rate)))}");
            }
        }

        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }

    private static string Format(IEnumerable<(string Text, int BreakMs, double Rate)> segs)
    {
        var sb = new StringBuilder("[");
        foreach (var (text, breakMs, rate) in segs)
        {
            sb.Append($"{{text=\"{text}\", break_ms={breakMs}, rate={rate:R}}}, ");
        }

        return sb.Append(']').ToString();
    }
}
