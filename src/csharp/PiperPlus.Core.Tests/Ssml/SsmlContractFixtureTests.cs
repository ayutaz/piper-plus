using System.Globalization;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using PiperPlus.Core.Ssml;

namespace PiperPlus.Core.Tests.Ssml;

/// <summary>
/// SSML contract parity test (C# runtime, Issues #1091 and #1080).
///
/// Loads tests/fixtures/ssml/contract.json from the repository (no copy) and
/// checks <see cref="SsmlParser"/> against its constants
/// (<c>break_time.max_ms</c>, <c>prosody_rate.max_rate</c>,
/// <c>size_limit.max_code_points</c>, <c>whitespace.code_points</c>,
/// <c>number.grammar</c>, <c>segment_defaults</c>, <c>walk_semantics</c>),
/// then parses every entry of <c>cases</c> and <c>size_cases</c> and compares
/// the result with the expected output of the Python canonical parser. Every
/// case must match: there are no runtime-specific exceptions.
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

    public static TheoryData<string> Cultures => new() { "en-US", "de-DE", "fr-FR", "ja-JP" };

    private static void WithCulture(string cultureName, Action action)
    {
        CultureInfo originalCulture = CultureInfo.CurrentCulture;
        CultureInfo originalUiCulture = CultureInfo.CurrentUICulture;
        try
        {
            var culture = new CultureInfo(cultureName);
            CultureInfo.CurrentCulture = culture;
            CultureInfo.CurrentUICulture = culture;
            action();
        }
        finally
        {
            CultureInfo.CurrentCulture = originalCulture;
            CultureInfo.CurrentUICulture = originalUiCulture;
        }
    }

    /// <summary>
    /// Every case gives the canonical output whatever the current culture is
    /// (under de-DE "1.5s" used to be 15 s; Issue #1080). The culture is set
    /// here, so the test fails on any OS.
    /// </summary>
    [Theory]
    [MemberData(nameof(Cultures))]
    public void Cases_AllMatchCanonicalOutput(string cultureName)
    {
        WithCulture(cultureName, () => AssertAllCasesMatch("cases", MinCases));
    }

    /// <summary>
    /// <c>xml_cases</c>: well-formedness and XML details (comments, CDATA,
    /// entities, namespaces, duplicate attributes, PIs, DOCTYPE, text after
    /// the root, ...) decided as Python's ElementTree does; input that is not
    /// well-formed takes the tag-stripping fallback (Issue #1080).
    /// </summary>
    [Fact]
    public void XmlCases_AllMatchCanonicalOutput()
    {
        AssertAllCasesMatch("xml_cases", 1);
    }

    private static void AssertAllCasesMatch(string key, int minCases)
    {
        JsonElement cases = LoadFixture().GetProperty(key);
        var count = cases.GetArrayLength();
        Assert.True(count >= minCases, $"fixture '{key}' has only {count} entries (expected >= {minCases})");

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

    // ------------------------------------------------------------------
    // Constants of #1080: ceilings, size limit, whitespace, number grammar
    // ------------------------------------------------------------------
    [Fact]
    public void BreakTime_MaxMs_ClampsEachBreak()
    {
        JsonElement bt = LoadFixture().GetProperty("break_time");
        var maxMs = bt.GetProperty("max_ms").GetInt32();
        Assert.Equal("clamp", bt.GetProperty("over_max").GetString());

        int parserMaxMs = SsmlParser.MaxBreakMs;
        Assert.Equal(maxMs, parserMaxMs);
        Assert.Equal(maxMs - 1, SsmlParser.ParseBreakTime($"{maxMs - 1}ms"));
        Assert.Equal(maxMs, SsmlParser.ParseBreakTime($"{maxMs}ms"));
        Assert.Equal(maxMs, SsmlParser.ParseBreakTime($"{maxMs + 1}"));
        Assert.Equal(maxMs, SsmlParser.ParseBreakTime("3600s"));
        Assert.Equal(maxMs, SsmlParser.ParseBreakTime(new string('9', 400) + "ms")); // +inf

        // The ceiling is per break: three long breaks are three clamped
        // breaks, not an error.
        List<SsmlSegment> segs = SsmlParser.Parse(
            "<speak>a<break time=\"90s\"/>b<break time=\"90s\"/>c<break time=\"90s\"/>d</speak>");
        Assert.Equal(3, segs.Count(s => s.Text.Length == 0));
        Assert.All(segs.Where(s => s.Text.Length == 0), s => Assert.Equal(maxMs, s.BreakMs));
    }

    [Fact]
    public void BreakTime_EmptyValue_IsZeroAndWinsOverStrength()
    {
        JsonElement bt = LoadFixture().GetProperty("break_time");
        var emptyMs = bt.GetProperty("empty_value_ms").GetInt32();

        Assert.Equal(emptyMs, SsmlParser.ParseBreakTime(string.Empty));

        // A present time attribute wins over strength, even when empty.
        List<SsmlSegment> segs = SsmlParser.Parse("<speak>a<break time=\"\" strength=\"strong\"/>b</speak>");
        var breakMs = segs.Where(s => s.Text.Length == 0).Select(s => s.BreakMs).DefaultIfEmpty(0).Single();
        Assert.Equal(emptyMs, breakMs);
    }

    [Fact]
    public void ProsodyRate_MaxRate_ClampsAndNonFiniteFallsBack()
    {
        JsonElement pr = LoadFixture().GetProperty("prosody_rate");
        var maxRate = pr.GetProperty("max_rate").GetDouble();
        var defaultRate = pr.GetProperty("default_rate").GetDouble();

        double parserMaxRate = SsmlParser.MaxRate;
        Assert.Equal(maxRate, parserMaxRate, RateTolerance);
        Assert.Equal(maxRate, SsmlParser.ParseRate("10"), RateTolerance);
        Assert.Equal(maxRate, SsmlParser.ParseRate("1%"), RateTolerance);
        Assert.Equal(maxRate, SsmlParser.ParseRate("0.0000001%"), RateTolerance);
        Assert.Equal(defaultRate, SsmlParser.ParseRate(new string('9', 400)), RateTolerance); // +inf is not finite
        Assert.Equal(defaultRate, SsmlParser.ParseRate("-1"), RateTolerance);
        Assert.Equal(defaultRate, SsmlParser.ParseRate("inf"), RateTolerance);
        Assert.Equal(defaultRate, SsmlParser.ParseRate("nan"), RateTolerance);
        Assert.Equal(1.0, SsmlParser.ParseRate("100%"), RateTolerance);
    }

    [Fact]
    public void Number_Grammar_DecidesWhatParses()
    {
        JsonElement number = LoadFixture().GetProperty("number");
        Assert.True(number.GetProperty("locale_independent").GetBoolean());
        Assert.Equal("+inf", number.GetProperty("overflow").GetString());
        var grammar = new Regex(number.GetProperty("grammar").GetString()!, RegexOptions.CultureInvariant);

        string[] samples =
        [
            "0", "1", "1.5", ".5", "5.", "+3", "-3", "007", "250.75", "1e3", "1E3", "inf", "Infinity",
            "nan", "NaN", "1_000", "\uFF11\uFF12", "1 0", "0x10", string.Empty, ".", "+", "-", "1,5", "1.5.5",
            "\u0661", "+-1", "1.", "-.5",
        ];
        foreach (var sample in samples)
        {
            // Bare numbers are milliseconds; "s" multiplies by 1000.
            var expected = 0;
            if (grammar.IsMatch(sample))
            {
                var ms = double.Parse(sample, NumberStyles.Float, CultureInfo.InvariantCulture);
                if (ms >= SsmlParser.MaxBreakMs)
                {
                    expected = SsmlParser.MaxBreakMs;
                }
                else if (ms > 0)
                {
                    expected = (int)ms;
                }
            }

            Assert.True(
                expected == SsmlParser.ParseBreakTime(sample),
                $"break time '{sample}': expected {expected}, got {SsmlParser.ParseBreakTime(sample)}");
        }
    }

    [Fact]
    public void Whitespace_CodePoints_AreTheSkippedAndTrimmedSet()
    {
        JsonElement ws = LoadFixture().GetProperty("whitespace");
        Assert.Equal("White_Space", ws.GetProperty("property").GetString());
        var set = ws.GetProperty("code_points").EnumerateArray().Select(e => e.GetInt32()).ToHashSet();
        Assert.Equal(25, set.Count);

        for (var cp = 0; cp <= 0xFFFF; cp++)
        {
            if (cp is >= 0xD800 and <= 0xDFFF)
            {
                continue;
            }

            var ch = ((char)cp).ToString();
            var expected = set.Contains(cp);
            if (expected != SsmlParser.IsUnicodeWhiteSpace((char)cp))
            {
                Assert.Fail($"IsUnicodeWhiteSpace(U+{cp:X4}) should be {expected}");
            }

            if (expected != SsmlParser.IsSsml(ch + "<speak>x</speak>"))
            {
                Assert.Fail($"IsSsml with leading U+{cp:X4} should be {expected}");
            }

            // Attribute values are trimmed of the same set.
            if ((expected ? 5 : 0) != SsmlParser.ParseBreakTime(ch + "5ms" + ch))
            {
                Assert.Fail($"ParseBreakTime trimming U+{cp:X4} should be {expected}");
            }
        }
    }

    [Fact]
    public void Whitespace_LeadingNonXmlSpace_IsRemovedBeforeXmlParsing()
    {
        JsonElement ws = LoadFixture().GetProperty("whitespace");
        foreach (var cp in ws.GetProperty("code_points").EnumerateArray().Select(e => e.GetInt32()))
        {
            var ch = ((char)cp).ToString();
            List<SsmlSegment> segs = SsmlParser.Parse(ch + ch + "<speak>a<break time=\"100ms\"/>b</speak>");
            Assert.True(
                segs.Count == 3 && segs[0].Text == "a" && segs[1].BreakMs == 100 && segs[2].Text == "b",
                $"leading U+{cp:X4}: got {Format(segs.Select(s => (s.Text, s.BreakMs, (double)s.Rate)))}");
        }
    }

    [Fact]
    public void SegmentDefaults_MatchContract()
    {
        JsonElement fixture = LoadFixture();
        JsonElement defaults = fixture.GetProperty("segment_defaults");
        var text = defaults.GetProperty("text").GetString()!;
        var breakMs = defaults.GetProperty("break_ms").GetInt32();
        var rate = defaults.GetProperty("rate").GetDouble();

        var segment = new SsmlSegment(text);
        Assert.Equal(text, segment.Text);
        Assert.Equal(breakMs, segment.BreakMs);
        Assert.Equal(rate, segment.Rate, RateTolerance);

        // walk_semantics.empty_result_replacement: an SSML document with no
        // output gives one segment with the defaults.
        Assert.Equal(
            "single empty segment",
            fixture.GetProperty("walk_semantics").GetProperty("empty_result_replacement").GetString());
        SsmlSegment only = Assert.Single(SsmlParser.Parse("<speak></speak>"));
        Assert.Equal(text, only.Text);
        Assert.Equal(breakMs, only.BreakMs);
        Assert.Equal(rate, only.Rate, RateTolerance);
    }

    [Fact]
    public void WalkSemantics_MatchContract()
    {
        JsonElement walk = LoadFixture().GetProperty("walk_semantics");

        Assert.True(walk.GetProperty("tail_inherits_parent_rate").GetBoolean());
        List<SsmlSegment> tail = SsmlParser.Parse("<speak><prosody rate=\"slow\">a</prosody>b</speak>");
        Assert.Equal(2, tail.Count);
        Assert.Equal(1.25, tail[0].Rate, RateTolerance);
        Assert.Equal(1.0, tail[1].Rate, RateTolerance);

        Assert.True(walk.GetProperty("merge_drops_empty_zero_break").GetBoolean());
        List<SsmlSegment> merged = SsmlParser.Parse("<speak>a<break time=\"0ms\"/>b<break time=\"5ms\"/></speak>");
        Assert.Equal(3, merged.Count);
        Assert.Equal(5, merged[2].BreakMs);

        Assert.True(walk.GetProperty("strip_xml_namespace_for_tag_match").GetBoolean());
        List<SsmlSegment> ns = SsmlParser.Parse(
            "<speak xmlns=\"http://www.w3.org/2001/10/synthesis\">a<break time=\"100ms\"/>"
            + "<prosody rate=\"fast\">b</prosody></speak>");
        Assert.Equal(3, ns.Count);
        Assert.Equal(100, ns[1].BreakMs);
        Assert.Equal(0.8, ns[2].Rate, RateTolerance);
    }

    [Fact]
    public void SizeLimit_MatchesContract()
    {
        JsonElement sl = LoadFixture().GetProperty("size_limit");
        int parserMax = SsmlParser.MaxSsmlCodePoints;
        Assert.Equal(sl.GetProperty("max_code_points").GetInt32(), parserMax);
        Assert.Equal("unicode_code_points", sl.GetProperty("unit").GetString());
        Assert.Equal("ssml_input_only", sl.GetProperty("applies_to").GetString());
        Assert.Equal("error", sl.GetProperty("on_exceed").GetString());
    }

    [Fact]
    public void SizeCases_AllMatchContract()
    {
        JsonElement sizeCases = LoadFixture().GetProperty("size_cases");
        Assert.True(sizeCases.GetArrayLength() > 0, "fixture 'size_cases' is empty");

        var failures = new List<string>();
        foreach (JsonElement c in sizeCases.EnumerateArray())
        {
            var id = c.GetProperty("id").GetString()!;
            JsonElement parts = c.GetProperty("ssml_parts");
            var body = string.Concat(Enumerable.Repeat(
                parts.GetProperty("repeat").GetString()!, parts.GetProperty("count").GetInt32()));
            var input = parts.GetProperty("prefix").GetString() + body + parts.GetProperty("suffix").GetString();
            var error = c.GetProperty("error").GetBoolean();

            List<SsmlSegment>? segs = null;
            Exception? thrown = null;
            try
            {
                segs = SsmlParser.Parse(input);
            }
            catch (Exception ex)
            {
                thrown = ex;
            }

            if (error)
            {
                if (thrown is not ArgumentException)
                {
                    failures.Add($"[{id}] expected ArgumentException, got {thrown?.GetType().Name ?? "no exception"}");
                }

                continue;
            }

            if (thrown is not null)
            {
                failures.Add($"[{id}] unexpected {thrown.GetType().Name}: {thrown.Message}");
            }
            else if (segs!.Count != 1 || segs[0].Text != body || segs[0].BreakMs != 0
                     || Math.Abs(segs[0].Rate - 1.0) > RateTolerance)
            {
                failures.Add($"[{id}] expected one segment with the {body.Length}-unit body, got {segs.Count} segment(s)");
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
