using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using PiperPlus.Core.Phonemize;

namespace PiperPlus.Core.Tests;

/// <summary>
/// Language segmentation contract (Issue #1095).
/// <para>
/// Reads <c>tests/fixtures/g2p/language_segmentation_cases.json</c>, which
/// <c>scripts/regenerate_language_segmentation_fixture.py</c> builds from the
/// Python <c>_segment_text_multilingual</c>. Each case builds a
/// <see cref="UnicodeLanguageDetector"/> from <c>languages</c> and
/// <c>default_latin</c>, and <see cref="UnicodeLanguageDetector.SegmentText"/>
/// must return exactly the <c>expected</c> <c>(language, text)</c> segments.
/// </para>
/// <para>
/// Cases listed under <c>known_divergences.csharp</c> must still differ; once
/// one matches, the test fails so the entry gets removed.
/// </para>
/// </summary>
public sealed class LanguageSegmentationContractTests
{
    private const string RuntimeKey = "csharp";

    private static readonly Lazy<Fixture> S_fixture = new(LoadFixture);

    private sealed record Case(
        string Id,
        string[] Languages,
        string DefaultLatin,
        string Text,
        List<(string Lang, string Text)> Expected);

    private sealed record Fixture(List<Case> Cases, Dictionary<string, string> KnownDivergences);

    private static string RepoRoot()
    {
        DirectoryInfo? d = new(AppContext.BaseDirectory);
        for (int i = 0; i < 8 && d is not null; i++)
        {
            if (Directory.Exists(Path.Join(d.FullName, "tests", "fixtures", "g2p")))
            {
                return d.FullName;
            }

            d = d.Parent;
        }

        throw new DirectoryNotFoundException(
            "Could not locate repo root from " + AppContext.BaseDirectory);
    }

    private static Fixture LoadFixture()
    {
        string path = Path.Join(RepoRoot(), "tests", "fixtures", "g2p", "language_segmentation_cases.json");
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(path));
        JsonElement root = doc.RootElement;

        List<Case> cases = root.GetProperty("cases").EnumerateArray()
            .Select(c => new Case(
                c.GetProperty("id").GetString()!,
                c.GetProperty("languages").EnumerateArray().Select(e => e.GetString()!).ToArray(),
                c.GetProperty("default_latin").GetString()!,
                c.GetProperty("text").GetString()!,
                c.GetProperty("expected").EnumerateArray()
                    .Select(e => (e.GetProperty("language").GetString()!, e.GetProperty("text").GetString()!))
                    .ToList()))
            .ToList();

        var divergences = new Dictionary<string, string>();
        if (root.TryGetProperty("known_divergences", out JsonElement kd)
            && kd.TryGetProperty(RuntimeKey, out JsonElement mine))
        {
            foreach (JsonProperty p in mine.EnumerateObject())
            {
                divergences[p.Name] = p.Value.GetString() ?? string.Empty;
            }
        }

        return new Fixture(cases, divergences);
    }

    /// <summary>Escapes control and non-ASCII characters so failures are readable.</summary>
    private static string Show(string s)
    {
        var sb = new StringBuilder("\"");
        foreach (char c in s)
        {
            if (c is >= ' ' and <= '~' and not '"' and not '\\')
            {
                sb.Append(c);
            }
            else if (c == '"' || c == '\\')
            {
                sb.Append('\\').Append(c);
            }
            else if (char.IsControl(c) || char.IsSurrogate(c) || char.IsWhiteSpace(c))
            {
                sb.Append($"\\u{(int)c:X4}");
            }
            else
            {
                sb.Append(c);
            }
        }

        return sb.Append('"').ToString();
    }

    private static string Show(List<(string Lang, string Text)> segments) =>
        "[" + string.Join(", ", segments.Select(s => $"({s.Lang}, {Show(s.Text)})")) + "]";

    [Fact]
    public void Fixture_HasCases()
    {
        Assert.NotEmpty(S_fixture.Value.Cases);
    }

    [Fact]
    public void KnownDivergences_NameExistingCases()
    {
        Fixture f = S_fixture.Value;
        HashSet<string> ids = f.Cases.Select(c => c.Id).ToHashSet();
        List<string> unknown = f.KnownDivergences.Keys.Where(id => !ids.Contains(id)).ToList();
        Assert.True(unknown.Count == 0, $"known_divergences.{RuntimeKey} names unknown case ids: {string.Join(", ", unknown)}");
    }

    [Fact]
    public void CaseIds_AreUnique()
    {
        List<string> duplicates = S_fixture.Value.Cases
            .GroupBy(c => c.Id)
            .Where(g => g.Count() > 1)
            .Select(g => g.Key)
            .ToList();
        Assert.Empty(duplicates);
    }

    [Fact]
    public void SegmentText_MatchesFixture()
    {
        Fixture f = S_fixture.Value;
        var failures = new List<string>();

        foreach (Case c in f.Cases)
        {
            var detector = new UnicodeLanguageDetector(c.Languages, c.DefaultLatin);
            List<(string Lang, string Text)> actual = detector.SegmentText(c.Text);
            bool matches = actual.SequenceEqual(c.Expected);

            if (f.KnownDivergences.ContainsKey(c.Id))
            {
                if (matches)
                {
                    failures.Add(
                        $"{c.Id}: now matches; remove it from known_divergences.{RuntimeKey}\n" +
                        $"  input:    {Show(c.Text)}\n" +
                        $"  actual:   {Show(actual)}");
                }

                continue;
            }

            if (!matches)
            {
                failures.Add(
                    $"{c.Id}: languages=[{string.Join(",", c.Languages)}] default_latin={c.DefaultLatin}\n" +
                    $"  input:    {Show(c.Text)}\n" +
                    $"  expected: {Show(c.Expected)}\n" +
                    $"  actual:   {Show(actual)}");
            }
        }

        Assert.True(
            failures.Count == 0,
            $"{failures.Count} of {f.Cases.Count} language segmentation cases failed:\n" + string.Join("\n", failures));
    }
}
