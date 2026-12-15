using System.Text;
using System.Text.Json;
using PiperPlus.Core.Phonemize;

namespace PiperPlus.Core.Tests;

/// <summary>
/// Cross-runtime parity test: C# <see cref="CustomDictionary"/> against the
/// shared fixture <c>tests/fixtures/dictionary/apply_cases.json</c>
/// (Issue #1085).
/// <para>
/// For each case the dictionaries are written to files in order (format
/// <c>json</c>: the <c>content</c> object as <c>dict&lt;i&gt;.json</c>; format
/// <c>tsv</c>: <c>lines</c> joined with newlines as <c>dict&lt;i&gt;.tsv</c>),
/// loaded into an empty dictionary (no defaults), and applied to every input.
/// The result must equal <c>expected</c> exactly. Cases that use a format C#
/// does not read (see <c>format_support</c>) are skipped.
/// </para>
/// <para>
/// The expected text comes from the Python canonical implementation
/// (<c>src/python/g2p/piper_plus_g2p/custom_dict.py</c>); regenerate it with
/// <c>scripts/regenerate_custom_dict_fixture.py</c>.
/// </para>
/// </summary>
public sealed class CustomDictionaryContractTests
{
    private const string FixtureFileName = "apply_cases.json";

    private static string FindFixturePath()
    {
        var here = Path.GetDirectoryName(typeof(CustomDictionaryContractTests).Assembly.Location)!;
        var dir = new DirectoryInfo(here);
        while (dir != null)
        {
            var candidate = Path.Join(dir.FullName, "tests", "fixtures", "dictionary", FixtureFileName);
            if (File.Exists(candidate))
            {
                return candidate;
            }

            dir = dir.Parent;
        }

        throw new FileNotFoundException(
            "Could not locate tests/fixtures/dictionary/apply_cases.json by walking up from the test assembly.");
    }

    private static JsonElement LoadFixture()
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(FindFixturePath(), Encoding.UTF8));
        return doc.RootElement.Clone();
    }

    private static HashSet<string> CsharpFormats(JsonElement fixture)
    {
        var formats = new HashSet<string>(StringComparer.Ordinal);
        foreach (JsonProperty prop in fixture.GetProperty("format_support").EnumerateObject())
        {
            if (prop.Value.EnumerateArray().Any(r => r.GetString() == "csharp"))
            {
                formats.Add(prop.Name);
            }
        }

        return formats;
    }

    public static TheoryData<string> CaseIds()
    {
        JsonElement fixture = LoadFixture();
        return new TheoryData<string>(
            fixture.GetProperty("cases").EnumerateArray().Select(c => c.GetProperty("id").GetString()!));
    }

    [Fact]
    public void Fixture_HasSchemaVersion1AndListsCsharpForJsonAndTsv()
    {
        JsonElement fixture = LoadFixture();
        Assert.Equal(1, fixture.GetProperty("schema_version").GetInt32());
        HashSet<string> formats = CsharpFormats(fixture);
        Assert.Contains("json", formats);
        Assert.Contains("tsv", formats);
        Assert.NotEmpty(CaseIds());
    }

    [Theory]
    [MemberData(nameof(CaseIds))]
    public void Case_MatchesCanonicalExpectedText(string caseId)
    {
        JsonElement fixture = LoadFixture();
        HashSet<string> supported = CsharpFormats(fixture);
        JsonElement testCase = fixture.GetProperty("cases").EnumerateArray()
            .Single(c => c.GetProperty("id").GetString() == caseId);

        JsonElement[] dictionaries = testCase.GetProperty("dictionaries").EnumerateArray().ToArray();
        if (dictionaries.Any(d => !supported.Contains(d.GetProperty("format").GetString()!)))
        {
            return; // C# does not read one of the formats in this case.
        }

        string tempDir = Path.Join(Path.GetTempPath(), $"piper_dict_contract_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            var dict = new CustomDictionary();
            for (int i = 0; i < dictionaries.Length; i++)
            {
                JsonElement d = dictionaries[i];
                string format = d.GetProperty("format").GetString()!;
                string path;
                if (format == "json")
                {
                    path = Path.Join(tempDir, $"dict{i}.json");
                    File.WriteAllText(path, d.GetProperty("content").GetRawText(), new UTF8Encoding(false));
                }
                else
                {
                    path = Path.Join(tempDir, $"dict{i}.tsv");
                    string content = string.Join(
                        "\n", d.GetProperty("lines").EnumerateArray().Select(l => l.GetString()!));
                    File.WriteAllText(path, content, new UTF8Encoding(false));
                }

                dict.LoadDictionary(path);
            }

            var failures = new List<string>();
            foreach (JsonElement input in testCase.GetProperty("inputs").EnumerateArray())
            {
                string text = input.GetProperty("text").GetString()!;
                string expected = input.GetProperty("expected").GetString()!;
                string actual = dict.ApplyToText(text);
                if (actual != expected)
                {
                    failures.Add($"[{caseId}] text={text} expected={expected} actual={actual}");
                }
            }

            Assert.True(failures.Count == 0, string.Join("\n", failures));
        }
        finally
        {
            try
            {
                Directory.Delete(tempDir, recursive: true);
            }
            catch (IOException ex)
            {
                Console.Error.WriteLine($"[Test cleanup] {ex.Message}");
            }
        }
    }
}
