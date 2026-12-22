using System.IO;
using System.Linq;
using System.Text.Json;
using PiperPlus.Core.Phonemize;

namespace PiperPlus.Core.Tests;

/// <summary>
/// The Japanese question marker (EOS) is chosen from the end of the text
/// after trailing whitespace and closing punctuation are skipped.
/// <para>
/// Cases: <c>tests/fixtures/g2p/ja_question_marker_cases.json</c>, read by
/// every runtime. Spec: <c>docs/spec/japanese-question-marker-contract.toml</c>
/// (Issue #204 / #1079).
/// </para>
/// <para>
/// Regression focus: <c>元気ですか？」</c> ended as a statement (<c>$</c>)
/// because the closing bracket hid the question mark.
/// </para>
/// </summary>
public sealed class JaQuestionMarkerContractTests
{
    private static readonly Lazy<JsonDocument> S_fixture = new(() =>
    {
        string path = Path.Join(
            TextSanitizerContractTests.RepoRoot(), "tests", "fixtures", "g2p", "ja_question_marker_cases.json");
        return JsonDocument.Parse(File.ReadAllText(path));
    });

    // Cases are keyed by text; ToDictionary throws on a duplicate text.
    private static readonly Lazy<Dictionary<string, string>> S_cases = new(() =>
    {
        Dictionary<string, string> cases = S_fixture.Value.RootElement.GetProperty("cases").EnumerateArray()
            .ToDictionary(
                e => e.GetProperty("text").GetString()!,
                e => e.GetProperty("expected").GetString()!,
                StringComparer.Ordinal);
        Assert.NotEmpty(cases);
        return cases;
    });

    public static TheoryData<string> CaseTexts()
    {
        var data = new TheoryData<string>();
        foreach (string text in S_cases.Value.Keys)
        {
            data.Add(text);
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(CaseTexts))]
    public void GetQuestionType_MatchesFixture(string text)
    {
        Assert.Equal(S_cases.Value[text], PiperPhonemeConverter.GetQuestionType(text));
    }

    [Fact]
    public void Fixture_ClosingPunctuation_MatchesTextSplitter()
    {
        // The skipped set is the text splitter's closing punctuation; a
        // character added to one and not the other would split a quoted
        // question into a sentence that ends as a statement.
        char[] listed = S_fixture.Value.RootElement.GetProperty("closing_punctuation").EnumerateArray()
            .Select(e => e.GetString()!)
            .Select(s =>
            {
                Assert.Equal(1, s.Length);
                return s[0];
            })
            .ToArray();
        Assert.Equal(14, listed.Length);
        foreach (char c in listed)
        {
            Assert.True(TextSplitter.IsClosingPunctuation(c), $"U+{(int)c:X4} is not closing punctuation in TextSplitter");
        }

        // Nothing outside the listed set (in the BMP) counts as closing.
        var set = listed.ToHashSet();
        for (int cp = 0; cp <= 0xFFFF; cp++)
        {
            char c = (char)cp;
            if (!set.Contains(c))
            {
                Assert.False(TextSplitter.IsClosingPunctuation(c), $"U+{cp:X4} is closing in TextSplitter but not listed in the fixture");
            }
        }
    }
}
