using System.IO;
using System.Text;
using System.Text.Json;
using PiperPlus.Core.Inference;
using PiperPlus.Core.Phonemize;
using PiperPlus.Core.Ssml;

namespace PiperPlus.Core.Tests.Ssml;

/// <summary>
/// SSML envelope contract (Issue #1080, <c>[ssml_envelope]</c> in
/// docs/spec/ssml-contract.toml). Reads <c>envelope_cases</c> from
/// tests/fixtures/ssml/contract.json and passes each text through the
/// production sentence splitter, <see cref="TextSplitter.SplitSentences"/>:
/// an envelope comes back as one unit, anything else is split into its two
/// sentences. The short-text strategy (Strategy C) uses the detection rule
/// (<see cref="SsmlParser.IsSsml"/>) instead.
/// </summary>
public class SsmlEnvelopeContractTests
{
    private static readonly JsonElement Fixture = LoadFixture();

    private static JsonElement LoadFixture()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null)
        {
            var candidate = Path.Join(dir.FullName, "tests", "fixtures", "ssml", "contract.json");
            if (File.Exists(candidate))
            {
                using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(candidate));
                return doc.RootElement.Clone();
            }

            dir = dir.Parent;
        }

        throw new FileNotFoundException("Could not locate tests/fixtures/ssml/contract.json");
    }

    private static HashSet<int> WhiteSpace() =>
        Fixture.GetProperty("whitespace").GetProperty("code_points")
            .EnumerateArray().Select(e => e.GetInt32()).ToHashSet();

    private static string TrimWhiteSpace(string text)
    {
        HashSet<int> ws = WhiteSpace();
        var start = 0;
        var end = text.Length;
        while (start < end && ws.Contains(text[start]))
        {
            start++;
        }

        while (end > start && ws.Contains(text[end - 1]))
        {
            end--;
        }

        return text[start..end];
    }

    public static TheoryData<string> EnvelopeCaseIds()
    {
        var ids = new TheoryData<string>();
        foreach (JsonElement c in Fixture.GetProperty("envelope_cases").EnumerateArray())
        {
            ids.Add(c.GetProperty("id").GetString()!);
        }

        return ids;
    }

    private static (string Text, bool WholeUnit) GetCase(string id)
    {
        foreach (JsonElement c in Fixture.GetProperty("envelope_cases").EnumerateArray())
        {
            if (c.GetProperty("id").GetString() == id)
            {
                return (c.GetProperty("text").GetString()!, c.GetProperty("whole_unit").GetBoolean());
            }
        }

        throw new KeyNotFoundException($"envelope_cases has no case {id}");
    }

    [Fact]
    public void EnvelopeContract_MatchesFixture()
    {
        JsonElement env = Fixture.GetProperty("ssml_envelope");
        Assert.Equal("whitespace", env.GetProperty("leading").GetString());
        Assert.Equal("<speak", env.GetProperty("prefix").GetString());
        Assert.True(env.GetProperty("case_sensitive").GetBoolean());
        Assert.True(env.GetProperty("tag_name_boundary_required").GetBoolean());
        Assert.Equal("whitespace, '>' or '/'", env.GetProperty("tag_name_boundary").GetString());
        Assert.True(Fixture.GetProperty("envelope_cases").GetArrayLength() > 0);
    }

    [Theory]
    [MemberData(nameof(EnvelopeCaseIds))]
    public void SplitSentences_KeepsEnvelopeAsOneUnit(string id)
    {
        var (text, wholeUnit) = GetCase(id);

        List<string> sentences = TextSplitter.SplitSentences(text);

        if (wholeUnit)
        {
            string only = Assert.Single(sentences);
            Assert.Equal(TrimWhiteSpace(text), TrimWhiteSpace(only));
        }
        else
        {
            Assert.True(sentences.Count >= 2, $"[{id}] expected the two sentences, got {sentences.Count} unit(s)");
        }
    }

    [Theory]
    [MemberData(nameof(EnvelopeCaseIds))]
    public void EnvelopeHelper_MatchesFixture(string id)
    {
        var (text, wholeUnit) = GetCase(id);
        Assert.Equal(wholeUnit, SsmlParser.IsSsmlEnvelope(text));
    }

    [Theory]
    [MemberData(nameof(EnvelopeCaseIds))]
    public void ShortText_UsesDetectionNotEnvelope(string id)
    {
        // Strategy C leaves SSML alone, but it decides with the detection
        // rule ([detection]), not with the envelope check: "<speaker>" is
        // plain short text there (#1092). The fixture texts are longer than
        // the short-text threshold, so check with a short body.
        var (text, _) = GetCase(id);
        var shortText = text.Replace("A. B.", "hi", StringComparison.Ordinal);
        var detection = new System.Text.RegularExpressions.Regex(
            Fixture.GetProperty("detection").GetProperty("regex").GetString()!,
            System.Text.RegularExpressions.RegexOptions.Singleline);

        // Plain text is short when it has at most ShortTextChars
        // non-whitespace code points.
        var isSsml = detection.IsMatch(shortText);
        var plainIsShort = shortText.EnumerateRunes().Count(r => !Rune.IsWhiteSpace(r))
            <= ShortTextProcessor.ShortTextChars;
        var expectedShort = !isSsml && plainIsShort;
        Assert.True(
            expectedShort == ShortTextProcessor.IsShortPlainText(shortText),
            $"[{id}] Strategy C on '{shortText}': detection says {(isSsml ? "SSML" : "plain text")}");
        Assert.Equal(!expectedShort, ShortTextProcessor.WrapShortTextWithBreaks(shortText) == shortText);
    }

    [Theory]
    [InlineData("<speak>", true)]
    [InlineData("<speak/>", true)]
    [InlineData("<speak/ >", true)]
    [InlineData("<speak\u2028>hi", true)]
    [InlineData("<speaker>", false)]
    [InlineData("<speak", false)]
    [InlineData("<speak-x>", false)]
    [InlineData("<speak\u3000>hi", true)]
    [InlineData("\u3000<speak\t>hi", true)]
    [InlineData("<SPEAK>hi", false)]
    [InlineData("<Speak>hi", false)]
    [InlineData("\uFEFF<speak>hi", false)]
    [InlineData("x<speak>hi", false)]
    [InlineData("", false)]
    public void EnvelopeHelper_TagNameBoundary(string text, bool expected)
    {
        // [ssml_envelope]: the lowercase "<speak" after leading White_Space,
        // and the tag name ends there: White_Space, ">" or "/" follows.
        // "<speaker>" and a bare "<speak" are plain text.
        Assert.Equal(expected, SsmlParser.IsSsmlEnvelope(text));
    }
}
