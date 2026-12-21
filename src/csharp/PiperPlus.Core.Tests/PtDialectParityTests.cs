using System.IO;
using System.Text.Json;
using PiperPlus.Core.Phonemize;

namespace PiperPlus.Core.Tests;

/// <summary>
/// Portuguese BR / EU dialect parity (<c>docs/spec/pt-dialect-contract.toml</c>).
/// <para>
/// Reads <c>tests/fixtures/g2p/pt_dialect_parity.json</c>, the tokens the
/// canonical Python <c>PortuguesePhonemizer</c> gives for each word under BR and
/// EU. Every runtime has the same test. The fixture spells the affricates
/// <c>tʃ</c> / <c>dʒ</c> in IPA; this port holds them as one PUA codepoint,
/// which the EU rules must still treat as a consonant (estilo, altitude).
/// </para>
/// </summary>
public sealed class PtDialectParityTests
{
    private static readonly Lazy<List<(string Phenomenon, string Word, string[] Br, string[] Eu)>> S_examples =
        new(LoadExamples);

    public static TheoryData<string> Words()
    {
        var data = new TheoryData<string>();
        foreach ((string _, string word, string[] _, string[] _) in S_examples.Value)
        {
            data.Add(word);
        }

        return data;
    }

    [Fact]
    public void Fixture_HasExamples()
    {
        Assert.NotEmpty(S_examples.Value);
    }

    [Theory]
    [MemberData(nameof(Words))]
    public void BrazilianPhonemizer_MatchesFixture(string word)
    {
        (string phenomenon, string _, string[] br, string[] _) = Find(word);
        var phonemizer = new PortuguesePhonemizer(new PortugueseG2PEngine());

        Assert.True(
            PiperPhonemeConverter.MapSequence([.. br]).SequenceEqual(phonemizer.Phonemize(word)),
            $"BR drift on {phenomenon} / {word}: got [{string.Join(", ", phonemizer.Phonemize(word))}]");
    }

    [Theory]
    [MemberData(nameof(Words))]
    public void EuropeanPhonemizer_MatchesFixture(string word)
    {
        (string phenomenon, string _, string[] _, string[] eu) = Find(word);
        var phonemizer = new EuropeanPortuguesePhonemizer(new PortugueseG2PEngine());

        Assert.True(
            PiperPhonemeConverter.MapSequence([.. eu]).SequenceEqual(phonemizer.Phonemize(word)),
            $"EU drift on {phenomenon} / {word}: got [{string.Join(", ", phonemizer.Phonemize(word))}]");
    }

    private static (string Phenomenon, string Word, string[] Br, string[] Eu) Find(string word) =>
        S_examples.Value.Single(e => e.Word == word);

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

    private static List<(string Phenomenon, string Word, string[] Br, string[] Eu)> LoadExamples()
    {
        string path = Path.Join(RepoRoot(), "tests", "fixtures", "g2p", "pt_dialect_parity.json");
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(path));
        var examples = new List<(string, string, string[], string[])>();
        foreach (JsonElement testCase in doc.RootElement.GetProperty("test_cases").EnumerateArray())
        {
            string phenomenon = testCase.GetProperty("phenomenon").GetString()!;
            foreach (JsonElement ex in testCase.GetProperty("examples").EnumerateArray())
            {
                examples.Add((
                    phenomenon,
                    ex.GetProperty("word").GetString()!,
                    ex.GetProperty("br").EnumerateArray().Select(t => t.GetString()!).ToArray(),
                    ex.GetProperty("eu").EnumerateArray().Select(t => t.GetString()!).ToArray()));
            }
        }

        return examples;
    }
}
