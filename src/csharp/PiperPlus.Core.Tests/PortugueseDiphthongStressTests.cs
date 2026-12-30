using PiperPlus.Core.Phonemize;

namespace PiperPlus.Core.Tests;

/// <summary>
/// Stress (A2) placement on Portuguese diphthongs and hiatuses, through the
/// public <see cref="PortuguesePhonemizer"/> / <see cref="EuropeanPortuguesePhonemizer"/>
/// with the real <see cref="PortugueseG2PEngine"/>.
/// <para>
/// The word lists and expected values are those of the canonical Python test
/// <c>src/python/g2p/tests/test_portuguese_diphthong_stress.py</c>, which takes
/// them from Portuguese syllabification and stress rules:
/// </para>
/// <list type="bullet">
///   <item>A falling diphthong (vowel + unstressed i/u, and the nasal
///         ãe / ão / õe) is one syllable whose nucleus is the first vowel:
///         mais -> m <b>a</b> i s, muito -> m <b>u</b> i t u, partiu -> stress on i.</item>
///   <item>i/u stay in hiatus when accented (país, saída), before nh (rainha),
///         before a nasal coda (ainda, ruim), before an l/r/z coda (Raul,
///         cair, juiz), and before the other high vowel (caiu).</item>
///   <item>An acute or circumflex accent wins over a later tilde (órgão).</item>
///   <item>Rising sequences (dia) are two syllables.</item>
/// </list>
/// <para>
/// The phoneme lists pin that moving the stress mark does not change the
/// phonemes. They spell tʃ / dʒ in IPA; this port holds them as one PUA
/// codepoint, so the expected side is mapped with
/// <see cref="PiperPhonemeConverter.MapSequence"/>.
/// </para>
/// </summary>
public sealed class PortugueseDiphthongStressTests
{
    // (word, BR phonemes, index of the phoneme that carries A2=2)
    private static readonly (string Word, string[] Phonemes, int Stress)[] S_brCases =
    [

        // falling oral diphthongs, oxytone by the default rule
        ("mais", ["m", "a", "i", "s"], 1),
        ("pai", ["p", "a", "i"], 1),
        ("teu", ["t", "e", "u"], 1),
        ("meu", ["m", "e", "u"], 1),
        ("sei", ["s", "e", "i"], 1),
        ("foi", ["f", "o", "i"], 1),
        ("dois", ["d", "o", "i", "s"], 1),
        ("fui", ["f", "u", "i"], 1),
        ("viu", ["v", "i", "u"], 1),
        ("azuis", ["a", "z", "u", "i", "s"], 2),
        ("quais", ["k", "w", "a", "i", "s"], 2),
        ("cantei", ["k", "ã", "t", "e", "i"], 3),
        ("partiu", ["p", "a", "ʁ", "tʃ", "i", "u"], 4),
        ("falou", ["f", "a", "l", "o"], 3),

        // falling diphthong in the penultimate (paroxytone) syllable
        ("muito", ["m", "u", "i", "t", "u"], 1),
        ("noite", ["n", "o", "i", "tʃ", "i"], 1),
        ("coisa", ["k", "o", "i", "z", "a"], 1),
        ("queijo", ["k", "e", "i", "ʒ", "u"], 1),
        ("praia", ["p", "ʁ", "a", "i", "a"], 2),
        ("saia", ["s", "a", "i", "a"], 1),
        ("ideia", ["i", "d", "e", "i", "a"], 2),
        ("Europa", ["e", "u", "ɾ", "o", "p", "a"], 3),

        // accented first vowel of a falling diphthong
        ("céu", ["s", "ɛ", "u"], 1),
        ("chapéu", ["ʃ", "a", "p", "ɛ", "u"], 3),
        ("herói", ["e", "ɾ", "ɔ", "i"], 2),

        // nasal diphthongs
        ("mãe", ["m", "ã", "i"], 1),
        ("pão", ["p", "ã", "u"], 1),
        ("põe", ["p", "õ", "i"], 1),
        ("órgão", ["ɔ", "ʁ", "ɡ", "ã", "u"], 0),

        // hiatus: accented i/u
        ("país", ["p", "a", "i", "s"], 2),
        ("saída", ["s", "a", "i", "d", "a"], 2),
        ("ruído", ["ʁ", "u", "i", "d", "u"], 2),

        // hiatus without an accent mark
        ("caiu", ["k", "a", "i", "u"], 2),
        ("rainha", ["ʁ", "a", "i", "ɲ", "a"], 2),
        ("ainda", ["a", "ĩ", "d", "a"], 1),
        ("ruim", ["ʁ", "u", "ĩ"], 2),
        ("Raul", ["ʁ", "a", "u", "w"], 2),
        ("cair", ["k", "a", "i", "ʁ"], 2),
        ("juiz", ["ʒ", "u", "i", "z"], 2),

        // rising sequence: two syllables
        ("dia", ["dʒ", "i", "a"], 1),
    ];

    // (word, EU phonemes, index of the phoneme that carries A2=2)
    private static readonly (string Word, string[] Phonemes, int Stress)[] S_euCases =
    [
        ("mais", ["m", "a", "i", "ʃ"], 1),
        ("teu", ["t", "e", "u"], 1),
        ("noite", ["n", "o", "i", "t", "ɨ"], 1),
        ("cantei", ["k", "ã", "t", "e", "i"], 3),
        ("pão", ["p", "ã", "u"], 1),
        ("país", ["p", "a", "i", "ʃ"], 2),
    ];

    public static TheoryData<string> BrWords() => Words(S_brCases);

    public static TheoryData<string> EuWords() => Words(S_euCases);

    [Theory]
    [MemberData(nameof(BrWords))]
    public void Brazilian_StressOnSyllableNucleus(string word)
    {
        (string _, string[] phonemes, int stress) = S_brCases.Single(c => c.Word == word);
        var phonemizer = new PortuguesePhonemizer(new PortugueseG2PEngine());

        AssertStress(word, phonemizer.PhonemizeWithProsody(word), phonemes, [stress]);
    }

    [Theory]
    [MemberData(nameof(EuWords))]
    public void European_StressOnSyllableNucleus(string word)
    {
        (string _, string[] phonemes, int stress) = S_euCases.Single(c => c.Word == word);
        var phonemizer = new EuropeanPortuguesePhonemizer(new PortugueseG2PEngine());

        AssertStress(word, phonemizer.PhonemizeWithProsody(word), phonemes, [stress]);
    }

    [Fact]
    public void StressPerWordInPhrase()
    {
        var phonemizer = new PortuguesePhonemizer(new PortugueseG2PEngine());
        string[] expected =
        [
            "m", "e", "u", " ",
            "p", "a", "i", ",", " ",
            "m", "a", "i", "s", " ",
            "m", "u", "i", "t", "u", ".",
        ];

        AssertStress(
            "Meu pai, mais muito.",
            phonemizer.PhonemizeWithProsody("Meu pai, mais muito."),
            expected,
            [1, 5, 10, 15]);
    }

    private static TheoryData<string> Words((string Word, string[] Phonemes, int Stress)[] cases)
    {
        var data = new TheoryData<string>();
        foreach ((string word, string[] _, int _) in cases)
        {
            data.Add(word);
        }

        return data;
    }

    private static void AssertStress(
        string text,
        (List<string> Tokens, List<ProsodyInfo?> Prosody) actual,
        string[] expectedPhonemes,
        int[] expectedStress)
    {
        (List<string> tokens, List<ProsodyInfo?> prosody) = actual;
        Assert.Equal(PiperPhonemeConverter.MapSequence([.. expectedPhonemes]), tokens);

        int[] stressed = [.. Enumerable.Range(0, prosody.Count).Where(i => prosody[i] is { A2: 2 })];
        Assert.True(
            expectedStress.SequenceEqual(stressed),
            $"{text}: A2=2 at [{string.Join(", ", stressed)}] " +
            $"([{string.Join(", ", stressed.Select(i => tokens[i]))}]), " +
            $"expected at [{string.Join(", ", expectedStress)}]");
    }
}
