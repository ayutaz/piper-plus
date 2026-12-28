// config.json values of the wrong JSON type through PiperConfig.LoadFromFile
// (docs/spec/inference-input-contract.toml [config_file.wrong_dtype]), for
// what the shared fixture's cases do not reach: the escaping of a map key in
// the keypath, integers past Int64, and a culture whose minus sign is not
// '-'. The expected lines are the training-side reference's
// (src/python/piper_train/ort_utils.py check_config_dtypes) for the same
// config.json text; the shared cases run in InvalidInputApiTests.

using System.Globalization;
using PiperPlus.Core.Config;

namespace PiperPlus.Core.Tests;

public sealed class ConfigDtypeCheckTests : IDisposable
{
    private readonly string _tempDir = Path.Join(Path.GetTempPath(), "piper-config-dtype-" + Guid.NewGuid().ToString("N"));

    public ConfigDtypeCheckTests() => Directory.CreateDirectory(_tempDir);

    public void Dispose() => Directory.Delete(_tempDir, recursive: true);

    /// <summary>config.json text and the reference's line for it (without the path).</summary>
    public static TheoryData<string, string> ReferenceLines() => new()
    {
        {
            """{"phoneme_id_map": {"a\"b\\\n\t\u0001\u001f\b\f\r\u3042\u2028\u007f": [true]}}""",
            "piper-plus: config: wrong-dtype (phoneme_id_map[\"a\\\"b\\\\\\n\\t\\u0001\\u001f\\b\\f\\r\u3042\u2028\u007f\"][0] is boolean, expected integer)"
        },
        {
            """{"speaker_id_map": {"\u8a71\u8005": 1.5}}""",
            "piper-plus: config: wrong-dtype (speaker_id_map[\"\u8a71\u8005\"] is number, expected integer)"
        },
        {
            """{"audio": {"sample_rate": -22050}}""",
            "piper-plus: config: out-of-range (audio.sample_rate is -22050, expected 1 to 2147483647)"
        },
        {
            """{"audio": {"hop_size": 99999999999999999999}}""",
            "piper-plus: config: out-of-range (audio.hop_size is 99999999999999999999, expected at most 2147483647)"
        },
        {
            """{"num_languages": 1e2}""",
            "piper-plus: config: wrong-dtype (num_languages is number, expected integer)"
        },
    };

    [Theory]
    [MemberData(nameof(ReferenceLines))]
    public void LoadFromFile_GivesTheReferenceLine(string configText, string line)
    {
        string path = Write(configText);
        InvalidOperationException ex = Assert.Throws<InvalidOperationException>(() => PiperConfig.LoadFromFile(path));
        Assert.Equal($"{line} [{path}]", ex.Message);
    }

    /// <summary>The line is the same in a culture whose negative sign is U+2212 and whose digits group with spaces.</summary>
    [Fact]
    public void LoadFromFile_LineDoesNotFollowTheCulture()
    {
        string path = Write("""{"language_id_map": {"ja": -2147483649}}""");
        CultureInfo saved = CultureInfo.CurrentCulture;
        try
        {
            CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("sv-SE");
            InvalidOperationException ex = Assert.Throws<InvalidOperationException>(() => PiperConfig.LoadFromFile(path));
            Assert.Equal(
                $"piper-plus: config: out-of-range (language_id_map[\"ja\"] is -2147483649, expected 0 to 2147483647) [{path}]",
                ex.Message);
        }
        finally
        {
            CultureInfo.CurrentCulture = saved;
        }
    }

    /// <summary>An integer written as -0 is 0, which the reference accepts.</summary>
    [Fact]
    public void LoadFromFile_AcceptsMinusZeroAsAnInteger()
    {
        string path = Write("""{"num_speakers": -0, "phoneme_id_map": {"_": [0]}}""");
        Assert.Equal(0, PiperConfig.LoadFromFile(path).NumSpeakers);
    }

    private string Write(string configText)
    {
        string path = Path.Join(_tempDir, Guid.NewGuid().ToString("N") + ".json");
        File.WriteAllText(path, configText);
        return path;
    }
}
