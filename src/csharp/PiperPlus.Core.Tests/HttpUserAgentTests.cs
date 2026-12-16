using System.Text.RegularExpressions;
using PiperPlus.Core.Config;

namespace PiperPlus.Core.Tests;

/// <summary>
/// The User-Agent sent by <see cref="ModelManager"/> and
/// <see cref="DictionaryManager"/> carries the PiperPlus.Core package version
/// (the csproj <c>&lt;Version&gt;</c>), not a fixed string.
/// </summary>
public sealed class HttpUserAgentTests
{
    [Fact]
    public void UserAgentCarriesTheCsprojVersion()
    {
        string csproj = File.ReadAllText(Path.Join(
            ModelNoticeTests.RepoRoot(), "src", "csharp", "PiperPlus.Core", "PiperPlus.Core.csproj"));
        string version = Regex.Match(csproj, "<Version>([^<]+)</Version>").Groups[1].Value.Trim();
        Assert.False(string.IsNullOrEmpty(version));

        Assert.Equal($"PiperPlus/{version}", HttpUserAgent.Value);
    }
}
