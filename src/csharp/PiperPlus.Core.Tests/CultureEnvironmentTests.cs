using System;
using System.Globalization;

namespace PiperPlus.Core.Tests;

/// <summary>
/// Guards the de-DE job of csharp-ci.yml: it sets <c>LANG</c> / <c>LC_ALL</c>
/// so that the tests (and the CLI processes they start) parse and format
/// numbers with a culture whose decimal separator is a comma, and names the
/// culture it expects in <c>PIPER_PLUS_EXPECT_CULTURE</c>. If the runner lost
/// the locale (globalization-invariant mode, a missing ICU), every test would
/// pass under the invariant culture and the job would prove nothing; this
/// test fails instead. Without the variable (every other job) it checks
/// nothing.
/// </summary>
public class CultureEnvironmentTests
{
    [Fact]
    public void CurrentCulture_IsTheOneTheJobAskedFor()
    {
        var expected = Environment.GetEnvironmentVariable("PIPER_PLUS_EXPECT_CULTURE");
        if (string.IsNullOrEmpty(expected))
        {
            return;
        }

        Assert.Equal(expected, CultureInfo.CurrentCulture.Name);
        Assert.Equal(expected, CultureInfo.CurrentUICulture.Name);

        // The point of the job: "0.8" is not this culture's way to write 0.8.
        Assert.NotEqual(".", CultureInfo.CurrentCulture.NumberFormat.NumberDecimalSeparator);
    }
}
