using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;
using System.Xml.Linq;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;

namespace PiperPlus.Core.Ssml;

/// <summary>
/// Parser for a basic subset of SSML (Speech Synthesis Markup Language).
/// <para>
/// Supports:
/// <list type="bullet">
///   <item><c>&lt;speak&gt;</c> root element</item>
///   <item><c>&lt;break time="500ms"/&gt;</c> or <c>&lt;break time="1s"/&gt;</c> for silence</item>
///   <item><c>&lt;break strength="medium"/&gt;</c> for predefined silence durations</item>
///   <item><c>&lt;prosody rate="slow"&gt;text&lt;/prosody&gt;</c> for speech rate control</item>
/// </list>
/// </para>
/// <para>
/// Unknown tags are gracefully degraded by extracting their text content.
/// XML syntax errors cause a fallback to plain-text processing.
/// </para>
/// <para>
/// The rules follow <c>docs/spec/ssml-contract.toml</c> and are shared with
/// every runtime (Issue #1080): numbers are strict decimals read with
/// <see cref="CultureInfo.InvariantCulture"/>, one break lasts at most
/// <see cref="MaxBreakMs"/>, a rate is clamped to <see cref="MaxRate"/>,
/// leading whitespace is the Unicode White_Space set, and an SSML input
/// longer than <see cref="MaxSsmlCodePoints"/> code points is rejected.
/// </para>
/// </summary>
public static partial class SsmlParser
{
    private static readonly ILogger Logger =
        NullLoggerFactory.Instance.CreateLogger("SsmlParser");

    /// <summary>
    /// Predefined break strength levels (W3C SSML spec) mapped to milliseconds.
    /// </summary>
    internal static readonly Dictionary<string, int> BreakStrengthMs = new(StringComparer.OrdinalIgnoreCase)
    {
        ["none"] = 0,
        ["x-weak"] = 100,
        ["weak"] = 200,
        ["medium"] = 400,
        ["strong"] = 700,
        ["x-strong"] = 1000,
    };

    /// <summary>
    /// Named prosody rate values mapped to length-scale multipliers.
    /// </summary>
    /// <para>
    /// Looked up with the ASCII-lowercased value (ordinal), so
    /// <c>"SLOW"</c> matches but a non-ASCII look-alike does not.
    /// </para>
    internal static readonly Dictionary<string, float> RateNames = new(StringComparer.Ordinal)
    {
        ["x-slow"] = 1.5f,
        ["slow"] = 1.25f,
        ["medium"] = 1.0f,
        ["fast"] = 0.8f,
        ["x-fast"] = 0.6f,
    };

    /// <summary>
    /// One <c>&lt;break&gt;</c> lasts at most this long; a longer one is
    /// clamped. The ceiling is per break, not on the total (Issue #1080).
    /// </summary>
    internal const int MaxBreakMs = 60_000;

    /// <summary>
    /// A <c>&lt;prosody rate&gt;</c> length_scale above this is clamped; a
    /// non-positive or non-finite one becomes 1.0 (Issue #1080).
    /// </summary>
    internal const double MaxRate = 5.0;

    /// <summary>
    /// An SSML input longer than this many Unicode code points is rejected by
    /// <see cref="Parse"/> with an <see cref="ArgumentException"/>, to bound
    /// XML parsing work. Plain text is not checked (Issue #1080).
    /// </summary>
    internal const int MaxSsmlCodePoints = 100_000;

    // Strict decimal: optional sign, ASCII digits, optional fraction. No
    // exponent, "inf" / "nan", "_", full-width digits or inner whitespace.
    // \z, not $: .NET's $ also matches before a final "\n".
    [GeneratedRegex(@"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)\z", RegexOptions.CultureInvariant)]
    private static partial Regex NumberRegex();

    /// <summary>
    /// Return <c>true</c> if <paramref name="text"/> looks like an SSML document:
    /// after any number of leading Unicode White_Space characters it starts
    /// with <c>&lt;speak</c> (case-sensitive) followed by a White_Space
    /// character or <c>&gt;</c> (<c>[detection]</c> in the SSML contract).
    /// <c>&lt;speaker&gt;</c>, <c>&lt;speak/&gt;</c> and a bare <c>&lt;speak</c>
    /// are not SSML. The short-text strategy (Strategy C) uses this check.
    /// </summary>
    /// <returns><c>true</c> for SSML input.</returns>
    public static bool IsSsml(string text)
    {
        if (string.IsNullOrEmpty(text))
        {
            return false;
        }

        var start = SkipLeadingWhiteSpace(text);
        if (!text.AsSpan(start).StartsWith("<speak", StringComparison.Ordinal))
        {
            return false;
        }

        var next = start + "<speak".Length;
        return next < text.Length && (IsUnicodeWhiteSpace(text[next]) || text[next] == '>');
    }

    /// <summary>
    /// Whether sentence splitting hands <paramref name="text"/> on as one SSML
    /// unit (<c>[ssml_envelope]</c> in the SSML contract, Issue #1080): after
    /// leading Unicode White_Space it starts with the lowercase
    /// <c>&lt;speak</c> and the tag name ends there: a White_Space character,
    /// <c>&gt;</c> or <c>/</c> follows. <c>&lt;speaker&gt;</c>, a bare
    /// <c>&lt;speak</c> and <c>&lt;SPEAK&gt;</c> are plain text. Looser than
    /// <see cref="IsSsml"/>, which does not take <c>/</c>.
    /// <see cref="Phonemize.TextSplitter"/> uses this check; the short-text
    /// strategy uses <see cref="IsSsml"/>.
    /// </summary>
    /// <param name="text">Input text.</param>
    /// <returns><c>true</c> when the input is one SSML unit.</returns>
    internal static bool IsSsmlEnvelope(string text)
    {
        if (string.IsNullOrEmpty(text))
        {
            return false;
        }

        var start = SkipLeadingWhiteSpace(text);
        if (!text.AsSpan(start).StartsWith("<speak", StringComparison.Ordinal))
        {
            return false;
        }

        var next = start + "<speak".Length;
        return next < text.Length && (IsUnicodeWhiteSpace(text[next]) || text[next] is '>' or '/');
    }

    /// <summary>
    /// Whether <paramref name="c"/> has the Unicode White_Space property
    /// (25 code points, <c>[whitespace]</c> in the SSML contract). U+FEFF and
    /// U+001C..U+001F are not White_Space.
    /// </summary>
    /// <param name="c">The character.</param>
    /// <returns><c>true</c> for a White_Space character.</returns>
    internal static bool IsUnicodeWhiteSpace(char c) => c is
        (>= '\u0009' and <= '\u000D') or ' ' or '\u0085' or '\u00A0' or '\u1680'
        or (>= '\u2000' and <= '\u200A') or '\u2028' or '\u2029' or '\u202F' or '\u205F' or '\u3000';

    private static int SkipLeadingWhiteSpace(string text)
    {
        var start = 0;
        while (start < text.Length && IsUnicodeWhiteSpace(text[start]))
        {
            start++;
        }

        return start;
    }

    private static string TrimWhiteSpace(string text)
    {
        var start = SkipLeadingWhiteSpace(text);
        var end = text.Length;
        while (end > start && IsUnicodeWhiteSpace(text[end - 1]))
        {
            end--;
        }

        return text[start..end];
    }

    private static string AsciiLower(string text)
    {
        return string.Create(text.Length, text, static (span, source) =>
        {
            for (var i = 0; i < source.Length; i++)
            {
                var c = source[i];
                span[i] = c is >= 'A' and <= 'Z' ? (char)(c + ('a' - 'A')) : c;
            }
        });
    }

    /// <summary>
    /// Count Unicode code points: a surrogate pair is one, a lone surrogate
    /// is one.
    /// </summary>
    private static int CountCodePoints(string text)
    {
        // A lone surrogate is enumerated as U+FFFD and counts as one.
        var count = 0;
        foreach (Rune _ in text.EnumerateRunes())
        {
            count++;
        }

        return count;
    }

    /// <summary>
    /// Parse a strict decimal number (<c>[number]</c> in the SSML contract)
    /// as binary64, culture-invariantly. A number too long for binary64 is
    /// +/-infinity.
    /// </summary>
    private static bool TryParseNumber(string text, out double value)
    {
        if (!NumberRegex().IsMatch(text))
        {
            value = 0;
            return false;
        }

        return double.TryParse(
            text,
            NumberStyles.AllowLeadingSign | NumberStyles.AllowDecimalPoint,
            CultureInfo.InvariantCulture,
            out value);
    }

    /// <summary>
    /// Parse an SSML string into a list of <see cref="SsmlSegment"/>.
    /// <para>
    /// If <paramref name="ssmlText"/> is not valid XML the entire string is
    /// returned as a single plain-text segment (graceful fallback).
    /// </para>
    /// </summary>
    /// <param name="ssmlText">SSML markup or plain text.</param>
    /// <returns>Ordered segments ready for phonemization.</returns>
    /// <exception cref="ArgumentException">
    /// <paramref name="ssmlText"/> is SSML longer than
    /// <see cref="MaxSsmlCodePoints"/> Unicode code points.
    /// </exception>
    public static List<SsmlSegment> Parse(string ssmlText)
    {
        if (!IsSsml(ssmlText))
        {
            // Plain text -- return as a single segment.
            return [new SsmlSegment(ssmlText)];
        }

        if (ssmlText.Length > MaxSsmlCodePoints)
        {
            var codePoints = CountCodePoints(ssmlText);
            if (codePoints > MaxSsmlCodePoints)
            {
                throw new ArgumentException(
                    $"SSML input too large: {codePoints} code points (max: {MaxSsmlCodePoints})",
                    nameof(ssmlText));
            }
        }

        XDocument doc;
        try
        {
            // Leading U+3000 / U+00A0 / U+0085 etc. pass detection but are
            // not XML whitespace, so they are removed before XML parsing.
            doc = XDocument.Parse(ssmlText[SkipLeadingWhiteSpace(ssmlText)..]);
        }
        catch (System.Xml.XmlException)
        {
            return Fallback(ssmlText);
        }

        if (doc.Root is null)
        {
            return [new SsmlSegment(ssmlText)];
        }

        // Python's ElementTree (expat) rejects an element in the reserved
        // "xmlns" prefix (<xmlns:break/>); System.Xml accepts it.
        if (doc.Root.DescendantsAndSelf().Any(e => e.Name.NamespaceName == XmlnsNamespace))
        {
            return Fallback(ssmlText);
        }

        var segments = new List<SsmlSegment>();
        Walk(doc.Root, rate: 1.0f, segments);

        List<SsmlSegment> merged = Merge(segments);
        return merged.Count > 0 ? merged : [new SsmlSegment(string.Empty)];
    }

    // ------------------------------------------------------------------
    // Internal helpers
    // ------------------------------------------------------------------
    private const string XmlnsNamespace = "http://www.w3.org/2000/xmlns/";

    /// <summary>
    /// Input that is not well-formed XML: strip the tags so the user still
    /// gets audio output, trimmed of Unicode White_Space.
    /// </summary>
    private static List<SsmlSegment> Fallback(string ssmlText)
    {
        Logger.LogWarning(
            "SSML parse error; falling back to plain text: {Ssml}",
            ssmlText.Length > 120 ? ssmlText[..120] : ssmlText);

        var stripped = TrimWhiteSpace(StripTags(ssmlText));
        return [new SsmlSegment(stripped.Length == 0 ? ssmlText : stripped)];
    }

    /// <summary>
    /// Remove every match of <c>&lt;[^&gt;]*&gt;</c> (docs/spec/ssml-contract.toml
    /// [fallback]) in linear time. The backtracking regex retries at every
    /// <c>&lt;</c> that has no <c>&gt;</c> after it, which is quadratic on a run
    /// of <c>&lt;</c> (seconds at <see cref="MaxSsmlCodePoints"/> on a CI
    /// runner). A <c>&lt;</c> with no <c>&gt;</c> after it is not a match and
    /// stays, and so does everything after it.
    /// </summary>
    internal static string StripTags(string text)
    {
        var sb = new StringBuilder(text.Length);
        int i = 0;
        while (true)
        {
            int lt = text.IndexOf('<', i);
            if (lt < 0)
            {
                sb.Append(text, i, text.Length - i);
                break;
            }

            int gt = text.IndexOf('>', lt + 1);
            if (gt < 0)
            {
                sb.Append(text, i, text.Length - i);
                break;
            }

            sb.Append(text, i, lt - i);
            i = gt + 1;
        }

        return sb.ToString();
    }

    /// <summary>
    /// Recursively walk the element tree and populate <paramref name="segments"/>.
    /// </summary>
    private static void Walk(XElement element, float rate, List<SsmlSegment> segments)
    {
        var tag = LocalTag(element.Name);

        if (tag == "break")
        {
            var breakMs = ResolveBreak(element);
            segments.Add(new SsmlSegment(string.Empty, breakMs, rate));

            // Handle tail text after <break/> (content following in parent)
            // In XDocument model this is not directly on the element; handled by parent iteration.
            return;
        }

        // Determine rate for this scope
        if (tag == "prosody")
        {
            var rateAttr = (string?)element.Attribute("rate");
            if (rateAttr is not null)
            {
                rate = ParseRate(rateAttr);
            }
        }

        // Mixed content, as ElementTree sees it: the text before the first
        // child (element.text) and after each child (child.tail) is all the
        // character data up to the next element. Comments and processing
        // instructions are dropped and CDATA is text, so "A<!--x-->B" and
        // "A<![CDATA[B]]>C" are one text ("AB", "ABC"). A tail inherits this
        // element's rate.
        var pending = new StringBuilder();
        foreach (XNode node in element.Nodes())
        {
            switch (node)
            {
                case XText textNode: // XCData too
                    pending.Append(textNode.Value);
                    break;

                case XElement childElement:
                    FlushText(pending, rate, segments);
                    Walk(childElement, rate, segments);
                    break;
            }
        }

        FlushText(pending, rate, segments);
    }

    private static void FlushText(StringBuilder pending, float rate, List<SsmlSegment> segments)
    {
        var text = TrimWhiteSpace(pending.ToString());
        pending.Clear();
        if (text.Length > 0)
        {
            segments.Add(new SsmlSegment(text, Rate: rate));
        }
    }

    /// <summary>
    /// Compute break duration in ms from a <c>&lt;break&gt;</c> element.
    /// </summary>
    private static int ResolveBreak(XElement element)
    {
        var timeAttr = (string?)element.Attribute("time");
        if (timeAttr is not null)
        {
            return ParseBreakTime(timeAttr);
        }

        var strengthAttr = (string?)element.Attribute("strength");
        if (strengthAttr is not null)
        {
            // The names are ASCII: a non-ASCII value matches none of them.
            var strength = AsciiLower(TrimWhiteSpace(strengthAttr));
            return Ascii.IsValid(strength) && BreakStrengthMs.TryGetValue(strength, out var ms) ? ms : 400;
        }

        // Default break with no attributes -> medium
        return BreakStrengthMs["medium"];
    }

    /// <summary>
    /// Convert <c>"500ms"</c> or <c>"1s"</c> to milliseconds
    /// (<c>[break_time]</c> in the SSML contract).
    /// <para>
    /// The value is trimmed of Unicode White_Space and ASCII-lowercased;
    /// <c>ms</c> is milliseconds, <c>s</c> seconds, no suffix milliseconds.
    /// The number must be a strict decimal read with
    /// <see cref="CultureInfo.InvariantCulture"/> (under de-DE <c>"1.5s"</c>
    /// used to be 15 s; Issue #1080). The result is truncated toward zero and
    /// clamped to <c>[0, <see cref="MaxBreakMs"/>]</c>; an unparseable value
    /// (including <c>""</c>) gives 0.
    /// </para>
    /// </summary>
    /// <returns>The break in milliseconds.</returns>
    internal static int ParseBreakTime(string timeStr)
    {
        var text = AsciiLower(TrimWhiteSpace(timeStr));

        string number;
        double scale;
        if (text.EndsWith("ms", StringComparison.Ordinal))
        {
            (number, scale) = (text[..^2], 1.0);
        }
        else if (text.EndsWith('s'))
        {
            (number, scale) = (text[..^1], 1000.0);
        }
        else
        {
            // Bare number -- assume milliseconds
            (number, scale) = (text, 1.0);
        }

        if (!TryParseNumber(number, out var value))
        {
            if (text.Length > 0)
            {
                Logger.LogWarning("Invalid break time: {Time}", timeStr);
            }

            return 0;
        }

        var ms = value * scale;
        if (ms >= MaxBreakMs)
        {
            return MaxBreakMs;
        }

        return ms <= 0 ? 0 : (int)ms;
    }

    /// <summary>
    /// Convert a rate specification to a float multiplier
    /// (<c>[prosody_rate]</c> in the SSML contract).
    /// <para>
    /// Accepted formats (after trimming Unicode White_Space and
    /// ASCII-lowercasing):
    /// <list type="bullet">
    ///   <item>Named: <c>"slow"</c>, <c>"fast"</c>, etc.</item>
    ///   <item>Percentage: <c>"120%"</c> (120% speaking rate -> length_scale 0.833)</item>
    ///   <item>Bare number: treated as direct length_scale multiplier</item>
    /// </list>
    /// Numbers are strict decimals read culture-invariantly. A result above
    /// <see cref="MaxRate"/> is clamped to it; a non-positive, non-finite or
    /// unparseable one gives 1.0.
    /// </para>
    /// The returned value is the length_scale multiplier: &gt; 1.0 is slower, &lt; 1.0 is faster.
    /// </summary>
    /// <returns>The length_scale multiplier.</returns>
    internal static float ParseRate(string rateStr)
    {
        var text = AsciiLower(TrimWhiteSpace(rateStr));

        // Named rate
        if (RateNames.TryGetValue(text, out var named))
        {
            return named;
        }

        double value;
        if (text.EndsWith('%'))
        {
            if (!TryParseNumber(text[..^1], out var pct) || !(pct > 0))
            {
                Logger.LogWarning("Invalid rate percentage: {Rate}", rateStr);
                return 1.0f;
            }

            // 120% speaking rate means faster -> length_scale = 100/120
            value = 100.0 / pct;
        }
        else if (!TryParseNumber(text, out value))
        {
            Logger.LogWarning("Unrecognized rate: {Rate}", rateStr);
            return 1.0f;
        }

        if (!double.IsFinite(value) || value <= 0)
        {
            Logger.LogWarning("Invalid rate value: {Rate}", rateStr);
            return 1.0f;
        }

        return (float)Math.Min(value, MaxRate);
    }

    /// <summary>
    /// Strip XML namespace prefix if present.
    /// </summary>
    private static string LocalTag(XName name) => name.LocalName;

    /// <summary>
    /// Remove empty-text segments with zero break (no-ops).
    /// </summary>
    private static List<SsmlSegment> Merge(List<SsmlSegment> segments) =>
        segments.Where(s => TrimWhiteSpace(s.Text).Length > 0 || s.BreakMs > 0).ToList();
}
