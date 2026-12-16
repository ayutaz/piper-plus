using System.Reflection;

namespace PiperPlus.Core.Config;

/// <summary>
/// The User-Agent for model and dictionary downloads: <c>PiperPlus/&lt;version&gt;</c>,
/// where the version is this assembly's (the csproj <c>&lt;Version&gt;</c>).
/// </summary>
internal static class HttpUserAgent
{
    internal static string Value { get; } =
        $"PiperPlus/{typeof(HttpUserAgent).Assembly.GetName().Version?.ToString(3) ?? "0.0.0"}";
}
