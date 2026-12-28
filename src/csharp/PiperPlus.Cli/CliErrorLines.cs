// The one-line errors of the config.json the CLI reads
// (docs/spec/inference-input-contract.toml [config_file]).

using System;
using System.IO;

namespace PiperPlus.Cli;

internal static partial class Program
{
    /// <summary>
    /// The line for a config.json that was not found: an explicit
    /// <c>--config</c> that is a directory is <c>unreadable</c>, one with no
    /// file there is <c>missing</c>, and no config.json beside the model is
    /// <c>missing</c> too (cases config-unreadable, config-missing-explicit,
    /// config-missing-text, config-missing-with-language).
    /// </summary>
    /// <param name="explicitConfig">The <c>--config</c> path, or <c>null</c>.</param>
    /// <param name="modelPath">The resolved model path.</param>
    /// <returns><c>piper-plus: config: &lt;code&gt; (...)</c>.</returns>
    internal static string ConfigNotFoundLine(string? explicitConfig, string? modelPath)
    {
        if (!string.IsNullOrEmpty(explicitConfig))
        {
            return Directory.Exists(explicitConfig)
                ? $"piper-plus: config: unreadable ({explicitConfig}: is a directory)"
                : $"piper-plus: config: missing ({explicitConfig}: no such file)";
        }

        return $"piper-plus: config: missing (no config.json for {modelPath}: searched {modelPath}.json "
            + $"and {Path.Join(Path.GetDirectoryName(modelPath), "config.json")}; use --config)";
    }

    /// <summary>
    /// The line for a config.json that could not be loaded, or <c>null</c>
    /// for an error with no line of its own: a file that went away is
    /// <c>missing</c>, one that cannot be opened or read <c>unreadable</c>,
    /// a JSON error <c>invalid-json</c>, and an error the config already
    /// words as a contract line (<c>piper-plus: config: invalid-json</c> /
    /// <c>wrong-dtype</c> / <c>out-of-range</c> / <c>missing-field</c>, ...)
    /// is that line.
    /// </summary>
    /// <param name="ex">What <see cref="Core.Config.PiperConfig.LoadFromFile"/> threw.</param>
    /// <param name="path">The config path.</param>
    /// <returns>The line, or <c>null</c>.</returns>
    internal static string? ConfigErrorLine(Exception ex, string path) => ex switch
    {
        FileNotFoundException or DirectoryNotFoundException => $"piper-plus: config: missing ({path})",
        IOException or UnauthorizedAccessException => $"piper-plus: config: unreadable ({path}: {OneLine(ex.Message)})",
        _ when ex.Message.StartsWith(ContractErrorPrefix, StringComparison.Ordinal) => OneLine(ex.Message),
        System.Text.Json.JsonException => $"piper-plus: config: invalid-json ({path}: {OneLine(ex.Message)})",
        _ => null,
    };

    /// <summary>A message on one line (line breaks become spaces).</summary>
    internal static string OneLine(string message) => message.ReplaceLineEndings(" ");
}
