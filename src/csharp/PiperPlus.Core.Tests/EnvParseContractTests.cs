using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using Microsoft.Extensions.Logging;
using PiperPlus.Core.Inference;
using PiperPlus.Core.Phonemize;
using Xunit;

namespace PiperPlus.Core.Tests;

/// <summary>
/// Cross-runtime parsing contract for the numeric environment variables
/// <c>PIPER_PLUS_INTRA_THREADS</c> and <c>PIPER_PLUS_G2P_PARALLELISM</c>
/// (issue #1081). Loads tests/fixtures/ort_session/env_parse_cases.json,
/// which the Python, Rust, C++ and Go tests read too. Spec:
/// <c>[env_vars.parsing]</c> of docs/spec/ort-session-contract.toml.
/// </summary>
/// <remarks>
/// Member of the <c>EnvVars</c> collection because every case mutates a
/// process-wide environment variable.
/// </remarks>
[Collection("EnvVars")]
public sealed class EnvParseContractTests
{
    private static readonly JsonElement Fixture = LoadFixture();

    private static JsonElement LoadFixture()
    {
        // Walk up from the test bin directory until we find tests/fixtures.
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null)
        {
            var candidate = Path.Join(
                dir.FullName, "tests", "fixtures", "ort_session", "env_parse_cases.json");
            if (File.Exists(candidate))
            {
                return JsonDocument.Parse(File.ReadAllText(candidate)).RootElement.Clone();
            }

            dir = dir.Parent;
        }

        throw new FileNotFoundException(
            "Could not locate tests/fixtures/ort_session/env_parse_cases.json");
    }

    public static TheoryData<string> IntraThreadsCaseNames() => CaseNames("intra_threads");

    public static TheoryData<string> G2pParallelismCaseNames() => CaseNames("g2p_parallelism");

    private static TheoryData<string> CaseNames(string section)
    {
        var data = new TheoryData<string>();
        foreach (var c in Fixture.GetProperty(section).GetProperty("cases").EnumerateArray())
        {
            data.Add(c.GetProperty("name").GetString()!);
        }

        return data;
    }

    private static JsonElement FindCase(string section, string name)
    {
        foreach (var c in Fixture.GetProperty(section).GetProperty("cases").EnumerateArray())
        {
            if (c.GetProperty("name").GetString() == name)
            {
                return c;
            }
        }

        throw new KeyNotFoundException($"{section} case '{name}' not found");
    }

    private static string? CaseValue(JsonElement c)
    {
        var v = c.GetProperty("value");
        return v.ValueKind == JsonValueKind.Null ? null : v.GetString();
    }

    private static T WithEnv<T>(string name, string? value, Func<T> body)
    {
        string? original = Environment.GetEnvironmentVariable(name);
        try
        {
            Environment.SetEnvironmentVariable(name, value);
            return body();
        }
        finally
        {
            Environment.SetEnvironmentVariable(name, original);
        }
    }

    [Fact]
    public void Fixture_EnvVarNames_MatchRuntimeConstants()
    {
        Assert.Equal(
            SessionFactory.IntraThreadsEnvVar,
            Fixture.GetProperty("intra_threads").GetProperty("env_var").GetString());
        Assert.Equal(
            SentenceParallelEncoder.ParallelismEnvVar,
            Fixture.GetProperty("g2p_parallelism").GetProperty("env_var").GetString());
    }

    [Theory]
    [MemberData(nameof(IntraThreadsCaseNames))]
    public void IntraThreads_MatchesFixture(string name)
    {
        var section = Fixture.GetProperty("intra_threads");
        int autoDetected = section.GetProperty("auto_detected").GetInt32();
        var c = FindCase("intra_threads", name);
        string? value = CaseValue(c);
        var expectedElement = c.GetProperty("expected");

        var logger = new CapturingLogger();
        int actual = WithEnv(
            SessionFactory.IntraThreadsEnvVar,
            value,
            () => SessionFactory.ResolveIntraOpThreads(autoDetected, logger));

        int expected;
        if (expectedElement.ValueKind == JsonValueKind.Number)
        {
            expected = expectedElement.GetInt32();
        }
        else
        {
            expected = expectedElement.GetString() switch
            {
                "auto" => autoDetected,
                "max" => SessionFactory.MaxIntraThreads,
                var other => throw new InvalidOperationException($"unknown expected '{other}'"),
            };
        }

        Assert.Equal(expected, actual);

        // Contract: a value that is not an integer is ignored with a warning;
        // an unset (or blank) variable and an integer are silent.
        bool isBlank = string.IsNullOrWhiteSpace(value);
        bool expectWarning = !isBlank && expectedElement.ValueKind == JsonValueKind.String
            && expectedElement.GetString() == "auto";
        Assert.Equal(expectWarning, logger.WarningCount > 0);
    }

    [Fact]
    public void IntraThreads_NoLogger_DoesNotThrowOnInvalidValue()
    {
        int actual = WithEnv(
            SessionFactory.IntraThreadsEnvVar,
            "abc",
            () => SessionFactory.ResolveIntraOpThreads(3));
        Assert.Equal(3, actual);
    }

    [Theory]
    [MemberData(nameof(G2pParallelismCaseNames))]
    public void G2pParallelism_MatchesFixture(string name)
    {
        var section = Fixture.GetProperty("g2p_parallelism");
        var c = FindCase("g2p_parallelism", name);
        int nSentences = c.TryGetProperty("n_sentences", out var n)
            ? n.GetInt32()
            : section.GetProperty("n_sentences").GetInt32();
        var expectedElement = c.GetProperty("expected");

        int actual = WithEnv(
            SentenceParallelEncoder.ParallelismEnvVar,
            CaseValue(c),
            () => SentenceParallelEncoder.ResolveParallelism(nSentences));

        int expected = expectedElement.ValueKind == JsonValueKind.Number
            ? expectedElement.GetInt32()
            : WithEnv(
                SentenceParallelEncoder.ParallelismEnvVar,
                null,
                () => SentenceParallelEncoder.ResolveParallelism(nSentences));

        Assert.Equal(expected, actual);
    }

    private sealed class CapturingLogger : ILogger
    {
        public int WarningCount { get; private set; }

        public IDisposable? BeginScope<TState>(TState state)
            where TState : notnull => null;

        public bool IsEnabled(LogLevel logLevel) => true;

        public void Log<TState>(
            LogLevel logLevel,
            EventId eventId,
            TState state,
            Exception? exception,
            Func<TState, Exception?, string> formatter)
        {
            if (logLevel == LogLevel.Warning)
            {
                WarningCount++;
            }
        }
    }
}
