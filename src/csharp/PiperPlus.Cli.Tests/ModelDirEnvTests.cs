using System.Text.Json;
using Xunit;

namespace PiperPlus.Cli.Tests;

/// <summary>
/// The CLI reads the model-directory override from the env name in
/// <c>cache_directory.env_override</c> of
/// <c>test/model_resolution_vectors.json</c>; a stale name fails here.
/// </summary>
public sealed class ModelDirEnvTests
{
    private static string RepoRoot()
    {
        DirectoryInfo? current = new(AppContext.BaseDirectory);
        while (current is not null)
        {
            if (File.Exists(Path.Join(current.FullName, "test", "model_resolution_vectors.json")))
            {
                return current.FullName;
            }

            current = current.Parent;
        }

        throw new DirectoryNotFoundException("Could not locate repository root");
    }

    private static string CanonicalEnvName()
    {
        string path = Path.Join(RepoRoot(), "test", "model_resolution_vectors.json");
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(path));
        return doc.RootElement.GetProperty("cache_directory").GetProperty("env_override").GetString()!;
    }

    [Fact]
    public void ModelDirFromEnvironment_ReadsTheCanonicalEnvName()
    {
        string envName = CanonicalEnvName();
        string? original = Environment.GetEnvironmentVariable(envName);
        try
        {
            Environment.SetEnvironmentVariable(envName, "/canonical/models");
            Assert.Equal("/canonical/models", Program.ModelDirFromEnvironment());

            Environment.SetEnvironmentVariable(envName, string.Empty);
            Assert.Null(Program.ModelDirFromEnvironment());
        }
        finally
        {
            Environment.SetEnvironmentVariable(envName, original);
        }
    }
}
