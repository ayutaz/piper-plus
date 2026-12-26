using System.CommandLine;
using Xunit;

namespace PiperPlus.Cli.Tests;

// Program.CurrentDirectory is process-wide: run without other collections.
[CollectionDefinition(nameof(CurrentDirectorySeamCollection), DisableParallelization = true)]
public sealed class CurrentDirectorySeamCollection
{
}

/// <summary>
/// The CLI reads the working directory only where --output_dir is needed, so
/// --version and --help work from a deleted working directory (#784 / #735:
/// on Linux getcwd fails with ENOENT there, which .NET raises as a
/// FileNotFoundException).
/// </summary>
[Collection(nameof(CurrentDirectorySeamCollection))]
public sealed class CliDeletedWorkingDirectoryTests
{
    private static T WithDeletedWorkingDirectory<T>(Func<T> action, Action? onRead = null)
    {
        Func<string> original = Program.CurrentDirectory;
        Program.CurrentDirectory = () =>
        {
            onRead?.Invoke();
            throw new FileNotFoundException("Unable to find the specified file.");
        };
        try
        {
            return action();
        }
        finally
        {
            Program.CurrentDirectory = original;
        }
    }

    [Theory]
    [InlineData("--version")]
    [InlineData("--help")]
    public void Parse_DoesNotReadTheWorkingDirectory(string flag)
    {
        int reads = 0;
        ParseResult result = WithDeletedWorkingDirectory(
            () => Program.BuildRootCommand().Parse([flag]),
            () => reads++);

        Assert.Empty(result.Errors);
        Assert.Equal(0, reads);
    }

    [Fact]
    public void GivenOutputDir_IsUsedWithoutTheWorkingDirectory()
    {
        string dir = Path.Combine(Path.GetTempPath(), "piper-out");
        DirectoryInfo resolved = WithDeletedWorkingDirectory(() =>
            Program.OutputDirectory(Program.BuildRootCommand().Parse(["--output_dir", dir])));

        Assert.Equal(Path.GetFullPath(dir), resolved.FullName);
    }

    [Fact]
    public void NoOutputDir_IsTheWorkingDirectory()
    {
        Func<string> original = Program.CurrentDirectory;
        string cwd = Path.GetTempPath();
        Program.CurrentDirectory = () => cwd;
        try
        {
            DirectoryInfo resolved = Program.OutputDirectory(Program.BuildRootCommand().Parse([]));
            Assert.Equal(new DirectoryInfo(cwd).FullName, resolved.FullName);
        }
        finally
        {
            Program.CurrentDirectory = original;
        }
    }
}
