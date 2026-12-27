using System.CommandLine;
using Xunit;

namespace PiperPlus.Cli.Tests;

// Program.CurrentDirectory is process-wide: run without other collections.
[CollectionDefinition(nameof(CurrentDirectorySeamCollection), DisableParallelization = true)]
public sealed class CurrentDirectorySeamCollection
{
}

/// <summary>
/// The CLI reads the working directory only for directory output, so parsing
/// (--version and --help included) does not read it (#784 / #735: in a deleted
/// working directory getcwd fails with ENOENT, which .NET raises as a
/// FileNotFoundException). These run on every OS, Windows included, where a
/// deleted working directory cannot be made;
/// PiperPlus.Core.Tests.CliWorkingDirectoryTests starts the built CLI from a
/// really deleted one on Linux and macOS.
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
    [InlineData("-m", "model.onnx", "--output-raw")]
    public void Parse_DoesNotReadTheWorkingDirectory(params string[] args)
    {
        int reads = 0;
        ParseResult result = WithDeletedWorkingDirectory(
            () => Program.BuildRootCommand().Parse(args),
            () => reads++);

        Assert.Empty(result.Errors);
        Assert.Equal(0, reads);
    }

    [Fact]
    public void GivenOutputDir_IsUsedWithoutTheWorkingDirectory()
    {
        string dir = Path.Combine(Path.GetTempPath(), "piper-out");
        int reads = 0;
        DirectoryInfo resolved = WithDeletedWorkingDirectory(
            () => Program.OutputDirectory(new DirectoryInfo(dir)),
            () => reads++);

        Assert.Equal(Path.GetFullPath(dir), resolved.FullName);
        Assert.Equal(0, reads);
    }

    [Fact]
    public void NoOutputDir_IsTheWorkingDirectory()
    {
        Func<string> original = Program.CurrentDirectory;
        string cwd = Path.GetTempPath();
        Program.CurrentDirectory = () => cwd;
        try
        {
            DirectoryInfo resolved = Program.OutputDirectory(null);
            Assert.Equal(new DirectoryInfo(cwd).FullName, resolved.FullName);
        }
        finally
        {
            Program.CurrentDirectory = original;
        }
    }
}
