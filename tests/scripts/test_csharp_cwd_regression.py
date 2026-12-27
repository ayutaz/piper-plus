"""Ensure the removed-cwd reproducer stays a mandatory behavioral CI check.

The workflow puts back the old ``--output_dir`` default of the C# CLI (a
default-value factory that reads the working directory during Parse()) and
requires the test that starts the CLI from a deleted working directory to fail
(RED), then requires the committed code to pass it (GREEN) (#784 / #735).
"""

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/csharp-cwd-regression.yml"
PROGRAM = ROOT / "src/csharp/PiperPlus.Cli/Program.cs"
TEST = ROOT / "src/csharp/PiperPlus.Core.Tests/CliWorkingDirectoryTests.cs"

TEST_NAME = "CliWorkingDirectoryTests.Flag_FromDeletedWorkingDirectory_Succeeds"
ANCHOR = '            Description = "Output directory (default: current directory)",'
OLD_DEFAULT = (
    "DefaultValueFactory = _ => new DirectoryInfo(Directory.GetCurrentDirectory())"
)


def _commands() -> str:
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    job = data["jobs"]["regression"]
    assert job["runs-on"] == "ubuntu-24.04"
    assert not job.get("continue-on-error", False)
    return "\n".join(step.get("run", "") for step in job["steps"])


def test_ci_proves_old_default_fails_and_current_code_passes():
    commands = _commands()
    assert f"--filter FullyQualifiedName~{TEST_NAME}" in commands
    assert commands.count(f"FullyQualifiedName~{TEST_NAME}") == 2
    # RED: the old default is written back into Program.cs and the test fails
    # with the FileNotFoundException of a deleted working directory.
    assert 'Path("src/csharp/PiperPlus.Cli/Program.cs")' in commands
    assert OLD_DEFAULT in commands
    assert 'test "$baseline_status" -ne 0' in commands
    assert "FileNotFoundException" in commands
    # GREEN: the committed Program.cs, and both cases really ran.
    assert 'git restore "$source"' in commands
    assert "trap 'git restore src/csharp/PiperPlus.Cli/Program.cs' EXIT" in commands
    assert commands.count("dotnet test") == 2
    assert '--collect:"XPlat Code Coverage"' in commands
    assert 'executed="2" passed="2"' in commands


def test_the_patch_still_applies_to_program_cs():
    """The workflow inserts the old default after this line: it must exist once."""
    commands = _commands()
    program = PROGRAM.read_text(encoding="utf-8")
    assert ANCHOR in commands
    assert program.count(ANCHOR + "\n") == 1
    assert OLD_DEFAULT not in program


def test_the_reproducer_does_not_pin_the_working_directory():
    """The test starts the CLI from a removed directory, not the pinned launcher."""
    source = TEST.read_text(encoding="utf-8")
    assert "Flag_FromDeletedWorkingDirectory_Succeeds" in source
    assert 'rmdir \\"$1\\"' in source
    assert "RunCliAsync(" not in source
    assert "WorkingDirectory =" not in source
