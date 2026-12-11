"""Regression tests for the stale-only CLI help drift gate."""

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_cli_help_drift.py"
ALLOW_FILE = ROOT / "docs/reference/cli-help/python-surface-allowlist.txt"


def _module():
    spec = importlib.util.spec_from_file_location("check_cli_help_drift", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _docs(path: Path) -> None:
    path.write_text(
        "| `--json-input` | JSON input | off |\n| `--text TEXT` | text | - |\n",
        encoding="utf-8",
    )


def test_present_help_flag_cannot_be_allowlisted(tmp_path, capsys):
    mod = _module()
    help_file = tmp_path / "help.txt"
    docs = tmp_path / "docs.md"
    allow = tmp_path / "allow.txt"
    help_file.write_text("  --json-input       JSON input\n", encoding="utf-8")
    _docs(docs)
    allow.write_text("--json-input\n", encoding="utf-8")

    assert (
        mod.main(
            [
                "--help-file",
                str(help_file),
                "--docs",
                str(docs),
                "--mode",
                "stale-only",
                "--allow-file",
                str(allow),
            ]
        )
        == 2
    )
    assert "present in --help" in capsys.readouterr().err


def test_removed_json_input_is_stale_with_shared_allow_file(tmp_path, capsys):
    mod = _module()
    help_file = tmp_path / "help.txt"
    docs = tmp_path / "docs.md"
    allow = tmp_path / "allow.txt"
    help_file.write_text("  --text TEXT       text\n", encoding="utf-8")
    _docs(docs)
    allow.write_text("--custom-dict\n", encoding="utf-8")

    assert (
        mod.main(
            [
                "--help-file",
                str(help_file),
                "--docs",
                str(docs),
                "--mode",
                "stale-only",
                "--allow-file",
                str(allow),
            ]
        )
        == 1
    )
    assert "--json-input" in capsys.readouterr().err


def test_shared_allow_file_excludes_python_flags_and_callers_use_it():
    flags = {
        line.strip()
        for line in ALLOW_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    assert "--json-input" not in flags
    assert "--language" not in flags
    assert "--allow-file docs/reference/cli-help/python-surface-allowlist.txt" in (
        (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    assert "--allow-file docs/reference/cli-help/python-surface-allowlist.txt" in (
        (ROOT / ".github/workflows/lint-gates.yml").read_text(encoding="utf-8")
    )
