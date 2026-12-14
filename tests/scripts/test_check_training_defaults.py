"""Regression tests for the training-template drift gate."""

from __future__ import annotations

import importlib.util
import sys
import ast
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_training_defaults.py"


def _load_module():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("check_training_defaults", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _configure(module, tmp_path: Path, source: str, template: str):
    source_path = tmp_path / "training.py"
    source_path.write_text(source, encoding="utf-8")
    claude = tmp_path / "CLAUDE.md"
    claude.write_text(template, encoding="utf-8")
    module.SOURCE_FILES = [source_path]
    module.CLAUDE_MD = claude


def _copy_real_training_sources(tmp_path: Path) -> tuple[Path, Path]:
    main_copy = tmp_path / "__main__.py"
    lightning_copy = tmp_path / "lightning.py"
    main_copy.write_text(
        (ROOT / "src/python/piper_train/__main__.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    lightning_copy.write_text(
        (ROOT / "src/python/piper_train/vits/lightning.py").read_text(
            encoding="utf-8"
        ),
        encoding="utf-8",
    )
    return main_copy, lightning_copy


def test_missing_template_is_a_failure(tmp_path: Path):
    module = _load_module()
    source = tmp_path / "training.py"
    source.write_text('parser.add_argument("--epochs")\n', encoding="utf-8")
    module.SOURCE_FILES = [source]
    module.CLAUDE_MD = tmp_path / "missing-CLAUDE.md"
    assert module.main() == 1


def test_malformed_source_is_a_failure(tmp_path: Path):
    module = _load_module()
    _configure(
        module,
        tmp_path,
        "parser.add_argument(\"--epochs\"\n",
        "### Template A\n\n```bash\npython -m train --epochs 1\n```\n\n"
        "### Template B\n\n```bash\npython -m train --epochs 1\n```\n",
    )
    assert module.main() == 1


def test_removed_allowlist_flag_is_not_accepted(tmp_path: Path):
    module = _load_module()
    _configure(
        module,
        tmp_path,
        "parser = object()\n",
        "### Template A\n\n```bash\npython -m train --devices 1\n```\n\n"
        "### Template B\n\n```bash\npython -m train --devices 1\n```\n",
    )
    assert module.main() == 1


def test_missing_template_section_or_fence_is_a_failure(tmp_path: Path):
    module = _load_module()
    _configure(module, tmp_path, 'parser.add_argument("--epochs")\n', "# Notes\n")
    assert module.main() == 1


def _remove_real_argument(source: str, flag: str) -> str:
    """Remove one real ``parser.add_argument('--flag', ...)`` call from a copy."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "add_argument" or not node.args:
            continue
        first = node.args[0]
        if isinstance(first, ast.Constant) and first.value == f"--{flag}":
            start = node.lineno - 1
            end = node.end_lineno
            return "".join(lines[:start] + lines[end:])
    raise AssertionError(f"real source has no --{flag} declaration")


@pytest.mark.parametrize("flag", ["precision", "devices", "max_epochs"])
def test_real_training_source_copy_missing_each_required_flag_fails(
    tmp_path: Path, flag: str, capsys: pytest.CaptureFixture[str]
):
    """Reproduce each historical AST-deletion RED without editing source."""
    module = _load_module()
    main_copy, lightning_copy = _copy_real_training_sources(tmp_path)
    main_source = main_copy.read_text(encoding="utf-8")
    main_copy.write_text(_remove_real_argument(main_source, flag), encoding="utf-8")
    # The mutation must preserve a parseable source file. Otherwise a SyntaxError
    # would make this a parser test rather than a missing-flag regression.
    ast.parse(main_copy.read_text(encoding="utf-8"), filename=str(main_copy))
    module.SOURCE_FILES = [main_copy, lightning_copy]
    module.CLAUDE_MD = ROOT / "CLAUDE.md"

    assert module.main() == 1
    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert f"--{flag}" in output
    assert "Python parse failed" not in output


def test_localized_template_headings_are_rejected(tmp_path: Path):
    module = _load_module()
    main_copy, lightning_copy = _copy_real_training_sources(tmp_path)
    claude = tmp_path / "CLAUDE.md"
    claude.write_text(
        (ROOT / "CLAUDE.md")
        .read_text(encoding="utf-8")
        .replace("### Template A", "### テンプレート A")
        .replace("### Template B", "### テンプレート B"),
        encoding="utf-8",
    )
    module.SOURCE_FILES = [main_copy, lightning_copy]
    module.CLAUDE_MD = claude
    assert module.main() == 1
