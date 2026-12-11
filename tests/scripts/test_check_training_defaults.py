"""Regression tests for the training-template drift gate."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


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
