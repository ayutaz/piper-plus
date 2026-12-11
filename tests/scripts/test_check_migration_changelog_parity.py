"""Regression tests for CHANGELOG/migration keyword parity."""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_migration_changelog_parity.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("check_migration_changelog_parity", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_generic_words_do_not_cover_a_breaking_item():
    gate = _load_module()
    assert gate.extract_keywords("`piper-plus` flag was removed") == []
    item = gate.BreakingItem(
        version="2.0.0",
        raw="`piper-plus` flag was removed",
        kind="bullet",
        line_no=1,
        keywords=[],
    )
    assert gate.check_item_covered(item, "piper-plus flag was removed") == (False, [])


def test_literal_removed_audio_format_flag_uses_real_collection_and_coverage(
    tmp_path: Path,
):
    gate = _load_module()
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    release_start = changelog.index("## [2.0.0]")
    breaking_start = changelog.index("### Breaking", release_start)
    insert_at = changelog.index("\n", breaking_start) + 1
    changelog = (
        changelog[:insert_at]
        + "- `--audio-format-xyz` flag of piper-plus was removed.\n"
        + changelog[insert_at:]
    )
    changelog_path = tmp_path / "CHANGELOG.md"
    changelog_path.write_text(changelog, encoding="utf-8")
    migration_dir = tmp_path / "docs" / "migration"
    shutil.copytree(ROOT / "docs" / "migration", migration_dir)

    gate.CHANGELOG = changelog_path
    gate.MIGRATION_DIR = migration_dir
    items = gate.collect_breaking_items(changelog)
    item = next(item for item in items if "--audio-format-xyz" in item.raw)
    assert item.version == "2.0.0"
    assert item.keywords[0] == "--audio-format-xyz"

    migration_doc = gate.find_migration_doc(item.version)
    assert migration_doc is not None
    migration_text = migration_doc.read_text(encoding="utf-8").lower()
    assert gate.check_item_covered(item, migration_text) == (False, [])

    migration_doc.write_text(
        migration_doc.read_text(encoding="utf-8")
        + "\n--audio-format-xyz\n",
        encoding="utf-8",
    )
    assert gate.check_item_covered(
        item, migration_doc.read_text(encoding="utf-8").lower()
    ) == (
        True,
        ["--audio-format-xyz"],
    )


def test_migration_doc_link_is_not_the_primary_keyword():
    gate = _load_module()
    keywords = gate.extract_keywords(
        "The `piper-plus` browser package requires ONNX Runtime Web >=1.22.0. "
        "See docs/migration/v1.12-to-v2.0.md."
    )
    assert "docs/migration/v1.12-to-v2.0.md" not in keywords
    assert "onnxruntime-web" not in keywords
    assert keywords[0] == "ONNX"


def test_removed_section_is_checked_and_specific_flag_is_extracted():
    gate = _load_module()
    text = (
        "## [2.0.0] - 2026-01-01\n\n"
        "### Removed\n\n"
        "- `--old-flag` was removed from piper-plus.\n"
    )
    items = gate.collect_breaking_items(text)
    assert len(items) == 1
    assert items[0].keywords == ["--old-flag"]


def test_primary_flag_cannot_be_masked_by_a_secondary_path():
    gate = _load_module()
    item = gate.BreakingItem(
        version="2.0.0",
        raw="--removed-flag changed in src/runtime.py",
        kind="bullet",
        line_no=1,
        keywords=["--removed-flag", "src/runtime.py"],
    )
    assert gate.check_item_covered(item, "src/runtime.py changed") == (False, [])
