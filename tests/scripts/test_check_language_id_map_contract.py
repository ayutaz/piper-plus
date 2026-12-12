"""Regression tests for the language-ID contract gate (Issue #1052)."""

from __future__ import annotations

import shutil
import sys
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import check_language_id_map_contract as gate  # noqa: E402


CONTRACT = REPO_ROOT / "docs/spec/language-id-map-contract.toml"
C_API = "src/cpp/piper_plus_c_api.cpp"


def _copy_contract_sources(root: Path) -> None:
    contract = tomllib.loads(CONTRACT.read_text(encoding="utf-8"))
    paths = {"docs/spec/language-id-map-contract.toml", C_API}
    paths.update(entry["path"] for entry in contract["runtime_sources"]["entries"])
    for rel in paths:
        source = REPO_ROOT / rel
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


@pytest.fixture
def copied_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    _copy_contract_sources(tmp_path)
    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(gate, "CONTRACT_PATH", tmp_path / CONTRACT.relative_to(REPO_ROOT))
    return tmp_path


def _run(root: Path) -> int:
    previous = sys.argv
    try:
        sys.argv = ["check_language_id_map_contract.py"]
        return gate.main()
    finally:
        sys.argv = previous


def test_whitespace_free_forbidden_map_is_detected(copied_repo: Path) -> None:
    path = copied_repo / "src/cpp/new_language_map.cpp"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('const char *bad = "ja":0,"zh":1;\n', encoding="utf-8")

    assert _run(copied_repo) == 1


def test_forbidden_map_inside_cfg_test_module_is_ignored(copied_repo: Path) -> None:
    path = copied_repo / "src/rust/piper-core/src/config.rs"
    path.write_text(
        path.read_text(encoding="utf-8")
        + '\n#[cfg(test)]\nmod extra_contract_tests {\n'
        + '    const BAD: &str = r#""ja": 0, "zh": 1"#;\n}\n',
        encoding="utf-8",
    )

    assert _run(copied_repo) == 0


def test_inline_map_only_inside_cfg_test_is_not_a_match(tmp_path: Path) -> None:
    path = tmp_path / "map.rs"
    path.write_text(
        '#[cfg(test)]\nfn make_multilingual_config() -> String {\n'
        '    r#"{"language_id_map":{"ja":0,"en":1}}"#\n}\n',
        encoding="utf-8",
    )

    assert not gate._extract_inline_substring_map(
        path, {"ja": 0, "en": 1}
    )


def test_c_api_compatibility_mapping_is_checked(copied_repo: Path) -> None:
    path = copied_repo / C_API
    text = path.read_text(encoding="utf-8")
    assert '{"ko", 6}' in text
    path.write_text(text.replace('{"ko", 6}', '{"ko", 9}', 1), encoding="utf-8")

    assert _run(copied_repo) == 1


def test_gate_triggers_cover_all_source_changes() -> None:
    precommit = (REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    workflow = (REPO_ROOT / ".github/workflows/parity-hub.yml").read_text(
        encoding="utf-8"
    )
    assert "src/.*" in precommit
    assert "- 'src/**'" in workflow
