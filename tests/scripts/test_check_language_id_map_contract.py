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
    paths = {
        "docs/spec/language-id-map-contract.toml",
        C_API,
        "scripts/runtime_registry.py",
    }
    paths.update(entry["path"] for entry in contract["runtime_sources"]["entries"])
    # The [[consumers]] rows are checked against the copied tree too.
    for row in contract["consumers"]:
        tests = row.get("test", [])
        paths.update([tests] if isinstance(tests, str) else tests)
        if "fixture" in row:
            paths.add(row["fixture"])
    for rel in paths:
        source = REPO_ROOT / rel
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


@pytest.fixture
def copied_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    _copy_contract_sources(tmp_path)
    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        gate, "CONTRACT_PATH", tmp_path / CONTRACT.relative_to(REPO_ROOT)
    )
    return tmp_path


def _run(root: Path) -> int:
    previous = sys.argv
    try:
        sys.argv = ["check_language_id_map_contract.py"]
        return gate.main()
    finally:
        sys.argv = previous


def test_copied_tree_passes(copied_repo: Path) -> None:
    # The cases below expect exit 1; the copy itself must pass, or they would
    # pass for the wrong reason.
    assert _run(copied_repo) == 0


def test_whitespace_free_forbidden_map_is_detected(copied_repo: Path) -> None:
    path = copied_repo / "src/cpp/new_language_map.cpp"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('const char *bad = "ja":0,"zh":1;\n', encoding="utf-8")

    assert _run(copied_repo) == 1


def test_forbidden_map_inside_cfg_test_module_is_ignored(copied_repo: Path) -> None:
    path = copied_repo / "src/rust/piper-core/src/config.rs"
    path.write_text(
        path.read_text(encoding="utf-8")
        + "\n#[cfg(test)]\nmod extra_contract_tests {\n"
        + '    const BAD: &str = r#""ja": 0, "zh": 1"#;\n}\n',
        encoding="utf-8",
    )

    assert _run(copied_repo) == 0


def test_inline_map_only_inside_cfg_test_is_not_a_match(tmp_path: Path) -> None:
    path = tmp_path / "map.rs"
    path.write_text(
        "#[cfg(test)]\nfn make_multilingual_config() -> String {\n"
        '    r#"{"language_id_map":{"ja":0,"en":1}}"#\n}\n',
        encoding="utf-8",
    )

    assert not gate._extract_inline_substring_map(path, {"ja": 0, "en": 1})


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


# ---------------------------------------------------------------------------
# [[consumers]] rows, the registry, and the known difference of the C API
# ---------------------------------------------------------------------------
# The gate checked the literal maps of [[runtime_sources.entries]] only. Their
# runtime keys were free text, no test was asked to hold a runtime to the map,
# and [exceptions.cpp_g2p] could lose its reason.


def _run_with(monkeypatch, capsys, mutate=None, registry_extra=None):
    import copy

    contract = copy.deepcopy(tomllib.loads(CONTRACT.read_text(encoding="utf-8")))
    if mutate is not None:
        mutate(contract)
    monkeypatch.setattr(gate, "load_contract", lambda: contract, raising=False)
    if registry_extra is not None:
        import contract_impl_sources

        real = contract_impl_sources.read_registry

        def read_registry(root):
            runtimes, errors = real(root)
            return [*runtimes, registry_extra], errors

        monkeypatch.setattr(contract_impl_sources, "read_registry", read_registry)
    previous = sys.argv
    try:
        sys.argv = ["check_language_id_map_contract.py"]
        rc = gate.main()
    finally:
        sys.argv = previous
    captured = capsys.readouterr()
    return rc, captured.out + captured.err


def _labels(row):
    return row["runtime"] if isinstance(row["runtime"], list) else [row["runtime"]]


def _rows_of(contract, label):
    return [row for row in contract.get("consumers", []) if label in _labels(row)]


def _drop_runtime(contract, label):
    for row in list(contract.get("consumers", [])):
        if label in _labels(row):
            rest = [x for x in _labels(row) if x != label]
            if rest:
                row["runtime"] = rest
            else:
                contract["consumers"].remove(row)


def test_contract_gate_passes(monkeypatch, capsys):
    rc, out = _run_with(monkeypatch, capsys)
    assert rc == 0, out


def test_every_registry_runtime_has_a_row(monkeypatch, capsys):
    rc, out = _run_with(monkeypatch, capsys, lambda c: _drop_runtime(c, "Docker webui"))
    assert rc == 1
    assert "no [[consumers]] row for runtime 'Docker webui'" in out


def test_zero_rows_fail(monkeypatch, capsys):
    rc, out = _run_with(monkeypatch, capsys, lambda c: c.pop("consumers", None))
    assert rc == 1
    assert "no [[consumers]] rows" in out


def test_covered_row_whose_test_skips_the_entry_point_fails(monkeypatch, capsys):
    def mutate(contract):
        row = _rows_of(contract, "Go runtime")[0]
        assert row["status"] == "covered"
        row["entry_points"] = ["entry_point_the_test_never_calls"]

    rc, out = _run_with(monkeypatch, capsys, mutate)
    assert rc == 1
    assert "does not call entry_point_the_test_never_calls()" in out


def test_runtime_added_to_the_registry_fails_until_it_has_a_row(monkeypatch, capsys):
    import contract_consumers

    extra = contract_consumers.Runtime("Zig runtime", "src/zig/")
    rc, out = _run_with(monkeypatch, capsys, registry_extra=extra)
    assert rc == 1
    assert "no [[consumers]] row for runtime 'Zig runtime'" in out


def test_runtime_with_a_checked_literal_cannot_be_n_a(monkeypatch, capsys):
    def mutate(contract):
        row = _rows_of(contract, "Go runtime")[0]
        for key in ("test", "entry_points", "literals", "fixture"):
            row.pop(key, None)
        row["status"] = "n/a"
        row["reason"] = "pretend Go reads no language_id_map"

    rc, out = _run_with(monkeypatch, capsys, mutate)
    assert rc == 1
    assert "runtime 'Go runtime' is n/a but holds the rule" in out


def test_covered_runtime_without_a_source_entry_fails(monkeypatch, capsys):
    def mutate(contract):
        entries = contract["runtime_sources"]["entries"]
        entries[:] = [e for e in entries if not e["path"].startswith("docker/webui/")]

    rc, out = _run_with(monkeypatch, capsys, mutate)
    assert rc == 1
    assert (
        "runtime 'Docker webui' has a 'covered' row but no [runtime_sources.entries] file"
        in out
    )


def test_c_api_exception_needs_a_reason(monkeypatch, capsys):
    def mutate(contract):
        del contract["exceptions"]["cpp_g2p"]["reason"]

    rc, out = _run_with(monkeypatch, capsys, mutate)
    assert rc == 1
    assert "exceptions.cpp_g2p: has no reason" in out
