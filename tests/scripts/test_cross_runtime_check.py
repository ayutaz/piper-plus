"""scripts/cross_runtime_check.py: the tables /check-cross-runtime prints.

Issue #1029: the skill kept its runtime table in a ``declare -A`` block (bash 4
only) and its gate list by hand. Both now come from the script; these tests
keep the script honest against the repository.
"""

from __future__ import annotations

import importlib.util
import re
import shlex
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "cross_runtime_check.py"
SKILL = REPO_ROOT / ".claude" / "skills" / "check-cross-runtime" / "SKILL.md"
CONTRACT = REPO_ROOT / "docs" / "spec" / "input-sanitize-contract.toml"


@pytest.fixture(scope="module")
def crc():
    sys.path.insert(0, str(SCRIPT.parent))
    try:
        spec = importlib.util.spec_from_file_location("cross_runtime_check", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        sys.modules["cross_runtime_check"] = module
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.path.remove(str(SCRIPT.parent))
        sys.modules.pop("cross_runtime_check", None)


def test_runtime_paths_exist(crc):
    missing = [path for _, path in crc.RUNTIME_PATHS if not (REPO_ROOT / path).is_dir()]
    assert not missing


def test_runtime_paths_match_input_sanitize_coverage(crc):
    import tomllib

    coverage = tomllib.loads(CONTRACT.read_text(encoding="utf-8")).get("coverage", {})
    assert {path for _, path in crc.RUNTIME_PATHS} == set(coverage)


def test_feature_files_exist(crc):
    missing = [
        f"{feature.key}/{runtime}: {rel}"
        for feature in crc.FEATURES
        for runtime, files in feature.runtimes.items()
        for rel in files
        if not (REPO_ROOT / rel).exists()
    ]
    assert not missing


def test_feature_specs_and_gates_exist(crc):
    for feature in crc.FEATURES:
        if feature.spec:
            assert (REPO_ROOT / feature.spec).is_file(), feature.spec
        for gate in feature.gates:
            assert (REPO_ROOT / "scripts" / gate).is_file(), gate


def test_features_cover_the_issue_list(crc):
    keys = {feature.key for feature in crc.FEATURES}
    assert {
        "inline_phonemes",
        "raw_phonemes",
        "text_splitter",
        "streaming",
        "ssml",
        "phoneme_timing",
        "cli_language",
    } <= keys


def test_skill_feature_summary_matches_the_script(crc):
    text = SKILL.read_text(encoding="utf-8")
    m = re.search(
        r"<!-- cross-runtime-features:begin -->\n(.*?)\n<!-- cross-runtime-features:end -->",
        text,
        re.S,
    )
    assert m, "SKILL.md lost the cross-runtime-features markers"
    assert m.group(1).strip() == crc.feature_summary().strip(), (
        "regenerate with: uv run --no-sync python scripts/cross_runtime_check.py features --summary"
    )


def test_gates_are_every_check_script(crc):
    gates = crc.load_gates(REPO_ROOT, [])
    scripts = sorted(p.name for p in (REPO_ROOT / "scripts").glob("check_*.py"))
    assert sorted(g.script for g in gates) == scripts


def test_gate_triggered_by_its_hook_files(crc):
    gates = {
        g.script: g
        for g in crc.load_gates(REPO_ROOT, ["docs/spec/input-sanitize-contract.toml"])
    }
    assert gates["check_input_sanitize_contract.py"].triggered
    gates = {g.script: g for g in crc.load_gates(REPO_ROOT, ["README.md"])}
    assert not gates["check_input_sanitize_contract.py"].triggered


@pytest.mark.parametrize("runtime", ["python", "rust", "go", "cs", "js", "cpp"])
def test_contract_tests_are_found(crc, runtime):
    files = crc.discover_tests(REPO_ROOT, runtime, crc.CONTRACT_PATTERN)
    assert files, f"no contract/parity tests found for {runtime}"
    assert crc.commands_for_tests(REPO_ROOT, runtime, files)


def test_skill_has_no_hand_written_gate_runs():
    text = SKILL.read_text(encoding="utf-8")
    assert not re.search(
        r"^\s*uv run (?:--no-sync )?python scripts/check_\w+\.py", text, re.M
    )
    assert "declare -A" not in text.replace("`declare -A`", "")
    assert not re.search(r"feedback_[a-z_]+", text)


def test_dynamic_test_paths_are_shell_quoted(crc, tmp_path):
    suspicious_python = "src/python/tests/fixture name; echo BAD.py"
    python_command = crc.commands_for_tests(tmp_path, "python", [suspicious_python])[0]
    assert shlex.split(python_command)[4] == suspicious_python
    suspicious_rust = "src/rust/piper-core/tests/name; echo BAD.rs"
    rust_command = crc.commands_for_tests(tmp_path, "rust", [suspicious_rust])[0]
    assert "--test" in shlex.split(rust_command)
    assert "name; echo BAD" in shlex.split(rust_command)


def test_dynamic_gate_metadata_is_quoted_and_ci_shell_is_fail_closed(crc):
    hook = crc.Hook("hook;echo BAD", "manual;echo BAD", None, None)
    gate = crc.Gate("check_fake.py", "fake", hooks=[hook])
    hook_command = crc.gate_commands(gate, ["docs/file name; echo BAD.md"])[0]
    hook_tokens = shlex.split(hook_command)
    assert "hook;echo BAD" in hook_tokens
    assert "manual;echo BAD" in hook_tokens
    assert "docs/file name; echo BAD.md" in hook_tokens

    unsafe = crc.Gate(
        "check_fake.py", "fake", ci_command="python scripts/check_fake.py; echo BAD"
    )
    assert crc.gate_commands(unsafe, []) == []
    safe = crc.Gate(
        "check_fake.py", "fake", ci_command="python scripts/check_fake.py --path 'a b'"
    )
    safe_command = crc.gate_commands(safe, [])[0]
    assert shlex.split(safe_command)[-1] == "a b"
