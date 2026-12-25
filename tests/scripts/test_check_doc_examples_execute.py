"""Unit tests for scripts/check_doc_examples.py execute subcommand (T-010)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_doc_examples.py"


def _load_module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "check_doc_examples",
        SCRIPT_PATH,
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mod():
    return _load_module()


@pytest.fixture(scope="module")
def executor_mod():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from doc_examples import executor

    return executor


# ----- executor unit tests -----


def test_executor_runs_bash_syntax_check(executor_mod):
    result = executor_mod.execute_block(
        block_hash="h",
        file="x.md",
        line_start=1,
        language="bash",
        body="echo hello\nls -la\n",
        timeout_sec=10,
        mode="syntax",
    )
    assert result.status == executor_mod.EXEC_PASS


def test_executor_detects_bash_syntax_error(executor_mod):
    result = executor_mod.execute_block(
        block_hash="h",
        file="x.md",
        line_start=1,
        language="bash",
        body="if true; then\necho missing fi\n",
        timeout_sec=10,
        mode="syntax",
    )
    assert result.status == executor_mod.EXEC_FAIL
    assert result.exit_code != 0


def test_executor_validates_python_syntax(executor_mod):
    result = executor_mod.execute_block(
        block_hash="h",
        file="x.md",
        line_start=1,
        language="python",
        body="print('ok')\nfor i in range(3):\n    print(i)\n",
        timeout_sec=10,
        mode="syntax",
    )
    assert result.status == executor_mod.EXEC_PASS


def test_executor_detects_python_syntax_error(executor_mod):
    result = executor_mod.execute_block(
        block_hash="h",
        file="x.md",
        line_start=1,
        language="python",
        body="def broken(:\n    pass\n",
        timeout_sec=10,
        mode="syntax",
    )
    assert result.status == executor_mod.EXEC_FAIL


def test_executor_routes_unsupported_runners(executor_mod):
    for lang in ("rust", "csharp", "go", "wasm"):
        result = executor_mod.execute_block(
            block_hash="h",
            file="x.md",
            line_start=1,
            language=lang,
            body="// stub",
            timeout_sec=10,
            mode="syntax",
        )
        assert result.status == executor_mod.EXEC_RUNNER_UNSUPPORTED, (
            f"runner for {lang} should not be registered in v1"
        )


def test_executor_injects_pipefail_in_real_bash(executor_mod):
    """In real mode, a multi-line bash with a failing mid-pipe must fail.

    Without ``set -euo pipefail`` injection, ``false; echo ok`` exits 0
    (the last command's status). The injection turns the early failure
    into a non-zero exit.
    """
    result = executor_mod.execute_block(
        block_hash="h",
        file="x.md",
        line_start=1,
        language="bash",
        body="false\necho ok\n",
        timeout_sec=10,
        mode="real",
    )
    assert result.status == executor_mod.EXEC_FAIL
    assert result.exit_code != 0


def test_executor_set_plus_e_disables_injected_errexit(executor_mod):
    """``set +e`` in the body disables our injected ``-e`` (does NOT opt out).

    The heuristic only skips injection on ``set -...``; ``set +e`` falls
    through, so ``set -euo pipefail`` is prepended first and ``set +e``
    follows, disabling ``-e`` only. The end-of-script exit code is the
    last command (``echo ok``) = 0.
    """
    result = executor_mod.execute_block(
        block_hash="h",
        file="x.md",
        line_start=1,
        language="bash",
        body="set +e\nfalse\necho ok\n",
        timeout_sec=10,
        mode="real",
    )
    assert result.status == executor_mod.EXEC_PASS


def test_executor_set_minus_e_skips_injection(executor_mod):
    """``set -e`` already on the first line skips the injection entirely.

    The author has declared their own flag combination; we don't
    override it. ``false`` then triggers ``-e`` exit, producing a fail.
    """
    result = executor_mod.execute_block(
        block_hash="h",
        file="x.md",
        line_start=1,
        language="bash",
        body="set -e\nfalse\necho ok\n",
        timeout_sec=10,
        mode="real",
    )
    assert result.status == executor_mod.EXEC_FAIL


# ----- execute CLI integration -----


def _make_audit_fixture(tmp_path: Path, blocks: list[dict]) -> Path:
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(
        json.dumps({"schema_version": 2, "blocks": blocks}),
        encoding="utf-8",
    )
    return audit_path


def _records(blocks) -> list[dict]:
    return [
        {
            "file": b.file,
            "language_raw": b.language,
            "language": b.language,
            "category": "executable",
            "hash_sha1": b.hash_sha1,
            "suggested_action": "",
            "placeholders_detected": [],
            "directives_detected": [],
            "env_dependencies": [],
        }
        for b in blocks
    ]


def test_cli_execute_runs_executable_blocks(mod, tmp_path: Path):
    docs = tmp_path / "docs"
    docs.mkdir()
    sample = docs / "sample.md"
    sample.write_text(
        "```bash\necho ok\n```\n\n```python\nprint(1)\n```\n",
        encoding="utf-8",
    )
    from doc_examples.extractor import extract_from_file

    blocks = extract_from_file(sample, repo_root=tmp_path)
    records = _records(blocks)
    audit = _make_audit_fixture(tmp_path, records)
    report = tmp_path / "report.json"
    rc = mod.main(
        [
            "execute",
            "--audit-input",
            str(audit),
            "--repo-root",
            str(tmp_path),
            "--report",
            str(report),
        ]
    )
    assert rc == 0  # informational tier: always exit 0
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["observed_total"] == 2
    statuses = {r["status"] for r in payload["results"]}
    assert statuses == {"pass"}


def test_cli_execute_silent_zero_warning_when_dispatch_empty(
    mod,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
):
    # The audit has 5 executable bash blocks, but the runner filter lets
    # none of them through: expected is counted from the records.
    records = [
        {
            "file": f"docs/missing{i}.md",
            "language_raw": "bash",
            "language": "bash",
            "category": "executable",
            "hash_sha1": f"{i:040d}",
        }
        for i in range(5)
    ]
    audit = _make_audit_fixture(tmp_path, records)
    rc = mod.main(
        [
            "execute",
            "--audit-input",
            str(audit),
            "--repo-root",
            str(tmp_path),
            "--languages",
            "python",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "Collected executable blocks (N=0)" in captured.err
    assert "expected=5" in captured.err
    assert "::warning::" in captured.err


def test_cli_execute_strict_mode_returns_one_on_fail(mod, tmp_path: Path):
    docs = tmp_path / "docs"
    docs.mkdir()
    sample = docs / "broken.md"
    sample.write_text(
        "```bash\nif true; then\necho missing-fi\n```\n",
        encoding="utf-8",
    )
    from doc_examples.extractor import extract_from_file

    blocks = extract_from_file(sample, repo_root=tmp_path)
    records = _records(blocks)
    audit = _make_audit_fixture(tmp_path, records)
    rc = mod.main(
        [
            "execute",
            "--audit-input",
            str(audit),
            "--repo-root",
            str(tmp_path),
            "--strict",
        ]
    )
    assert rc == 1


def test_cli_execute_detects_stale_audit(
    mod,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
):
    docs = tmp_path / "docs"
    docs.mkdir()
    sample = docs / "sample.md"
    sample.write_text(
        "```bash\necho v2\n```\n",
        encoding="utf-8",
    )
    # Audit records a hash that does NOT match the current sample body.
    records = [
        {
            "file": "docs/sample.md",
            "language_raw": "bash",
            "language": "bash",
            "category": "executable",
            "hash_sha1": "0" * 40,  # stale hash
            "suggested_action": "",
            "placeholders_detected": [],
            "directives_detected": [],
            "env_dependencies": [],
        }
    ]
    audit = _make_audit_fixture(tmp_path, records)
    rc = mod.main(
        [
            "execute",
            "--audit-input",
            str(audit),
            "--repo-root",
            str(tmp_path),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "::warning::Audit JSON stale" in captured.err


def test_cli_execute_missing_audit_returns_two(mod, tmp_path: Path):
    rc = mod.main(
        [
            "execute",
            "--audit-input",
            str(tmp_path / "nope.json"),
            "--repo-root",
            str(tmp_path),
        ]
    )
    assert rc == 2


def test_cli_execute_writes_sticky_comment(mod, tmp_path: Path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "x.md").write_text(
        "```bash\necho ok\n```\n",
        encoding="utf-8",
    )
    from doc_examples.extractor import extract_from_file

    [block] = extract_from_file(docs / "x.md", repo_root=tmp_path)
    records = _records([block])
    audit = _make_audit_fixture(tmp_path, records)
    sticky = tmp_path / "sticky.md"
    mod.main(
        [
            "execute",
            "--audit-input",
            str(audit),
            "--repo-root",
            str(tmp_path),
            "--sticky-comment",
            str(sticky),
        ]
    )
    text = sticky.read_text(encoding="utf-8")
    assert "doc-examples-gate report" in text
    assert "Executable blocks in the audit: **1**" in text
    assert "observed: **1**" in text


def test_cli_execute_finds_a_moved_block_by_hash(mod, tmp_path: Path):
    """Lines added above a block move it; the audit still finds it.

    The report gives the line the block is at now, read from the file.
    """
    docs = tmp_path / "docs"
    docs.mkdir()
    sample = docs / "sample.md"
    sample.write_text("```bash\necho ok\n```\n", encoding="utf-8")
    from doc_examples.extractor import extract_from_file

    audit = _make_audit_fixture(
        tmp_path, _records(extract_from_file(sample, repo_root=tmp_path))
    )
    sample.write_text("# Title\n\nprose\n\n```bash\necho ok\n```\n", encoding="utf-8")
    report = tmp_path / "report.json"
    rc = mod.main(
        [
            "execute",
            "--audit-input",
            str(audit),
            "--repo-root",
            str(tmp_path),
            "--report",
            str(report),
        ]
    )
    assert rc == 0
    [result] = json.loads(report.read_text(encoding="utf-8"))["results"]
    assert result["status"] == "pass"
    assert result["stale_audit"] is False
    assert result["line_start"] == 5


def test_cli_execute_maps_identical_blocks_to_their_own_lines(mod, tmp_path: Path):
    docs = tmp_path / "docs"
    docs.mkdir()
    sample = docs / "twice.md"
    sample.write_text(
        "```bash\necho same\n```\n\n```bash\necho same\n```\n",
        encoding="utf-8",
    )
    from doc_examples.extractor import extract_from_file

    audit = _make_audit_fixture(
        tmp_path, _records(extract_from_file(sample, repo_root=tmp_path))
    )
    report = tmp_path / "report.json"
    mod.main(
        [
            "execute",
            "--audit-input",
            str(audit),
            "--repo-root",
            str(tmp_path),
            "--report",
            str(report),
        ]
    )
    results = json.loads(report.read_text(encoding="utf-8"))["results"]
    assert [r["line_start"] for r in results] == [1, 5]


def test_cli_execute_rejects_a_schema_1_audit(
    mod, tmp_path: Path, capsys: pytest.CaptureFixture
):
    audit = tmp_path / "audit.json"
    audit.write_text(
        json.dumps({"schema_version": 1, "totals": {}, "blocks": []}),
        encoding="utf-8",
    )
    rc = mod.main(
        ["execute", "--audit-input", str(audit), "--repo-root", str(tmp_path)]
    )
    assert rc == 2
    assert "schema_version 1" in capsys.readouterr().err
