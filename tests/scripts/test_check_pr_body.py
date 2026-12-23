"""The pr-body-validate step of pr-metadata.yml checks the PR body.

Beyond the sections it checked before (Test Plan filled, exactly one Risk
Level, at least one Affected Component and Type), it now requires a
``## Runtime Coverage`` table with one row per runtime, or the
``No runtime behavior change`` box for a pull request that does not touch
runtime product code, and fails when the Test Plan says something was not
verified. PRs #1345 and #1340 added dev-only jobs, wrote "未確認" / "Not
verified yet" in the Test Plan and were merged; the jobs then failed on dev.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_pr_body.py"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "pr-metadata.yml"
TEMPLATE = REPO_ROOT / ".github" / "pull_request_template.md"


def _load_module():
    spec = importlib.util.spec_from_file_location("check_pr_body", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


MOD = _load_module()

FULL_TABLE = """\
| Runtime | Status | Test / Reason |
|---------|--------|---------------|
| Python G2P (`src/python/g2p`) | changed | `src/python/g2p/tests/test_ssml.py` |
| Python runtime (`src/python_run`) | changed | `src/python_run/tests/test_ssml.py` |
| Rust (`piper-plus-g2p`, `piper-core`) | changed | `src/rust/piper-plus-g2p/tests/ssml.rs` |
| Go (`src/go`) | changed | `src/go/piperplus/ssml/parser_test.go` |
| C# (`src/csharp`) | changed | `src/csharp/PiperPlus.Core.Tests/SsmlParserTests.cs` |
| C++ (`src/cpp`) | unaffected | C++ reads SSML only through the CLI, which already rejects it |
| WASM/npm (`src/wasm`) | gap | the npm parser keeps the old rule; fixing it needs a new release |
| Kotlin (`android`) | n/a | Kotlin G2P has no SSML parser |
| Swift (`Sources`) | n/a | Swift G2P has no SSML parser |
"""


def _body(
    coverage: str | None = FULL_TABLE,
    test_plan: str = "- [ ] `uv run --no-sync python -m pytest tests/scripts -q` passes (RED before the fix, GREEN after)\n",
) -> str:
    parts = [
        "## Summary\n\nFix SSML handling.\n",
        "## Affected Components\n\n- [x] Python (src/python/, pyproject.toml)\n- [ ] Rust (src/rust/)\n",
    ]
    if coverage is not None:
        parts.append("## Runtime Coverage\n\n" + coverage)
    parts += [
        "## Type\n\n- [x] Bug fix\n- [ ] New feature\n",
        "## Risk Level\n\n- [x] **patch** — bug fix\n- [ ] **minor** — new feature\n",
        "## Contract Impact\n\n- [x] None\n",
        "## Test Plan\n\n" + test_plan,
        "## Checklist\n\n- [x] Tests pass locally\n",
        "## Related Issues\n\nCloses #1\n",
    ]
    return "\n".join(parts)


NO_RUNTIME = "- [x] No runtime behavior change\n"

PRODUCT_FILES = ["src/go/piperplus/ssml/parser.go", "src/python/g2p/piper_plus_g2p/ssml.py"]
CI_FILES = [".github/workflows/pr-metadata.yml", "scripts/check_pr_body.py", "CHANGELOG.md"]


def _errors(body: str, changed: list[str] | None = None) -> list[str]:
    return MOD.validate(body, changed)


# ----- valid bodies pass ---------------------------------------------------


def test_full_table_passes():
    assert _errors(_body(), PRODUCT_FILES) == []


def test_no_runtime_change_box_passes_for_ci_only_diff():
    assert _errors(_body(coverage=NO_RUNTIME), CI_FILES) == []


def test_no_runtime_change_box_allows_runtime_tests_and_docs():
    changed = [
        "src/go/piperplus/ssml/parser_test.go",
        "src/python_run/tests/test_voice.py",
        "src/csharp/PiperPlus.Core.Tests/SsmlParserTests.cs",
        "src/wasm/openjtalk-web/test/js/ssml.test.js",
        "src/rust/piper-core/tests/streaming.rs",
        "android/piper-plus-g2p/src/test/kotlin/FooTest.kt",
        "src/wasm/g2p/README.md",
        "src/cpp/tests/test_c_api.cpp",
    ]
    assert _errors(_body(coverage=NO_RUNTIME), changed) == []


def test_table_with_unchecked_box_and_extra_rows_passes():
    coverage = "- [ ] No runtime behavior change\n\n" + FULL_TABLE + "| Docker | n/a | no change |\n"
    assert _errors(_body(coverage=coverage), PRODUCT_FILES) == []


def test_split_rust_rows_are_each_checked():
    table = FULL_TABLE.replace(
        "| Rust (`piper-plus-g2p`, `piper-core`) | changed | `src/rust/piper-plus-g2p/tests/ssml.rs` |\n",
        "| Rust piper-plus-g2p | changed | `src/rust/piper-plus-g2p/tests/ssml.rs` |\n| Rust piper-core | unaffected |  |\n",
    )
    errors = _errors(_body(coverage=table), PRODUCT_FILES)
    assert len(errors) == 1 and "Rust piper-core" in errors[0]


def test_negated_unverified_statements_pass():
    plan = (
        "- [ ] pytest passes\n"
        "- 未確認の項目はない\n"
        "- 未確認のものはありません。\n"
        "- Nothing is left unverified.\n"
        "- No unverified steps remain.\n"
        "- [ ] `test_rekor_rejects_unverified_bundle` passes\n"
        "```\n# unverified signatures are rejected\npytest tests/scripts\n```\n"
        "<!-- Not verified items go here -->\n"
    )
    assert _errors(_body(test_plan=plan), PRODUCT_FILES) == []


# ----- each missing piece fails ---------------------------------------------


def test_missing_runtime_coverage_fails():
    errors = _errors(_body(coverage=None), PRODUCT_FILES)
    assert any("## Runtime Coverage" in e for e in errors)


def test_missing_runtime_row_fails():
    table = "".join(line + "\n" for line in FULL_TABLE.splitlines() if not line.startswith("| Kotlin"))
    errors = _errors(_body(coverage=table), PRODUCT_FILES)
    assert len(errors) == 1 and "Kotlin" in errors[0]


def test_empty_template_table_fails_for_every_row():
    template = TEMPLATE.read_text(encoding="utf-8")
    errors = _errors(template, PRODUCT_FILES)
    status_errors = [e for e in errors if "Status" in e]
    assert len(status_errors) == len(MOD.RUNTIMES)


def test_changed_without_test_fails():
    table = FULL_TABLE.replace("| changed | `src/go/piperplus/ssml/parser_test.go` |", "| changed |  |")
    errors = _errors(_body(coverage=table), PRODUCT_FILES)
    assert len(errors) == 1 and "Go" in errors[0] and "test file" in errors[0]


def test_changed_with_prose_instead_of_test_file_fails():
    table = FULL_TABLE.replace("| changed | `src/go/piperplus/ssml/parser_test.go` |", "| changed | added tests |")
    errors = _errors(_body(coverage=table), PRODUCT_FILES)
    assert len(errors) == 1 and "Go" in errors[0]


@pytest.mark.parametrize("status", ["n/a", "unaffected", "gap"])
@pytest.mark.parametrize("reason", ["", "-", "—", "TBD"])
def test_status_without_reason_fails(status, reason):
    table = FULL_TABLE.replace(
        "| Kotlin (`android`) | n/a | Kotlin G2P has no SSML parser |",
        f"| Kotlin (`android`) | {status} | {reason} |",
    )
    errors = _errors(_body(coverage=table), PRODUCT_FILES)
    assert len(errors) == 1 and "Kotlin" in errors[0] and "reason" in errors[0].lower()


def test_unknown_status_fails():
    table = FULL_TABLE.replace("| Kotlin (`android`) | n/a |", "| Kotlin (`android`) | done |")
    errors = _errors(_body(coverage=table), PRODUCT_FILES)
    assert len(errors) == 1 and "Kotlin" in errors[0]


def test_no_runtime_change_box_with_product_code_fails():
    errors = _errors(_body(coverage=NO_RUNTIME), CI_FILES + PRODUCT_FILES)
    assert len(errors) == 1
    assert "src/go/piperplus/ssml/parser.go" in errors[0]
    assert "src/python/g2p/piper_plus_g2p/ssml.py" in errors[0]


@pytest.mark.parametrize(
    "path",
    [
        "src/python_run/piper_plus/voice.py",
        "src/rust/piper-core/src/streaming.rs",
        "src/csharp/PiperPlus.Core/Ssml/SsmlParser.cs",
        "src/cpp/piper.cpp",
        "src/wasm/g2p/src/ssml.js",
        "android/piper-plus-g2p/src/main/kotlin/Foo.kt",
        "Sources/PiperPlusG2P/G2P.swift",
    ],
)
def test_every_runtime_path_counts_as_product_code(path):
    assert len(_errors(_body(coverage=NO_RUNTIME), [path])) == 1


def test_runtime_marked_na_but_changed_in_diff_fails():
    errors = _errors(_body(), PRODUCT_FILES + ["android/piper-plus-g2p/src/main/kotlin/Foo.kt"])
    assert len(errors) == 1 and "Kotlin" in errors[0] and "n/a" in errors[0]


@pytest.mark.parametrize(
    "line",
    [
        "- 未確認: 実際の emulator (API 24 / 35) での L3 の実行。",  # PR #1345
        "- Not verified yet: whether the Node 26 job passes on GitHub.",  # PR #1340
        "- [ ] CI の全 OS で通ること (Windows はローカルでは未確認)",
        "- [ ] the release path is unverified",
        "- [ ] has not yet been verified on Windows",
        "- [ ] dev-only job: NOT VERIFIED",
        "| Android API 24 | 未検証 |",
    ],
)
def test_unverified_test_plan_fails(line):
    errors = _errors(_body(test_plan="- [ ] pytest passes\n" + line + "\n"), PRODUCT_FILES)
    assert len(errors) == 1 and "Test Plan" in errors[0]


# ----- the checks that existed before still hold ------------------------------


def test_previous_checks_still_apply():
    body = _body().replace("- [x] Bug fix", "- [ ] Bug fix").replace("- [ ] **minor**", "- [x] **minor**")
    errors = _errors(body, PRODUCT_FILES)
    assert any("## Type" in e for e in errors)
    assert any("## Risk Level" in e for e in errors)


def test_empty_body_fails():
    assert _errors("", PRODUCT_FILES)


def test_without_diff_skips_only_diff_checks():
    assert _errors(_body(coverage=NO_RUNTIME), None) == []
    assert _errors(_body(coverage=None), None)


# ----- the template and the workflow agree with the script -------------------


def test_template_lists_every_runtime_once():
    rows = MOD.parse_coverage(MOD.section(TEMPLATE.read_text(encoding="utf-8"), "Runtime Coverage"))
    assert sorted(r.key for r in rows.rows) == sorted(key for key, _, _ in MOD.RUNTIMES)
    assert rows.no_runtime_box == "unchecked"


def test_template_section_order():
    template = TEMPLATE.read_text(encoding="utf-8")
    assert template.index("## Affected Components") < template.index("## Runtime Coverage") < template.index("## Type")


def test_workflow_runs_the_script_with_the_diff_and_skips_bots():
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["validate"]["steps"]
    body = next(s for s in steps if s.get("id") == "body")
    assert "scripts/check_pr_body.py" in body["run"]
    assert "--base" in body["run"] and "--head" in body["run"]
    for bot in ("dependabot[bot]", "renovate[bot]", "github-actions[bot]"):
        assert bot in body["if"]
    assert "skip-pr-body-validate" in body["if"]


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def test_cli_reads_diff_from_git(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "dev")
    (repo / "README.md").write_text("x\n")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-q", "-m", "chore: init")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "src" / "go").mkdir(parents=True)
    (repo / "src" / "go" / "voice.go").write_text("package x\n")
    _git(repo, "add", "src/go/voice.go")
    _git(repo, "commit", "-q", "-m", "fix(go): x")
    head = _git(repo, "rev-parse", "HEAD")
    body_file = tmp_path / "body.md"
    body_file.write_text(_body(coverage=NO_RUNTIME), encoding="utf-8")

    def run(*extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--body-file", str(body_file), *extra],
            cwd=repo,
            capture_output=True,
            text=True,
        )

    failed = run("--base", base, "--head", head)
    assert failed.returncode == 1, failed.stdout + failed.stderr
    assert "src/go/voice.go" in failed.stdout

    passed = run("--base", base, "--head", base)
    assert passed.returncode == 0, passed.stdout + passed.stderr
