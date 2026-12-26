"""The CI that guards the Python canonical G2P must cover every golden language.

Issue #1076: the L4 golden job lived in kotlin-g2p-ci.yml, which a change to
the Python G2P or its lock did not trigger, and once installed piper_plus_g2p
without extras, so every en (53) and zh (61) case failed with ImportError and
dropped out of the comparison. The other runtimes assert against the committed
golden, so a change in Python's English or Chinese G2P (or in g2p-en, pypinyin,
inflect or the NLTK data) failed nothing. These tests read the workflows and
pin what the fix relies on.
"""

from __future__ import annotations

import json
import re
import shlex
import tomllib
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
G2P_PY = WORKFLOWS / "g2p-python-ci.yml"
DRIFT = WORKFLOWS / "g2p-upstream-drift.yml"
LINT_GATES = WORKFLOWS / "lint-gates.yml"
GOLDEN = REPO_ROOT / "tests/fixtures/g2p/phoneme_test_cases_golden.json"
G2P_PYPROJECT = REPO_ROOT / "src/python/g2p/pyproject.toml"

# What the golden job must run on every pull request and push.
GOLDEN_COMMANDS = (
    "tools/generate_g2p_golden.py",
    "tools/compare_g2p_golden.py",
    "scripts/regenerate_g2p_golden_fixtures.py --check",
    "scripts/build_pinyin_dicts.py --check",
    "scripts/build_english_normalize_fixture.py --check",
    "scripts/check_cmudict_parity.py",
)


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _on(doc: dict) -> dict:
    # PyYAML (YAML 1.1) reads the bare key `on` as the boolean True.
    return doc.get("on", doc.get(True))


def _run_text(job: dict) -> str:
    return "\n".join(step.get("run", "") for step in job.get("steps", []))


def _commands(job: dict) -> list[list[str]]:
    """Each shell command of a job, with line continuations joined."""
    out = []
    for line in _run_text(job).replace("\\\n", " ").splitlines():
        line = line.split(" #", 1)[0].strip()
        if not line or line.startswith("#"):
            continue
        try:
            out.append(shlex.split(line))
        except ValueError:
            continue
    return out


def _golden_languages() -> set[str]:
    doc = json.loads(GOLDEN.read_text(encoding="utf-8"))
    return {c["language"] for c in doc["test_cases"]}


def _languages_with_deps() -> set[str]:
    extras = tomllib.loads(G2P_PYPROJECT.read_text(encoding="utf-8"))["project"][
        "optional-dependencies"
    ]
    return {name for name, deps in extras.items() if len(name) == 2 and deps}


@pytest.fixture(scope="module")
def golden_job() -> dict:
    return _load(G2P_PY)["jobs"]["golden"]


def test_golden_job_installs_every_golden_language_from_the_lock(
    golden_job: dict,
) -> None:
    needed = _golden_languages() & _languages_with_deps()
    assert {"en", "zh", "ko"} <= needed, "fixture sanity: en/zh/ko carry deps"
    syncs = [c for c in _commands(golden_job) if c[:2] == ["uv", "sync"]]
    assert syncs, "the golden job must install piper_plus_g2p with `uv sync`"
    for cmd in syncs:
        assert "--locked" in cmd, f"`uv sync` without --locked: {cmd}"
    extras = {
        c[i + 1] for c in syncs for i, tok in enumerate(c[:-1]) if tok == "--extra"
    }
    if "all" not in extras:
        missing = needed - extras
        assert not missing, f"the golden job lacks the extras for {sorted(missing)}"


def test_golden_job_runs_unconditionally(golden_job: dict) -> None:
    assert "if" not in golden_job
    for step in golden_job["steps"]:
        cond = str(step.get("if", ""))
        assert cond in ("", "${{ !cancelled() }}"), (
            f"step {step.get('name')!r} is skipped by `if: {cond}`"
        )


@pytest.mark.parametrize("command", GOLDEN_COMMANDS)
def test_golden_job_runs_each_check(golden_job: dict, command: str) -> None:
    assert command in _run_text(golden_job)


def test_golden_job_fetches_the_pinned_nltk_data(golden_job: dict) -> None:
    # The composite runs scripts/fetch_nltk_data.py (fixed commit, sha256)
    # after restoring dev's cached copy, and exports NLTK_DATA.
    uses = [str(step.get("uses", "")) for step in golden_job["steps"]]
    assert "./.github/actions/nltk-data" in uses


def test_golden_job_uses_python_312(golden_job: dict) -> None:
    # python-mecab-ko (the ko extra) has wheels for Python < 3.13 only.
    setup = [s for s in golden_job["steps"] if "setup-uv" in s.get("uses", "")]
    assert setup and str(setup[0]["with"]["python-version"]) == "3.12"


def _regenerated_fixtures() -> list[str]:
    text = (REPO_ROOT / "scripts/regenerate_g2p_golden_fixtures.py").read_text(
        encoding="utf-8"
    )
    langs = re.search(r"tests/fixtures/g2p/\{([a-z,]+)\}_golden\.json", text)
    assert langs, "regenerate_g2p_golden_fixtures.py no longer names its outputs"
    return [f"tests/fixtures/g2p/{lang}_golden.json" for lang in langs[1].split(",")]


@pytest.mark.parametrize("event", ["pull_request", "push"])
def test_g2p_python_ci_triggers_on_what_the_golden_job_reads(event: str) -> None:
    paths = _on(_load(G2P_PY))[event]["paths"]
    wanted = [
        "src/python/g2p/**",  # includes src/python/g2p/uv.lock
        "tests/fixtures/g2p/phoneme_test_cases.json",
        "tests/fixtures/g2p/phoneme_test_cases_golden.json",
        *_regenerated_fixtures(),
        "tests/fixtures/g2p/english_normalize_cases.json",
        "src/rust/piper-plus-g2p/data/pinyin_single.json",
        "src/rust/piper-plus-g2p/data/pinyin_phrases.json",
        "src/rust/piper-plus-g2p/data/cmudict_data.json",
        "tools/generate_g2p_golden.py",
        "tools/compare_g2p_golden.py",
        "scripts/regenerate_g2p_golden_fixtures.py",
        "scripts/build_pinyin_dicts.py",
        "scripts/build_english_normalize_fixture.py",
        "scripts/check_cmudict_parity.py",
        "scripts/fetch_nltk_data.py",
    ]
    missing = [p for p in wanted if p not in paths]
    assert not missing, f"g2p-python-ci.yml paths lack {missing}"


def test_g2p_python_ci_never_downloads_nltk_data_unpinned() -> None:
    text = G2P_PY.read_text(encoding="utf-8")
    assert "nltk.download(" not in text, "use scripts/fetch_nltk_data.py"


def test_g2p_python_ci_installs_the_package_within_the_lock() -> None:
    """A fresh resolve belongs in the scheduled g2p-upstream-drift.yml."""
    pattern = re.compile(r"^(\./)?src/python/g2p/?(\[[\w,]*\])?$")
    for name, job in _load(G2P_PY)["jobs"].items():
        for cmd in _commands(job):
            if cmd[:3] == ["uv", "pip", "install"] and any(
                pattern.match(tok) for tok in cmd
            ):
                assert "-c" in cmd or "--constraint" in cmd, (
                    f"{name}: installs piper_plus_g2p outside the lock: {cmd}"
                )


def test_publish_waits_for_the_golden_job() -> None:
    assert "golden" in _load(G2P_PY)["jobs"]["publish"]["needs"]


def test_kotlin_ci_no_longer_carries_the_golden_job() -> None:
    jobs = _load(WORKFLOWS / "kotlin-g2p-ci.yml")["jobs"]
    assert "tools/generate_g2p_golden.py" not in "\n".join(
        _run_text(job) for job in jobs.values()
    )


def test_lint_gates_checks_the_two_locks_on_every_pull_request() -> None:
    doc = _load(LINT_GATES)
    pr = _on(doc)["pull_request"]
    assert pr is None or "paths" not in pr
    text = "\n".join(_run_text(job) for job in doc["jobs"].values())
    assert "scripts/check_g2p_lock_sync.py" in text


def test_latest_upstream_check_is_scheduled_and_runs_the_same_checks() -> None:
    doc = _load(DRIFT)
    on = _on(doc)
    assert "schedule" in on
    assert "pull_request" not in on and "push" not in on
    text = "\n".join(_run_text(job) for job in doc["jobs"].values())
    for command in GOLDEN_COMMANDS:
        if command == "scripts/fetch_nltk_data.py":
            continue  # this job reads today's NLTK data on purpose
        assert command in text, f"g2p-upstream-drift.yml lacks `{command}`"
    assert "--upgrade" in text
