"""Regression tests for retiring the bundled piper-phonemize package (#996).

piper-plus phonemizes with its own G2P in every runtime. The bundled
``piper-phonemize`` tree, its Windows wheel workflow and the CMake helpers
that copied its DLLs are no longer used by any build, test or release. These
tests keep them from coming back and make sure nothing still points at them.

Published PyPI ``piper-phonemize`` releases and ``phonemize-v*`` tags are kept
on purpose; only the sources and the CI that rebuilt them are retired. The
``preprocess`` extra (PyPI ``piper-phonemize`` for eSpeak preprocessing) is
removed separately once training preprocessing uses the in-house G2P (#995).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
WORKFLOW_DIR = REPO_ROOT / ".github" / "workflows"
GATE_WORKFLOW = WORKFLOW_DIR / "required_status_check_gate.yml"
LEGACY_IMPORT_GATE = SCRIPTS_DIR / "check_no_legacy_piper_imports.py"
ENV_VARS_DOC = REPO_ROOT / "docs" / "getting-started" / "environment-variables.md"
MIGRATION_DOC = REPO_ROOT / "docs" / "migration" / "piper-phonemize-retirement.md"

RETIRED_PATHS = (
    "src/piper_phonemize_bundled",
    ".github/workflows/build-phonemize-wheels.yml",
    "src/python/tests/test_piper_phonemize_debug_env.py",
    "cmake/copy_dlls.cmake",
    "cmake/apply_piper_phonemize_patch.cmake",
)

RETIRED_WORKFLOW_NAME = "Build piper-phonemize Windows wheels"

# Strings that only ever named the retired files. Any live reference to one
# of them is a dangling path filter, lint override, scan exclusion or doc.
RETIRED_TOKENS = (
    "piper_phonemize_bundled",
    "build-phonemize-wheels",
    RETIRED_WORKFLOW_NAME,
    "test_piper_phonemize_debug_env",
    "apply_piper_phonemize_patch",
    "copy_dlls.cmake",
    "PIPER_PHONEMIZE_DIR",
)

# History and the retirement notice itself are allowed to name the retired
# files. Everything else is a live reference.
REFERENCE_ALLOWED_PREFIXES = (
    "CHANGELOG",
    "docs/migration/piper-phonemize-retirement.md",
    "tests/scripts/test_piper_phonemize_retirement.py",
)


def _tracked_files() -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "-z"],
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8", errors="replace")
    return [p for p in out.split("\0") if p]


@pytest.mark.parametrize("rel_path", RETIRED_PATHS)
def test_retired_path_is_gone(rel_path: str) -> None:
    assert not (REPO_ROOT / rel_path).exists(), (
        f"{rel_path} was retired in #996; piper-plus no longer builds or "
        "ships piper-phonemize. Do not restore it."
    )


def test_no_live_reference_to_retired_files() -> None:
    hits: list[str] = []
    for rel in _tracked_files():
        if rel.startswith(REFERENCE_ALLOWED_PREFIXES):
            continue
        path = REPO_ROOT / rel
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for line_no, line in enumerate(text.splitlines(), start=1):
            for token in RETIRED_TOKENS:
                if token in line:
                    hits.append(f"{rel}:{line_no}: {token}")
    assert not hits, "dangling references to retired piper-phonemize files:\n" + (
        "\n".join(hits)
    )


def test_cmake_has_no_piper_phonemize_search_paths() -> None:
    hits = [
        str(p.relative_to(REPO_ROOT))
        for p in sorted((REPO_ROOT / "cmake").rglob("*.cmake"))
        if "piper_phonemize" in p.read_text(encoding="utf-8")
        or "piper-phonemize" in p.read_text(encoding="utf-8")
    ]
    assert not hits, f"CMake still searches the retired piper-phonemize build: {hits}"


def test_required_gate_does_not_wait_for_retired_workflow() -> None:
    doc = yaml.safe_load(GATE_WORKFLOW.read_text(encoding="utf-8"))
    on = doc.get(True, doc.get("on"))
    names = on["workflow_run"]["workflows"]
    assert RETIRED_WORKFLOW_NAME not in names


@pytest.mark.parametrize(
    "config",
    ["src/python_run/mypy.ini", "src/python_run/pyproject.toml"],
)
def test_runtime_mypy_has_no_piper_phonemize_override(config: str) -> None:
    # The runtime never imported piper_phonemize; the override only hid that.
    assert "piper_phonemize" not in (REPO_ROOT / config).read_text(encoding="utf-8")


# --- the v2.0 rename gate must keep working after the skip entry is gone ---


def _load_gate_module():
    sys.path.insert(0, str(SCRIPTS_DIR))
    try:
        import importlib

        return importlib.import_module("check_no_legacy_piper_imports")
    finally:
        sys.path.remove(str(SCRIPTS_DIR))


def test_legacy_import_gate_no_longer_skips_retired_tree() -> None:
    gate = _load_gate_module()
    assert not any("piper_phonemize" in p for p in gate.SKIP_PREFIXES)
    assert "piper_phonemize_bundled" not in LEGACY_IMPORT_GATE.read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize(
    "source",
    ["import piper\n", "from piper import PiperVoice\n", "import piper as p\n"],
)
def test_legacy_import_gate_still_flags_bare_piper(
    tmp_path: Path, source: str
) -> None:
    target = tmp_path / "offender.py"
    target.write_text(source, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(LEGACY_IMPORT_GATE), str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "offender.py" in proc.stderr


def test_legacy_import_gate_passes_on_repo() -> None:
    proc = subprocess.run(
        [sys.executable, str(LEGACY_IMPORT_GATE)],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO_ROOT,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


# --- documentation ---


def _section(text: str, heading: str) -> str:
    start = text.index(heading)
    rest = text[start + len(heading) :]
    end = rest.find("\n### ")
    return rest if end < 0 else rest[:end]


@pytest.mark.parametrize("variable", ["ESPEAK_DATA_PATH", "PIPER_PLUS_PHONEMIZE_DEBUG"])
def test_env_var_doc_marks_variable_retired(variable: str) -> None:
    section = _section(ENV_VARS_DOC.read_text(encoding="utf-8"), f"### {variable}")
    assert "**Status**: **Retired**" in section
    assert "piper-phonemize-retirement.md" in section
    # A retired variable must not keep a copy-paste ``export`` example.
    assert f"export {variable}" not in section


def test_migration_doc_keeps_published_artifacts() -> None:
    text = MIGRATION_DOC.read_text(encoding="utf-8")
    for needle in ("PyPI", "phonemize-v", "yank", "#995", "#996"):
        assert needle in text, f"migration doc does not mention {needle!r}"


# --- phase B: the PyPI dependency is gone too (after #995 / PR #1001) ---

ROOT_PYPROJECT = REPO_ROOT / "pyproject.toml"
UV_LOCK = REPO_ROOT / "uv.lock"
PREPROCESS = REPO_ROOT / "src" / "python" / "piper_train" / "preprocess.py"


def _load_toml(path: Path) -> dict:
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover - Python 3.10
        import tomli as tomllib
    return tomllib.loads(path.read_text(encoding="utf-8"))


def test_root_pyproject_has_no_piper_phonemize() -> None:
    project = _load_toml(ROOT_PYPROJECT)["project"]
    extras = project.get("optional-dependencies", {})
    assert "preprocess" not in extras, (
        "the `preprocess` extra only installed PyPI piper-phonemize; "
        "preprocessing uses the in-house G2P since #995"
    )
    requirements = list(project.get("dependencies", []))
    for deps in extras.values():
        requirements.extend(deps)
    assert not [r for r in requirements if "piper-phonemize" in r.lower()]


def test_uv_lock_has_no_piper_phonemize() -> None:
    lock = _load_toml(UV_LOCK)
    names = {pkg["name"] for pkg in lock.get("package", [])}
    assert "piper-phonemize" not in names
    assert "preprocess" not in UV_LOCK.read_text(encoding="utf-8").split(
        "provides-extras", 1
    )[-1].split("\n", 1)[0]


def test_typosquatting_allowlist_drops_retired_dependency() -> None:
    import json

    allow = json.loads(
        (REPO_ROOT / "tests" / "fixtures" / "typosquatting-allowlist.json").read_text(
            encoding="utf-8"
        )
    )["allowed"]
    assert "piper-phonemize" not in allow
    assert "piper_phonemize" not in allow


@pytest.mark.parametrize(
    "source",
    [
        "import piper_phonemize\n",
        "from piper_phonemize import phonemize_espeak\n",
        "    from piper_phonemize import (  # noqa: PLC0415\n",
        "import piper_phonemize as pp\n",
    ],
)
def test_legacy_import_gate_flags_retired_piper_phonemize(
    tmp_path: Path, source: str
) -> None:
    target = tmp_path / "offender.py"
    target.write_text(source, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(LEGACY_IMPORT_GATE), str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "offender.py" in proc.stderr
    assert "piper_phonemize" in proc.stderr


@pytest.mark.parametrize(
    "source",
    ["import piper_plus\n", "import piper_phonemizer_extra\n", "import piper_train\n"],
)
def test_legacy_import_gate_keeps_allowing_live_modules(
    tmp_path: Path, source: str
) -> None:
    target = tmp_path / "fine.py"
    target.write_text(source, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(LEGACY_IMPORT_GATE), str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_preprocess_passes_legacy_import_gate_without_exemption() -> None:
    gate = _load_gate_module()
    rel = PREPROCESS.relative_to(REPO_ROOT).as_posix()
    assert rel not in gate.ALLOWLIST
    assert not any(rel.startswith(p) for p in gate.SKIP_PREFIXES)
    proc = subprocess.run(
        [sys.executable, str(LEGACY_IMPORT_GATE), str(PREPROCESS)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.parametrize(
    "rel_path",
    [
        "docs/guides/training/training-guide.md",
        "docs/migration/v2.1-to-v2.2.md",
        "docs/migration/piper-phonemize-retirement.md",
        "pyproject.toml",
        "CHANGELOG.md",
    ],
)
def test_docs_do_not_say_removal_is_still_pending(rel_path: str) -> None:
    text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    for stale in (
        "until Issue #996 removes",
        "until Issue\n# #996 removes",
        "this extra stays",
        "で扱います",
        "別の変更で削除します",
        "still present until",
        "#995 の完了後",
        "この経路は #995 で",
        "`preprocess` extra stays",
    ):
        assert stale not in text, f"{rel_path} still says: {stale!r}"
