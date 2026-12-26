"""Every CI job and Docker image reads the pinned NLTK data (#1076 follow-up).

The English G2P takes its pronunciations from cmudict and its homograph choice
from the perceptron POS tagger. ``nltk.download`` fetches whatever the
gh-pages branch of nltk/nltk_data holds that day, so an upstream change to
the data would change English phonemes without a change in this repository.
#1076 moved the G2P golden job to ``scripts/fetch_nltk_data.py`` (a fixed
nltk_data commit, sha256-checked); these tests hold the other workflows, the
Docker images, the HF Space and the wheel consumer check to the same source.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
FETCH = "scripts/fetch_nltk_data.py"
# The composite every workflow fetches through: it restores the data from the
# Actions cache (saved on dev) before the script runs, so a job does not reach
# raw.githubusercontent.com when dev already holds the entry (an HTTP 503
# spell failed python-tests and Public Base Runtime Verification on
# 2026-12-25 after six attempts).
ACTION = ".github/actions/nltk-data"
ACTION_FILE = REPO_ROOT / ACTION / "action.yml"

# Files allowed to call nltk.download, and why.
ALLOWED_DOWNLOADS = {
    # Scheduled job that checks today's upstream data on purpose; a failure
    # there is the signal to move the pin.
    ".github/workflows/g2p-upstream-drift.yml",
    # Its docstring describes what nltk.download does.
    "scripts/fetch_nltk_data.py",
    # Vendored upstream g2p_en, byte-checked against the g2p-en 2.1.0 wheel by
    # scripts/check_bundled_english.py. It downloads at import time only when
    # the zips are missing; every CI job and image here provides them first.
    "src/python/g2p/piper_plus_g2p/_vendor/g2p_en/g2p.py",
    "src/python_run/piper_plus/_vendor/g2p_en/g2p.py",
    # The same first-use fallback for the nltk 3.9+ `_eng` tagger, which the
    # vendored g2p_en does not know about. It runs only when
    # nltk.data.find misses the tagger, so the pinned NLTK_DATA of CI and the
    # images is found first and nothing is downloaded there.
    "src/python/g2p/piper_plus_g2p/english.py",
    "src/python_run/piper_plus/phonemize/english.py",
}

DOWNLOAD = re.compile(r"nltk\.download\(|nltk\.downloader\b")


def _scanned_files() -> list[Path]:
    patterns = (
        ".github/workflows/*.yml",
        ".github/actions/**/*.yml",
        "docker/**/Dockerfile*",
        "Dockerfile*",
        "src/go/docker/Dockerfile*",
        "huggingface-space/**/*.py",
        "scripts/**/*.py",
        "tools/**/*.py",
        "src/python/g2p/piper_plus_g2p/**/*.py",
        "src/python_run/piper_plus/**/*.py",
    )
    files: set[Path] = set()
    for pattern in patterns:
        files.update(p for p in REPO_ROOT.glob(pattern) if p.is_file())
    return sorted(files)


def _rel(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _on(doc: dict) -> dict:
    # PyYAML (YAML 1.1) reads the bare key `on` as the boolean True.
    on = doc.get("on", doc.get(True))
    return on if isinstance(on, dict) else {}


def _steps(doc: dict):
    for name, job in (doc.get("jobs") or {}).items():
        for step in job.get("steps") or []:
            yield name, step


def _uses_action(step: dict) -> bool:
    return str(step.get("uses") or "") == f"./{ACTION}"


def _workflows_running_fetch() -> list[Path]:
    """Workflows that fill NLTK_DATA, directly or through the composite."""
    return [
        path
        for path in sorted((REPO_ROOT / ".github/workflows").glob("*.yml"))
        if any(
            FETCH in (step.get("run") or "") or _uses_action(step)
            for _, step in _steps(_load(path))
        )
    ]


def _workflows_using_action() -> list[Path]:
    return [
        path
        for path in sorted((REPO_ROOT / ".github/workflows").glob("*.yml"))
        if any(_uses_action(step) for _, step in _steps(_load(path)))
    ]


def _dockerfiles_with_nltk_data() -> list[Path]:
    return [
        path
        for path in sorted(REPO_ROOT.glob("docker/**/Dockerfile*"))
        if "nltk_data" in path.read_text(encoding="utf-8")
    ]


def test_scan_finds_the_known_consumers() -> None:
    """Guard against a glob that silently matches nothing."""
    scanned = {_rel(p) for p in _scanned_files()}
    for expected in (
        ".github/workflows/python-tests.yml",
        "docker/python-train/Dockerfile",
        "huggingface-space/app.py",
        "scripts/check_english_consumer.py",
    ):
        assert expected in scanned
    assert ALLOWED_DOWNLOADS <= scanned, ALLOWED_DOWNLOADS - scanned


def test_nothing_downloads_unpinned_nltk_data() -> None:
    offenders = []
    for path in _scanned_files():
        rel = _rel(path)
        if rel in ALLOWED_DOWNLOADS:
            continue
        for number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), 1
        ):
            if DOWNLOAD.search(line):
                offenders.append(f"{rel}:{number}: {line.strip()}")
    assert not offenders, (
        f"fetch the pinned data with `python {FETCH} --dest DIR` and point "
        "NLTK_DATA at DIR instead of nltk.download:\n" + "\n".join(offenders)
    )


def test_ci_fetches_the_pinned_data_where_it_used_to_download() -> None:
    """The jobs that downloaded NLTK data before still get it, now pinned."""
    running = {p.name for p in _workflows_running_fetch()}
    for name in (
        "audio-mos-proxy.yml",
        "dev-build-all.yml",
        "multi-runtime-rtf.yml",
        "public-base-runtime.yml",
        "python-doctest.yml",
        "python-tests.yml",
        "scripts-tests.yml",
        "test-hf-space.yml",
    ):
        assert name in running, f"{name} no longer fetches the NLTK data"


def _action_steps() -> list[dict]:
    return (_load(ACTION_FILE).get("runs") or {}).get("steps") or []


def test_workflows_fetch_through_the_cached_action() -> None:
    """A direct call of the script skips the cache and hits the network."""
    direct = [
        f"{path.name} ({job}): {step.get('name')!r}"
        for path in sorted((REPO_ROOT / ".github/workflows").glob("*.yml"))
        for job, step in _steps(_load(path))
        if FETCH in (step.get("run") or "")
    ]
    assert not direct, (
        f"fetch the NLTK data with `uses: ./{ACTION}` (it restores the dev "
        "cache first) instead of running the script:\n" + "\n".join(direct)
    )


def test_action_restores_verifies_and_saves_on_dev_only() -> None:
    steps = _action_steps()
    restore = [s for s in steps if str(s.get("uses", "")).startswith("actions/cache/restore@")]
    save = [s for s in steps if str(s.get("uses", "")).startswith("actions/cache/save@")]
    fetch = [s for s in steps if FETCH in (s.get("run") or "")]
    assert len(restore) == len(save) == len(fetch) == 1, steps
    restore, save, fetch = restore[0], save[0], fetch[0]
    assert steps.index(restore) < steps.index(fetch) < steps.index(save)

    key = str(restore["with"]["key"])
    # A new pin (NLTK_DATA_COMMIT / the sha256 table) is a new entry.
    assert f"hashFiles('{FETCH}'" in key, key
    assert "runner.os" in key, key
    path = str(restore["with"]["path"]).strip()
    assert str(save["with"]["path"]).strip() == path
    assert save["with"]["key"] == (
        f"${{{{ steps.{restore['id']}.outputs.cache-primary-key }}}}"
    )
    # The script checks the sha256 of every restored zip and downloads only
    # a missing or changed one, so it runs on a cache hit too.
    assert "if" not in fetch, fetch.get("if")
    assert "--dest" in fetch["run"] and "NLTK_DATA=" in fetch["run"]
    assert fetch["env"]["DEST"] == path
    # Saved from dev only, and only after the script verified the data.
    condition = str(save.get("if", ""))
    assert "github.ref == 'refs/heads/dev'" in condition and "||" not in condition
    assert f"steps.{restore['id']}.outputs.cache-hit != 'true'" in condition


@pytest.mark.parametrize(
    "workflow", _workflows_running_fetch(), ids=lambda p: p.name
)
def test_each_fetch_step_points_nltk_data_at_its_destination(workflow: Path) -> None:
    for job, step in _steps(_load(workflow)):
        run = step.get("run") or ""
        if FETCH not in run:
            continue
        # "${RUNNER_TEMP}/x" and $RUNNER_TEMP/x name the same directory.
        plain = re.sub(r"\$\{(\w+)\}", r"$\1", run).replace('"', "")
        for match in re.finditer(re.escape(FETCH) + r"\s+--dest\s+(\S+)", plain):
            dest = match.group(1)
            assert f"NLTK_DATA={dest}" in plain, (
                f"{workflow.name} ({job}): step {step.get('name')!r} fetches "
                f"into {dest} but does not set NLTK_DATA={dest}"
            )


@pytest.mark.parametrize(
    "workflow",
    [*_workflows_running_fetch(), REPO_ROOT / ".github/workflows/docker-build.yml"],
    ids=lambda p: p.name,
)
def test_fetch_script_is_in_the_trigger(workflow: Path) -> None:
    """A change to the pin must re-run the jobs that read it."""
    on = _on(_load(workflow))
    for event in ("push", "pull_request"):
        spec = on.get(event)
        if isinstance(spec, dict) and "paths" in spec:
            assert FETCH in spec["paths"], f"{workflow.name} {event}.paths lacks {FETCH}"


@pytest.mark.parametrize("workflow", _workflows_using_action(), ids=lambda p: p.name)
def test_action_is_in_the_trigger(workflow: Path) -> None:
    """A change to the composite (its cache key or path) re-runs its users."""
    on = _on(_load(workflow))
    for event in ("push", "pull_request"):
        spec = on.get(event)
        if isinstance(spec, dict) and "paths" in spec:
            assert f"{ACTION}/**" in spec["paths"], (
                f"{workflow.name} {event}.paths lacks {ACTION}/**"
            )


@pytest.mark.parametrize("dockerfile", _dockerfiles_with_nltk_data(), ids=_rel)
def test_docker_images_use_the_pinned_data(dockerfile: Path) -> None:
    text = dockerfile.read_text(encoding="utf-8")
    assert f"COPY {FETCH} " in text, f"{_rel(dockerfile)} does not copy {FETCH}"
    assert re.search(
        r"fetch_nltk_data\.py\s+--dest\s+/usr/share/nltk_data", text
    ), f"{_rel(dockerfile)} does not fetch into /usr/share/nltk_data"


def test_docker_scan_covers_every_python_image() -> None:
    found = {_rel(p) for p in _dockerfiles_with_nltk_data()}
    assert found == {
        "docker/python-inference/Dockerfile",
        "docker/python-inference/Dockerfile.cpu",
        "docker/python-inference/Dockerfile.cpu.distroless",
        "docker/python-train/Dockerfile",
        "docker/webui/Dockerfile",
        "docker/webui/Dockerfile.distroless",
        "docker/wyoming/Dockerfile",
    }


def test_hf_space_bundle_ships_the_fetch_script() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "prepare_hf_space_bundle", REPO_ROOT / "scripts/prepare_hf_space_bundle.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert "fetch_nltk_data.py" in module.REPO_FILES.values()
    app = (REPO_ROOT / "huggingface-space/app.py").read_text(encoding="utf-8")
    assert "fetch_nltk_data" in app


def test_wheel_consumer_check_reads_the_pinned_data() -> None:
    runner = (REPO_ROOT / "scripts/run_python_license_consumer.py").read_text(
        encoding="utf-8"
    )
    assert FETCH in runner
    assert "NLTK_DATA" in runner
