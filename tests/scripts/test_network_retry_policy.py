"""Focused regression guards for Issue #1102 network retry policy."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"


def _git_bash_executable() -> str:
    """Use Git for Windows Bash, never the WSL launcher."""
    if os.name != "nt":
        bash = shutil.which("bash")
        assert bash and Path(bash).is_file(), "Bash is required for this test"
        return bash
    candidates = []
    for variable in ("ProgramW6432", "PROGRAMFILES", "ProgramFiles"):
        root = os.environ.get(variable)
        if root:
            candidates.append(Path(root) / "Git" / "bin" / "bash.exe")
    git = shutil.which("git.exe") or shutil.which("git")
    if git:
        candidates.append(Path(git).resolve().parent.parent / "bin" / "bash.exe")
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise AssertionError("Git for Windows Bash is required; refusing WSL bash")


def _git_bash_path(path: Path, *, windows: bool | None = None) -> str:
    """Render a native path for Git Bash without colon-joining drive letters."""
    windows = os.name == "nt" if windows is None else windows
    rendered = path.as_posix()
    if windows and len(rendered) >= 2 and rendered[1] == ":":
        return f"/{rendered[0].lower()}{rendered[2:]}"
    return rendered


def test_workflow_apt_invocations_use_bounded_acquire_retries():
    lines = [
        line
        for workflow in WORKFLOWS.glob("*.yml")
        for line in workflow.read_text(encoding="utf-8").splitlines()
        if re.search(r"\bapt-get\s+(?:update|install)", line)
    ]
    assert not lines, f"unbounded workflow apt invocation(s): {lines}"
    retry_lines = [
        line
        for workflow in WORKFLOWS.glob("*.yml")
        for line in workflow.read_text(encoding="utf-8").splitlines()
        if "apt-get -o Acquire::Retries=3" in line
    ]
    assert len(retry_lines) >= 30


def test_retry_downloads_stage_before_parsing_or_executing():
    cpp = (ROOT / ".github/workflows/_build-test-cpp.yml").read_text(encoding="utf-8")
    integration = (ROOT / ".github/workflows/integration-tests-issue-426.yml").read_text(encoding="utf-8")
    # The C++ jobs copy the post9 dictionary cmake extracted instead of
    # downloading one (#1075); a curl that comes back must stage to a file.
    assert "curl" not in cpp or ("curl --fail" in cpp and "--output" in cpp)
    assert "curl" in integration and '--output "$RUNNER_TEMP/uv-install.sh"' in integration
    assert "| tar" not in cpp
    assert "| sh" not in integration


def test_nuget_helper_retries_and_still_verifies():
    """The shared helper retries transient errors without dropping its checks."""
    text = (ROOT / "scripts/install_onnxruntime_nuget.sh").read_text(encoding="utf-8")
    assert "curl --fail --silent --show-error --location --retry 3 --retry-delay 5" in text
    assert "--retry-all-errors" not in text  # a 404 must still fail at once
    assert "shasum -a 512 -c" in text


def test_raw_release_and_ort_downloads_have_bounded_retries():
    cpp = (WORKFLOWS / "_build-test-cpp.yml").read_text(encoding="utf-8")
    assert "for ($attempt = 1; $attempt -le 3; $attempt++)" in cpp
    assert "Start-Sleep -Seconds 5" in cpp
    assert 'Invoke-WebRequest -Uri $url -OutFile $tmpPackage' in cpp

    lint = (WORKFLOWS / "lint-gates.yml").read_text(encoding="utf-8")
    assert lint.count("--retry 3 --retry-delay 5 --retry-all-errors") >= 4

    release = (WORKFLOWS / "release-verify.yml").read_text(encoding="utf-8")
    assert 'curl --fail --silent --location --retry 3 --retry-delay 5' in release
    assert 'curl -fsSL --retry 3 --retry-delay 5 --retry-all-errors' in release


def test_go_native_downloads_have_bounded_retries():
    openjtalk = (ROOT / "src/go/scripts/build-openjtalk.sh").read_text(encoding="utf-8")
    assert 'wget -q --tries=3 --waitretry=5 --timeout=60 "$url" -O' in openjtalk
    dockerfile = (ROOT / "src/go/docker/Dockerfile").read_text(encoding="utf-8")
    assert "wget -q --tries=3 --waitretry=5 --timeout=60" in dockerfile
    assert "sha512sum -c /tmp/ort.sha512" in dockerfile


def test_native_npm_paths_retry_with_existing_lock_where_available():
    ci = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    parity = (WORKFLOWS / "runtime-parity-deep.yml").read_text(encoding="utf-8")
    rtf = (WORKFLOWS / "multi-runtime-rtf.yml").read_text(encoding="utf-8")

    for text in (ci, parity, rtf):
        # The npm download cache is keyed on the lock file (restored on every
        # ref, saved on dev only through ./.github/actions/npm-cache, #1099).
        assert "uses: ./.github/actions/npm-cache" in text
        assert "dependency-path: src/wasm/openjtalk-web/package-lock.json" in text
        assert "for attempt in 1 2 3" in text
        assert 'if [ "$attempt" -lt 3 ]; then sleep 15; fi' in text
    assert "npm ci --ignore-scripts --no-audit --no-fund &&" in parity
    assert 'npm install --ignore-scripts --no-save --no-audit --no-fund "@piper-plus/g2p@file:../g2p"' in parity
    assert 'npm install --no-save "@piper-plus/g2p@file:../g2p"' in ci
    assert "if npm ci; then" in rtf


@pytest.mark.parametrize("succeed_on", [None, 3])
def test_mocked_native_install_retry_is_bounded(tmp_path: Path, succeed_on: int | None):
    """Exercise the three-attempt contract without touching a registry."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    attempts = tmp_path / "attempts"
    fake_npm = fake_bin / "npm"
    fake_npm.write_text(
        "#!/bin/sh\n"
        "n=\"$(wc -l < \"$ATTEMPTS\" 2>/dev/null || echo 0)\"\n"
        "n=$((n + 1)); echo \"$n\" >> \"$ATTEMPTS\"\n"
        + (f"[ \"$n\" -eq {succeed_on} ] && exit 0\n" if succeed_on else "")
        + "exit 1\n",
        encoding="utf-8",
    )
    fake_npm.chmod(0o755)
    retry_script = """
set -euo pipefail
for attempt in 1 2 3; do
  if npm install --no-save native-package; then exit 0; fi
done
exit 1
"""
    bash = _git_bash_executable()
    shell_bin = _git_bash_path(fake_bin)
    env = dict(os.environ, ATTEMPTS=_git_bash_path(attempts))
    result = subprocess.run(
        [bash, "-c", f'export PATH="{shell_bin}:$PATH"\n' + retry_script],
        cwd=tmp_path,
        env=env,
        check=False,
    )
    assert result.returncode == (0 if succeed_on else 1)
    assert attempts.read_text(encoding="utf-8").splitlines() == ["1", "2", "3"]


def test_git_bash_path_converts_windows_drive_without_colon_joining():
    """The synthetic Windows form is safe for ``export PATH=...`` in Bash."""
    assert _git_bash_path(Path("C:/runner/temp/bin"), windows=True) == "/c/runner/temp/bin"


# --- every workflow / composite action download (#1102) ---------------------

ACTIONS = ROOT / ".github" / "actions"
# Loops over its own attempts (MAX_RETRIES / RETRY_DELAY) around the upload.
CURL_OWN_RETRY_LOOP = {".github/actions/retry-upload/action.yml"}
_CURL_CMD = re.compile(r"(?:^|\$\(|[;|&]\s*|\b(?:if|then|do|!)\s+)curl\s")
_NPM_INSTALL = re.compile(r"^\s*(?:if\s+!?\s*)?npm\s+(?:ci|install|i)\b(.*)$")


def _run_blocks() -> list[tuple[str, str]]:
    """``(file, run script)`` for every workflow and composite action step."""
    import yaml

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "run" and isinstance(value, str):
                    yield value
                else:
                    yield from walk(value)
        elif isinstance(node, list):
            for value in node:
                yield from walk(value)

    files = sorted(WORKFLOWS.glob("*.yml")) + sorted(ACTIONS.rglob("action.yml"))
    assert len(files) > 50
    return [
        (path.relative_to(ROOT).as_posix(), run)
        for path in files
        for run in walk(yaml.safe_load(path.read_text(encoding="utf-8")))
    ]


def _commands(run: str) -> list[str]:
    """Shell lines with backslash continuations joined; comments dropped."""
    joined = re.sub(r"\\\n\s*", " ", run)
    return [
        line.strip()
        for line in joined.splitlines()
        if line.strip() and not line.strip().startswith(("#", "echo "))
    ]


def test_every_external_curl_has_bounded_retries():
    """A transient registry / CDN error retries instead of failing the job.

    Requests to the job's own server (localhost health checks) poll in their
    own loops and are not downloads.
    """
    missing = [
        f"{name}: {cmd[:120]}"
        for name, run in _run_blocks()
        if name not in CURL_OWN_RETRY_LOOP
        for cmd in _commands(run)
        if _CURL_CMD.search(cmd)
        and "--retry" not in cmd
        and not re.search(r"\b(?:localhost|127\.0\.0\.1)\b", cmd)
    ]
    assert not missing, "curl without --retry:\n" + "\n".join(missing)


def test_no_download_is_piped_into_a_shell():
    """Download to a file with retries first; a cut-off pipe runs half a script."""
    piped = [
        f"{name}: {cmd[:120]}"
        for name, run in _run_blocks()
        for cmd in _commands(run)
        if re.search(r"\b(?:curl|wget)\b[^|]*\|\s*(?:sudo\s+)?(?:sh|bash)\b", cmd)
    ]
    assert not piped, "\n".join(piped)


def test_every_local_npm_install_retries_or_skips_install_scripts():
    """npm's fetch-retries do not cover a postinstall download (ORT's CDN).

    A project install either skips install scripts or retries the whole
    install up to three times. Global tool installs and lockfile-only
    resolution run no project install scripts.
    """
    missing = []
    for name, run in _run_blocks():
        for cmd in _commands(run):
            match = _NPM_INSTALL.match(cmd)
            if not match:
                continue
            flags = match.group(1)
            if re.search(r"(?:^|\s)(?:-g|--global|--package-lock-only|--ignore-scripts)\b", flags):
                continue
            if "for attempt in 1 2 3" not in run:
                missing.append(f"{name}: {cmd}")
    assert not missing, "npm install without retry:\n" + "\n".join(missing)


def test_syft_is_fetched_with_retries_before_any_sbom_action():
    """sbom-action downloads syft on first use; fetch it once, with retries.

    anchore/sbom-action/download-syft puts syft in the tool cache, and every
    later sbom-action step of the job finds it there instead of downloading.
    """
    import yaml

    doc = yaml.safe_load((WORKFLOWS / "sbom.yml").read_text(encoding="utf-8"))
    for job_id, job in doc["jobs"].items():
        steps = job.get("steps") or []
        uses = [str(s.get("uses", "")) for s in steps]
        sbom = [i for i, u in enumerate(uses) if u.startswith("anchore/sbom-action@")]
        if not sbom:
            continue
        version = uses[sbom[0]].split("@", 1)[1]
        fetches = [
            i
            for i, u in enumerate(uses)
            if u == f"anchore/sbom-action/download-syft@{version}"
        ]
        assert len(fetches) == 3, f"{job_id}: expected 3 download-syft attempts"
        assert max(fetches) < sbom[0], f"{job_id}: syft fetched after first use"
        first, second, third = (steps[i] for i in fetches)
        assert first.get("continue-on-error") is True
        assert second.get("continue-on-error") is True
        assert "outcome == 'failure'" in str(second.get("if", ""))
        assert "continue-on-error" not in third  # the last attempt fails the job
        assert "outcome == 'failure'" in str(third.get("if", ""))
