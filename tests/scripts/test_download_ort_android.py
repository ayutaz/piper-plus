"""Retry and fallback behaviour of scripts/download_ort_android.sh (Issue #1222).

Maven Central answered the Kotlin CI's AAR download with HTTP 429 on both
official hosts; the script retried every 5 seconds (a fixed ``--retry-delay``
turns off curl's exponential backoff), gave up after about 25 seconds per
host, and its same-repository artifact fallback ran only for
pull requests, so a push to dev had no way out.

The behavioural tests run the real script with fake ``curl`` and ``sleep``
on PATH, so no network is touched and no time is spent waiting. Success
needs bytes whose SHA-256 matches the pin, so those tests run a copy of the
script whose pin is replaced by the hash of the fake body; the SHA mismatch
test runs the script unchanged.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "scripts" / "download_ort_android.sh"
WORKFLOWS = ROOT / ".github" / "workflows"
PINNED_SHA = "07a8f71ef890afed8c6087a56220e6d558a492804276ee2dd7cb7f6262242027"
APACHE = "https://repo.maven.apache.org/"
REPO1 = "https://repo1.maven.org/"
BODY = b"fake onnxruntime-android aar bytes\n"

# Policy constants of the script (asserted, not imported, so a silent change
# of the policy fails here).
MAX_ATTEMPTS = 8
BASE_DELAY = 5
MAX_DELAY = 60
RETRY_BUDGET = 180

posix_only = pytest.mark.skipif(
    os.name == "nt",
    reason="the downloader runs only on Linux runners; PATH shims need a POSIX shell",
)

FAKE_CURL = r"""#!/bin/sh
# Fake curl: answers each Maven call with the next line of $FAKE_CURL_SCRIPT
# ("<status>" or "<status>|<Retry-After value>", or "rc<N>" for a transport
# error). Calls to api.github.com are logged separately and fail.
headers=""; output=""; url=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dump-header|-D) headers=$2; shift 2 ;;
    --output|-o) output=$2; shift 2 ;;
    --write-out|-w|--header|-H|--connect-timeout|--max-time|--retry|--retry-delay|--retry-max-time) shift 2 ;;
    -*) shift ;;
    *) url=$1; shift ;;
  esac
done
case "$url" in
  https://api.github.com/*) echo "$url" >> "$FAKE_API_LOG"; exit 22 ;;
esac
echo "$url" >> "$FAKE_CURL_LOG"
n=$(wc -l < "$FAKE_CURL_LOG" | tr -d ' ')
line=$(sed -n "${n}p" "$FAKE_CURL_SCRIPT")
[ -n "$line" ] || line=429
status=${line%%|*}
retry_after=""
case "$line" in *"|"*) retry_after=${line#*|} ;; esac
case "$status" in
  rc*) printf '000'; exit "${status#rc}" ;;
esac
if [ -n "$headers" ]; then
  {
    printf 'HTTP/2 %s\r\n' "$status"
    [ -n "$retry_after" ] && printf 'Retry-After: %s\r\n' "$retry_after"
    printf '\r\n'
  } > "$headers"
fi
if [ "$status" = 200 ]; then cat "$FAKE_BODY" > "$output"; else printf 'busy' > "$output"; fi
printf '%s' "$status"
"""

FAKE_SLEEP = """#!/bin/sh
echo "$1" >> "$FAKE_SLEEP_LOG"
"""


def _write_exe(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


def _run(
    tmp_path: Path,
    responses: list[str],
    *,
    body: bytes = BODY,
    pin_body: bool = True,
    env_extra: dict[str, str] | None = None,
):
    work = tmp_path / "work"
    fake_bin = tmp_path / "bin"
    work.mkdir()
    fake_bin.mkdir()
    _write_exe(fake_bin / "curl", FAKE_CURL)
    _write_exe(fake_bin / "sleep", FAKE_SLEEP)
    if shutil.which("sha256sum") is None:  # older macOS: same -c format
        _write_exe(fake_bin / "sha256sum", '#!/bin/sh\nexec shasum -a 256 "$@"\n')

    script_text = SCRIPT.read_text(encoding="utf-8")
    assert PINNED_SHA in script_text
    if pin_body:
        script_text = script_text.replace(PINNED_SHA, hashlib.sha256(body).hexdigest())
    script = tmp_path / "download_ort_android.sh"
    script.write_text(script_text, encoding="utf-8")

    (tmp_path / "body").write_bytes(body)
    (tmp_path / "responses").write_text("\n".join(responses) + "\n", encoding="utf-8")
    logs = {name: tmp_path / f"{name}.log" for name in ("curl", "api", "sleep")}
    for log in logs.values():
        log.write_text("", encoding="utf-8")

    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("GITHUB_")
    }
    env.update(
        PATH=f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        FAKE_BODY=str(tmp_path / "body"),
        FAKE_CURL_SCRIPT=str(tmp_path / "responses"),
        FAKE_CURL_LOG=str(logs["curl"]),
        FAKE_API_LOG=str(logs["api"]),
        FAKE_SLEEP_LOG=str(logs["sleep"]),
    )
    env.update(env_extra or {})
    output = work / "ort.aar"
    result = subprocess.run(
        ["bash", str(script), "1.20.0", str(output)],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    calls = logs["curl"].read_text(encoding="utf-8").splitlines()
    sleeps = [int(s) for s in logs["sleep"].read_text(encoding="utf-8").split()]
    api = logs["api"].read_text(encoding="utf-8").splitlines()
    leftovers = sorted(p.name for p in work.iterdir() if p.name != "ort.aar")
    return result, output, calls, sleeps, api, leftovers


@posix_only
def test_429_then_success_retries_same_host_with_backoff(tmp_path):
    result, output, calls, sleeps, _, leftovers = _run(tmp_path, ["429", "200"])
    assert result.returncode == 0, result.stderr
    assert output.read_bytes() == BODY
    assert [c.startswith(APACHE) for c in calls] == [True, True]
    assert sleeps == [BASE_DELAY]
    assert leftovers == []


@posix_only
def test_backoff_doubles_without_retry_after(tmp_path):
    result, output, calls, sleeps, _, _ = _run(
        tmp_path, ["429", "503", "429", "502", "200"]
    )
    assert result.returncode == 0, result.stderr
    assert sleeps == [5, 10, 20, 40]
    assert all(c.startswith(APACHE) for c in calls)


@posix_only
def test_retry_after_seconds_is_honoured(tmp_path):
    result, _, _, sleeps, _, _ = _run(tmp_path, ["429|17", "200"])
    assert result.returncode == 0, result.stderr
    assert sleeps == [17]


@posix_only
def test_retry_after_is_capped(tmp_path):
    result, _, _, sleeps, _, _ = _run(tmp_path, ["429|3600", "200"])
    assert result.returncode == 0, result.stderr
    assert sleeps == [MAX_DELAY]


@posix_only
def test_retry_after_http_date_falls_back_to_backoff(tmp_path):
    result, _, _, sleeps, _, _ = _run(
        tmp_path, ["429|Wed, 21 Oct 2026 07:28:00 GMT", "200"]
    )
    assert result.returncode == 0, result.stderr
    assert sleeps == [BASE_DELAY]


@posix_only
def test_transport_error_is_retried(tmp_path):
    result, _, calls, sleeps, _, _ = _run(tmp_path, ["rc7", "200"])
    assert result.returncode == 0, result.stderr
    assert len(calls) == 2
    assert sleeps == [BASE_DELAY]


@posix_only
def test_persistent_429_is_bounded_per_host_then_fails(tmp_path):
    result, output, calls, sleeps, api, leftovers = _run(tmp_path, ["429"] * 100)
    assert result.returncode == 1
    assert not output.exists()
    apache = [c for c in calls if c.startswith(APACHE)]
    repo1 = [c for c in calls if c.startswith(REPO1)]
    assert 2 <= len(apache) <= MAX_ATTEMPTS
    assert 2 <= len(repo1) <= MAX_ATTEMPTS
    assert len(apache) + len(repo1) == len(calls)
    assert max(sleeps) <= MAX_DELAY
    assert sum(sleeps) <= 2 * RETRY_BUDGET
    # The first host's waits stop at the budget, then the second host starts.
    assert sum(sleeps[: len(apache) - 1]) == RETRY_BUDGET
    assert api == []  # no GitHub event: the artifact fallback stays off
    assert "Failed to download and verify" in result.stderr
    assert leftovers == []


@posix_only
def test_not_found_is_not_retried(tmp_path):
    result, _, calls, sleeps, _, _ = _run(tmp_path, ["404", "200"])
    assert result.returncode == 0, result.stderr
    assert [c.startswith(APACHE) for c in calls] == [True, False]
    assert sleeps == []


@posix_only
def test_sha_mismatch_moves_on_without_retry_and_keeps_nothing(tmp_path):
    result, output, calls, sleeps, _, leftovers = _run(
        tmp_path, ["200", "200"], pin_body=False
    )
    assert result.returncode == 1
    assert not output.exists()
    assert [c.startswith(APACHE) for c in calls] == [True, False]
    assert sleeps == []
    assert leftovers == []


FALLBACK_ENV = {
    "GITHUB_REPOSITORY": "ayutaz/piper-plus",
    "GITHUB_TOKEN": "dummy-token",
}


@posix_only
@pytest.mark.parametrize(
    ("event", "ref", "attempted"),
    [
        ("pull_request", "refs/pull/1/merge", True),
        ("push", "refs/heads/dev", True),
        ("push", "refs/heads/main", False),
        ("push", "refs/tags/kotlin-g2p-v1.1.0", False),
        ("workflow_dispatch", "refs/heads/dev", False),
        ("schedule", "refs/heads/dev", False),
    ],
)
def test_artifact_fallback_runs_for_pull_requests_and_dev_pushes(
    tmp_path, event, ref, attempted
):
    env = dict(FALLBACK_ENV, GITHUB_EVENT_NAME=event, GITHUB_REF=ref)
    result, output, _, _, api, _ = _run(tmp_path, ["404", "404"], env_extra=env)
    # The fake GitHub API fails, so the fallback never produces bytes.
    assert result.returncode == 1
    assert not output.exists()
    assert bool(api) is attempted
    if attempted:
        assert api[0].endswith("/actions/runs/46845377566")


@posix_only
def test_artifact_fallback_needs_a_token(tmp_path):
    env = {
        "GITHUB_REPOSITORY": "ayutaz/piper-plus",
        "GITHUB_EVENT_NAME": "push",
        "GITHUB_REF": "refs/heads/dev",
    }
    result, _, _, _, api, _ = _run(tmp_path, ["404", "404"], env_extra=env)
    assert result.returncode == 1
    assert api == []


def test_script_has_no_fixed_retry_delay_and_keeps_sha_check():
    text = SCRIPT.read_text(encoding="utf-8")
    assert "--retry-delay" not in text
    assert f"max_attempts={MAX_ATTEMPTS}" in text
    assert f"base_delay={BASE_DELAY}" in text
    assert f"max_delay={MAX_DELAY}" in text
    assert f"retry_budget={RETRY_BUDGET}" in text
    assert text.count("sha256sum -c -") >= 2  # Maven bytes and artifact bytes


def _token_expressions(workflow: str) -> list[str]:
    text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
    blocks = re.findall(
        r"GITHUB_TOKEN: (\$\{\{[^\n]*\}\})\n(?:[^\n]*\n){0,4}?[^\n]*download_ort_android\.sh",
        text,
    )
    assert blocks, f"{workflow}: no GITHUB_TOKEN next to download_ort_android.sh"
    return blocks


ORT_CACHE_ACTION = WORKFLOWS.parent / "actions" / "ort-cache" / "action.yml"


def _ort_cache_token_expression() -> str:
    """The GITHUB_TOKEN the shared ORT download composite passes (#1099)."""
    text = ORT_CACHE_ACTION.read_text(encoding="utf-8")
    assert "download_ort_android.sh" in text
    tokens = re.findall(r"GITHUB_TOKEN: (\$\{\{[^\n]*\}\})\n", text)
    assert len(tokens) == 1, tokens
    return tokens[0]


def _uses_ort_cache_for_android(workflow: str) -> bool:
    text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
    return bool(
        re.search(r"uses: \./\.github/actions/ort-cache\n\s+with:\n\s+package: android", text)
    )


def test_kotlin_ci_passes_token_on_dev_push():
    # Android downloads go through ./.github/actions/ort-cache, which passes
    # the token on PRs and dev pushes so the pinned fallback can be used.
    assert _uses_ort_cache_for_android("kotlin-g2p-ci.yml")
    assert _uses_ort_cache_for_android("android-build.yml")
    expr = _ort_cache_token_expression()
    assert "github.event_name == 'pull_request'" in expr
    assert "github.event_name == 'push'" in expr
    assert "github.ref == 'refs/heads/dev'" in expr


def test_release_workflow_keeps_official_only_download():
    # The release builds on tag pushes: the composite passes the token only
    # on a PR or a push to dev, and download_ort_android.sh refuses the
    # fallback for any other push, so a release uses Maven Central only.
    assert _uses_ort_cache_for_android("release-kotlin-g2p.yml")
    expr = _ort_cache_token_expression()
    assert expr == (
        "${{ (github.event_name == 'pull_request' || (github.event_name == 'push' "
        "&& github.ref == 'refs/heads/dev')) && github.token || '' }}"
    )
    on = yaml.safe_load((WORKFLOWS / "release-kotlin-g2p.yml").read_text(encoding="utf-8"))[True]
    assert set(on["push"]) == {"tags"}


def test_release_verify_maven_fetch_uses_curl_backoff():
    """#1191: a fixed --retry-delay 10 kept hitting the 429 for 20 minutes."""
    text = (WORKFLOWS / "release-verify.yml").read_text(encoding="utf-8")
    start = text.index("name: Verify Maven Central availability + SLSA")
    step = text[start : text.index("- name:", start + 1)]
    assert "--retry-all-errors" in step
    assert "--retry-max-time 1200" in step
    assert "--retry-delay" not in step
