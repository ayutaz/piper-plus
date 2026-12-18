"""Unit tests for scripts/check_action_sha_drift.py (T-002)."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_action_sha_drift.py"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "action-sha-drift"


def _load_module():
    # Ensure platform_utils is importable from scripts/
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "check_action_sha_drift",
        SCRIPT_PATH,
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def drift():
    return _load_module()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Fake repo root; the gate scans .github/workflows and .github/actions."""
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    return tmp_path


@pytest.fixture
def workflow_dir(repo: Path) -> Path:
    return repo / ".github" / "workflows"


def _composite(repo: Path, name: str, body: str) -> Path:
    p = repo / ".github" / "actions" / name / "action.yml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(body, encoding="utf-8")
    return p


def _baseline(path: Path, expected: int, allowlist: list[tuple[str, str]]) -> Path:
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "generated_at": "2026-01-01T00:00:00Z",
                "expected_total_pins": expected,
                "allowlist": [
                    {
                        "action": a,
                        "sha": s,
                        "resolved_tag": "v1",
                        "verified_at": "2026-01-01T00:00:00Z",
                    }
                    for a, s in allowlist
                ],
                "ignore_actions": [],
            }
        ),
        encoding="utf-8",
    )
    return path


def _write_workflow(d: Path, name: str, body: str) -> Path:
    p = d / name
    p.write_text(body, encoding="utf-8")
    return p


def test_collect_sha_pins_only_extracts_40hex(drift, workflow_dir: Path):
    _write_workflow(
        workflow_dir,
        "wf.yml",
        """
jobs:
  build:
    steps:
      - uses: actions/checkout@v6.0.2
      - uses: dawidd6/action-download-artifact@8a338493df3d275e4a7a63bcff3b8fe97e51a927  # v19
      - uses: ./.github/actions/local-thing
      - uses: foo/bar@v4
""",
    )
    pins = drift.collect_sha_pins(workflow_dir.parent.parent)
    assert pins == [
        (
            "dawidd6/action-download-artifact",
            "8a338493df3d275e4a7a63bcff3b8fe97e51a927",
        ),
    ]


def test_collect_sha_pins_handles_subpath_uses(drift, workflow_dir: Path):
    _write_workflow(
        workflow_dir,
        "wf.yml",
        """
jobs:
  build:
    steps:
      - uses: foo/bar/subpath@1111111111111111111111111111111111111111
""",
    )
    pins = drift.collect_sha_pins(workflow_dir.parent.parent)
    assert pins == [("foo/bar/subpath", "1111111111111111111111111111111111111111")]


def test_run_drift_check_ok_status(drift):
    pins = [("foo/bar", "a" * 40)]
    baseline = {"ignore_actions": []}

    def resolver(action: str, sha: str):
        return {"status": "ok", "resolved_tag": "v1.2.3"}

    results = drift.run_drift_check(pins, baseline, resolver)
    assert results == [
        {
            "action": "foo/bar",
            "sha": "a" * 40,
            "status": "ok",
            "resolved_tag": "v1.2.3",
        }
    ]


def test_run_drift_check_dangling_status(drift):
    pins = [("foo/bar", "b" * 40)]

    def resolver(action: str, sha: str):
        return {"status": "dangling", "error": "tag not reachable"}

    results = drift.run_drift_check(pins, {}, resolver)
    assert results[0]["status"] == "dangling"


def test_run_drift_check_force_pushed_status(drift):
    pins = [("foo/bar", "c" * 40)]

    def resolver(action: str, sha: str):
        return {"status": "force-pushed", "error": "404 not found"}

    results = drift.run_drift_check(pins, {}, resolver)
    assert results[0]["status"] == "force-pushed"


def test_run_drift_check_respects_ignore_actions(drift):
    pins = [("ignored/thing", "d" * 40), ("foo/bar", "e" * 40)]
    baseline = {"ignore_actions": ["ignored/thing"]}

    def resolver(action: str, sha: str):
        # Should never be called for ignored/thing.
        assert action != "ignored/thing"
        return {"status": "ok", "resolved_tag": "v1"}

    results = drift.run_drift_check(pins, baseline, resolver)
    statuses = [r["status"] for r in results]
    assert statuses == ["ignored", "ok"]


def test_main_silent_zero_fails_when_pin_count_dropped(
    drift,
    workflow_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
):
    # 1 pin scanned but expected_total_pins=10 → ratio 0.1 < 0.5 → failure.
    # A warning alone was printed on every run for months (expected 3, saw 1)
    # and nobody acted on it, so the lower bound is a hard failure now.
    _write_workflow(
        workflow_dir,
        "wf.yml",
        """
jobs:
  build:
    steps:
      - uses: foo/bar@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
""",
    )
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "generated_at": "2026-01-01T00:00:00Z",
                "expected_total_pins": 10,
                "allowlist": [
                    {
                        "action": "foo/bar",
                        "sha": "a" * 40,
                        "resolved_tag": "v1",
                        "verified_at": "2026-01-01T00:00:00Z",
                    }
                ],
                "ignore_actions": [],
            }
        )
    )
    rc = drift.main(
        [
            "--repo-root",
            str(workflow_dir.parent.parent),
            "--baseline",
            str(baseline_path),
            "--offline",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert "::error::Collected pins (1)" in captured.err
    assert "Collected pins (1 actions): foo/bar@aaaaaaa" in captured.err


def test_main_defensive_log_always_emitted_even_when_zero_pins(
    drift,
    workflow_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
):
    # uses: lines exist but none is a SHA pin → 0 pins is a real answer, and
    # the defensive log MUST still appear.
    _write_workflow(
        workflow_dir,
        "wf.yml",
        "jobs:\n  b:\n    steps:\n      - uses: actions/checkout@v6.1.0\n",
    )
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "generated_at": "2026-01-01T00:00:00Z",
                "expected_total_pins": 0,
                "allowlist": [],
                "ignore_actions": [],
            }
        )
    )
    rc = drift.main(
        [
            "--repo-root",
            str(workflow_dir.parent.parent),
            "--baseline",
            str(baseline_path),
            "--offline",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert "Collected pins (0 actions): (none)" in captured.err


def test_main_zero_uses_lines_fails_closed(
    drift, workflow_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture
):
    """An empty workflows dir means discovery is broken, not "no drift"."""
    baseline_path = _baseline(tmp_path / "baseline.json", 0, [])
    rc = drift.main(
        [
            "--repo-root",
            str(workflow_dir.parent.parent),
            "--baseline",
            str(baseline_path),
            "--offline",
        ]
    )
    assert rc == 1
    assert "0 uses: lines" in capsys.readouterr().err


def test_main_missing_workflows_dir_fails(drift, tmp_path: Path, capsys):
    baseline_path = _baseline(tmp_path / "baseline.json", 0, [])
    rc = drift.main(
        ["--repo-root", str(tmp_path / "nowhere"), "--baseline", str(baseline_path)]
    )
    assert rc == 1
    assert "not found" in capsys.readouterr().err


def test_main_offline_dangling_when_sha_not_in_baseline(
    drift,
    workflow_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
):
    _write_workflow(
        workflow_dir,
        "wf.yml",
        """
jobs:
  build:
    steps:
      - uses: foo/bar@1234567890abcdef1234567890abcdef12345678
""",
    )
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "generated_at": "2026-01-01T00:00:00Z",
                "expected_total_pins": 1,
                "allowlist": [],  # empty — pin is not allowlisted → dangling.
                "ignore_actions": [],
            }
        )
    )
    rc = drift.main(
        [
            "--repo-root",
            str(workflow_dir.parent.parent),
            "--baseline",
            str(baseline_path),
            "--offline",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert "**DANGLING**" in captured.out
    assert "Summary: total=1, dangling=1" in captured.out


def test_main_rejects_unknown_schema_version(
    drift,
    workflow_dir: Path,
    tmp_path: Path,
):
    _write_workflow(workflow_dir, "wf.yml", "      - uses: actions/checkout@v6.1.0\n")
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps(
            {
                "schema_version": 99,
                "expected_total_pins": 0,
                "allowlist": [],
                "ignore_actions": [],
            }
        )
    )
    with pytest.raises(ValueError, match="schema_version"):
        drift.main(
            [
                "--repo-root",
                str(workflow_dir.parent.parent),
                "--baseline",
                str(baseline_path),
                "--offline",
            ]
        )


def test_resolve_sha_via_api_returns_force_pushed_on_404(
    drift,
    monkeypatch: pytest.MonkeyPatch,
):
    import urllib.error

    def fake_urlopen(req, timeout=10.0):
        raise urllib.error.HTTPError(
            url=req.full_url,
            code=404,
            msg="Not Found",
            hdrs={},
            fp=io.BytesIO(b""),
        )

    monkeypatch.setattr(
        "urllib.request.urlopen",
        fake_urlopen,
    )
    result = drift.resolve_sha_via_api("foo/bar", "a" * 40)
    assert result["status"] == "force-pushed"
    assert "404" in result["error"]


def test_resolve_sha_via_api_returns_ok_on_200(
    drift,
    monkeypatch: pytest.MonkeyPatch,
):
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return json.dumps(
                {
                    "sha": "a" * 40,
                    "html_url": "https://github.com/foo/bar/commit/aaaa",
                }
            ).encode("utf-8")

    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=10.0: FakeResponse(),
    )
    result = drift.resolve_sha_via_api("foo/bar", "a" * 40)
    assert result["status"] == "ok"
    assert result["resolved_tag"] == "(commit-only)"


def test_fixture_baseline_ok_round_trip(drift, tmp_path: Path):
    """baseline_ok fixture should produce all-ok against itself."""
    fixture = FIXTURES / "baseline_ok.json"
    assert fixture.exists(), f"Missing fixture: {fixture}"
    baseline = json.loads(fixture.read_text(encoding="utf-8"))
    assert baseline["schema_version"] == 1
    pins = [(a["action"], a["sha"]) for a in baseline["allowlist"]]
    resolver = drift._offline_resolver(baseline)
    results = drift.run_drift_check(pins, baseline, resolver)
    assert all(r["status"] == "ok" for r in results)


def test_fixture_baseline_half_missing_triggers_silent_zero(
    drift,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
    workflow_dir: Path,
):
    """baseline_half_missing fixture has expected_total_pins=10 but scanning
    finds 2 — silent-zero ratio (0.2) is below 0.5, so we expect a warning."""
    _write_workflow(
        workflow_dir,
        "wf.yml",
        """
jobs:
  build:
    steps:
      - uses: foo/bar@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
      - uses: foo/baz@bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
""",
    )
    fixture = FIXTURES / "baseline_half_missing.json"
    assert fixture.exists(), f"Missing fixture: {fixture}"
    rc = drift.main(
        [
            "--repo-root",
            str(workflow_dir.parent.parent),
            "--baseline",
            str(fixture),
            "--offline",
        ]
    )
    captured = capsys.readouterr()
    # Both pins are in the fixture allowlist, so the only failure is the
    # lower bound.
    assert rc == 1
    assert "::error::Collected pins (2)" in captured.err
    assert "expected_total_pins (10)" in captured.err


# --------------------------------------------------------------------------
# Scan range: the same files and the same uses: reading as check_action_pins.py
# --------------------------------------------------------------------------


def test_collect_sha_pins_scans_composite_actions(drift, repo: Path):
    _composite(
        repo,
        "helper",
        f"runs:\n  using: composite\n  steps:\n    - uses: foo/composite@{'c' * 40}\n",
    )
    assert drift.collect_sha_pins(repo) == [("foo/composite", "c" * 40)]


@pytest.mark.parametrize(
    "line",
    [
        f"      - uses: 'foo/bar@{'a' * 40}'\n",
        f'      - uses: "foo/bar@{"a" * 40}"  # v1.2.3\n',
        f"        uses: 'foo/bar@{'a' * 40}'\n",
    ],
)
def test_collect_sha_pins_strips_quotes(drift, repo: Path, workflow_dir: Path, line):
    _write_workflow(workflow_dir, "quoted.yml", line)
    assert drift.collect_sha_pins(repo) == [("foo/bar", "a" * 40)]


def test_collect_sha_pins_scans_yaml_extension(drift, repo: Path, workflow_dir: Path):
    _write_workflow(workflow_dir, "legacy.yaml", f"      - uses: foo/bar@{'a' * 40}\n")
    assert drift.collect_sha_pins(repo) == [("foo/bar", "a" * 40)]


def test_collect_sha_pins_skips_block_scalar(drift, repo: Path, workflow_dir: Path):
    _write_workflow(
        workflow_dir,
        "heredoc.yml",
        "      - run: |\n"
        f"          - uses: foo/example@{'e' * 40}\n"
        f"      - uses: foo/bar@{'a' * 40}\n",
    )
    assert drift.collect_sha_pins(repo) == [("foo/bar", "a" * 40)]


def test_scan_range_matches_check_action_pins(drift):
    """Both gates must read the same files the same way (#1057)."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import check_action_pins

    assert drift.iter_target_files is check_action_pins.iter_target_files
    assert drift.iter_uses_refs is check_action_pins.iter_uses_refs


# --------------------------------------------------------------------------
# A failed lookup is a failure, not a pass
# --------------------------------------------------------------------------


def _error_resolver(action: str, sha: str):
    return {"status": "error", "error": "HTTP 503"}


def test_main_exits_1_when_lookup_errors(
    drift, repo: Path, workflow_dir: Path, tmp_path: Path, capsys, monkeypatch
):
    """API outage / rate limit must not turn the gate green (#1057)."""
    _write_workflow(workflow_dir, "wf.yml", f"      - uses: foo/bar@{'a' * 40}\n")
    baseline_path = _baseline(tmp_path / "baseline.json", 1, [("foo/bar", "a" * 40)])
    monkeypatch.setattr(drift, "_api_resolver", lambda token: _error_resolver)
    rc = drift.main(
        ["--repo-root", str(repo), "--baseline", str(baseline_path), "--sleep", "0"]
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert "Summary: total=1, error=1" in captured.out
    assert "could not be verified" in captured.err


def test_update_baseline_refuses_to_write_after_lookup_error(
    drift, repo: Path, workflow_dir: Path, tmp_path: Path, monkeypatch
):
    """A half-resolved scan must not shrink the allowlist."""
    _write_workflow(workflow_dir, "wf.yml", f"      - uses: foo/bar@{'a' * 40}\n")
    baseline_path = _baseline(tmp_path / "baseline.json", 1, [("foo/bar", "a" * 40)])
    before = baseline_path.read_text(encoding="utf-8")
    monkeypatch.setattr(drift, "_api_resolver", lambda token: _error_resolver)
    rc = drift.main(
        [
            "--repo-root",
            str(repo),
            "--baseline",
            str(baseline_path),
            "--sleep",
            "0",
            "--update-baseline",
        ]
    )
    assert rc == 1
    assert baseline_path.read_text(encoding="utf-8") == before


class _FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return json.dumps({"html_url": "https://example.invalid/c"}).encode("utf-8")


def _flaky_urlopen(failures: list[BaseException]):
    calls = {"n": 0}

    def fake(req, timeout=10.0):
        calls["n"] += 1
        if failures:
            raise failures.pop(0)
        return _FakeResponse()

    return fake, calls


def _http_error(code: int):
    import urllib.error

    return urllib.error.HTTPError(
        url="https://api.github.com/x", code=code, msg="x", hdrs={}, fp=io.BytesIO(b"")
    )


def test_resolve_retries_transient_failures(drift, monkeypatch):
    import urllib.error

    fake, calls = _flaky_urlopen(
        [urllib.error.URLError("connection refused"), _http_error(502)]
    )
    monkeypatch.setattr("urllib.request.urlopen", fake)
    monkeypatch.setattr(drift.time, "sleep", lambda s: None)
    result = drift.resolve_sha_via_api("foo/bar", "a" * 40)
    assert result["status"] == "ok"
    assert calls["n"] == 3


def test_resolve_gives_up_after_retries(drift, monkeypatch):
    fake, calls = _flaky_urlopen([_http_error(503) for _ in range(10)])
    monkeypatch.setattr("urllib.request.urlopen", fake)
    monkeypatch.setattr(drift.time, "sleep", lambda s: None)
    result = drift.resolve_sha_via_api("foo/bar", "a" * 40)
    assert result["status"] == "error"
    assert calls["n"] == drift.MAX_ATTEMPTS


def test_resolve_does_not_retry_404(drift, monkeypatch):
    """404 is an answer (the SHA is gone), not a transient failure."""
    fake, calls = _flaky_urlopen([_http_error(404)])
    monkeypatch.setattr("urllib.request.urlopen", fake)
    monkeypatch.setattr(drift.time, "sleep", lambda s: None)
    result = drift.resolve_sha_via_api("foo/bar", "a" * 40)
    assert result["status"] == "force-pushed"
    assert calls["n"] == 1


# --------------------------------------------------------------------------
# The real tree
# --------------------------------------------------------------------------


def test_real_repo_passes_offline_against_committed_baseline(drift, capsys):
    """The committed baseline must match the committed tree: every SHA pin is
    allowlisted and the pin count is not below the lower bound."""
    assert drift.main(["--offline"]) == 0
    assert "::error::" not in capsys.readouterr().err


def test_resolve_treats_422_as_missing_commit(drift, monkeypatch):
    """GitHub answers 422 "No commit found for SHA" for a SHA that is not in
    an existing repo. It used to be reported as a generic error and pass."""
    fake, calls = _flaky_urlopen([_http_error(422)])
    monkeypatch.setattr("urllib.request.urlopen", fake)
    monkeypatch.setattr(drift.time, "sleep", lambda s: None)
    result = drift.resolve_sha_via_api("foo/bar", "a" * 40)
    assert result["status"] == "force-pushed"
    assert calls["n"] == 1
