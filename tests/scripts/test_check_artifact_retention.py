"""Unit tests for scripts/check_artifact_retention.py (M2 T-006)."""

from __future__ import annotations

import importlib.util
import sys
import textwrap
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_artifact_retention.py"


def _load_module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "check_artifact_retention",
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


def _spec_toml(mode: str = "warn") -> str:
    return textwrap.dedent(f"""
        [meta]
        spec_version = 1
        applies_to = ["github-actions"]
        canonical_reference = ".github/workflows/*.yml"
        forward_compat_policy = "strict"
        direction = "pre-impl"
        mode = "{mode}"

        [[categories]]
        name = "ephemeral"
        retention_days = 1

        [[categories]]
        name = "pr-debug"
        retention_days = 7

        [[categories]]
        name = "regression-baseline"
        retention_days = 30

        [[categories]]
        name = "release-publish"
        retention_days = 90
    """)


def _workflow_with_retention(value: int) -> str:
    return textwrap.dedent(f"""
        name: test
        on: push
        jobs:
          j:
            runs-on: ubuntu-24.04
            steps:
              - uses: actions/upload-artifact@v4
                with:
                  name: thing
                  path: out/
                  retention-days: {value}
    """)


def test_allowed_values(mod, tmp_path: Path):
    spec_path = tmp_path / "spec.toml"
    spec_path.write_text(_spec_toml())
    spec = mod.load_spec(spec_path)
    assert mod.allowed_values(spec) == {
        1: "ephemeral",
        7: "pr-debug",
        30: "regression-baseline",
        90: "release-publish",
    }


def test_scan_workflows_extracts_retention(mod, tmp_path: Path):
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    (wf_dir / "a.yml").write_text(_workflow_with_retention(7))
    (wf_dir / "b.yaml").write_text(_workflow_with_retention(30))
    findings = mod.scan_workflows(wf_dir)
    assert len(findings) == 2
    values = {f[2] for f in findings}
    assert values == {7, 30}


def test_scan_ignores_templated_value(mod, tmp_path: Path):
    """`retention-days: ${{ env.X }}` is out of scope — skip silently."""
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    body = _workflow_with_retention(7).replace(": 7", ": ${{ env.RETENTION }}")
    (wf_dir / "a.yml").write_text(body)
    assert mod.scan_workflows(wf_dir) == []


def test_evaluate_no_violations_for_aligned(mod, tmp_path: Path):
    spec_path = tmp_path / "spec.toml"
    spec_path.write_text(_spec_toml())
    spec = mod.load_spec(spec_path)
    findings = [(Path("a.yml"), 10, 7), (Path("b.yml"), 5, 30)]
    violations, workflows, steps = mod.evaluate(spec, findings)
    assert violations == []
    assert workflows == 2
    assert steps == 2


def test_evaluate_flags_14_days(mod, tmp_path: Path):
    spec_path = tmp_path / "spec.toml"
    spec_path.write_text(_spec_toml())
    spec = mod.load_spec(spec_path)
    findings = [(REPO_ROOT / "x.yml", 10, 14)]
    violations, *_ = mod.evaluate(spec, findings)
    assert len(violations) == 1
    assert "14" in violations[0]


def test_evaluate_flags_365_days(mod, tmp_path: Path):
    spec_path = tmp_path / "spec.toml"
    spec_path.write_text(_spec_toml())
    spec = mod.load_spec(spec_path)
    findings = [(REPO_ROOT / "x.yml", 10, 365)]
    violations, *_ = mod.evaluate(spec, findings)
    assert len(violations) == 1


def test_warn_mode_returns_zero_with_violations(
    mod,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
):
    spec_path = tmp_path / "spec.toml"
    spec_path.write_text(_spec_toml(mode="warn"))
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    (wf_dir / "bad.yml").write_text(_workflow_with_retention(14))
    rc = mod.main(["--spec", str(spec_path), "--workflows-dir", str(wf_dir)])
    captured = capsys.readouterr()
    assert rc == 0  # warn mode does not fail
    assert "::warning::" in captured.err
    assert "mode=warn" in captured.err


def test_fail_mode_returns_one_with_violations(
    mod,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
):
    spec_path = tmp_path / "spec.toml"
    spec_path.write_text(_spec_toml(mode="fail"))
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    (wf_dir / "bad.yml").write_text(_workflow_with_retention(14))
    rc = mod.main(["--spec", str(spec_path), "--workflows-dir", str(wf_dir)])
    captured = capsys.readouterr()
    assert rc == 1
    assert "::error::" in captured.err


def test_strict_flag_overrides_warn_mode(
    mod,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
):
    spec_path = tmp_path / "spec.toml"
    spec_path.write_text(_spec_toml(mode="warn"))
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    (wf_dir / "bad.yml").write_text(_workflow_with_retention(14))
    rc = mod.main(
        [
            "--spec",
            str(spec_path),
            "--workflows-dir",
            str(wf_dir),
            "--strict",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert "::error::" in captured.err


def test_aligned_workflows_pass(
    mod,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
):
    spec_path = tmp_path / "spec.toml"
    spec_path.write_text(_spec_toml(mode="fail"))
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    (wf_dir / "a.yml").write_text(_workflow_with_retention(7))
    (wf_dir / "b.yml").write_text(_workflow_with_retention(30))
    rc = mod.main(["--spec", str(spec_path), "--workflows-dir", str(wf_dir)])
    assert rc == 0
    assert "aligned" in capsys.readouterr().err


def test_silent_zero_fails_for_empty_dir(
    mod,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
):
    spec_path = tmp_path / "spec.toml"
    spec_path.write_text(_spec_toml())
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    rc = mod.main(["--spec", str(spec_path), "--workflows-dir", str(wf_dir)])
    captured = capsys.readouterr()
    # Issue #1051: a scan that sees no upload step at all is a path filter
    # mismatch, not a clean result. It fails even in warn mode.
    assert rc == 1
    assert "Collected upload steps (files=0, steps=0)" in captured.err
    assert "::error::" in captured.err


def test_missing_spec_returns_two(mod, tmp_path: Path, capsys):
    rc = mod.main(["--spec", str(tmp_path / "nope.toml")])
    assert rc == 2
    assert "spec missing" in capsys.readouterr().err


def test_malformed_spec_returns_two(mod, tmp_path: Path, capsys):
    bad = tmp_path / "bad.toml"
    bad.write_text("[meta\nnot toml")
    rc = mod.main(["--spec", str(bad)])
    assert rc == 2
    assert "spec malformed" in capsys.readouterr().err


def test_invalid_mode_returns_two(mod, tmp_path: Path, capsys):
    spec_path = tmp_path / "spec.toml"
    spec_path.write_text(_spec_toml().replace('mode = "warn"', 'mode = "bogus"'))
    rc = mod.main(["--spec", str(spec_path)])
    assert rc == 2
    assert "mode must be" in capsys.readouterr().err


def test_real_workflows_baseline_runs(mod, capsys: pytest.CaptureFixture):
    """The committed spec + real workflows must be aligned (mode=fail).

    The M2 T-006 sweep migrated the 6 pre-existing violations
    (4× 14d → 30d/7d, 1× 5d → 7d, 1× 365d → 90d) into the four
    canonical categories and flipped [meta].mode to "fail". A
    regression here means a new upload step slipped in with a
    retention-days value outside {1, 7, 30, 90}.
    """
    rc = mod.main([])
    assert rc == 0, (
        "fail mode + drift; either bring the new retention-days into "
        "{1, 7, 30, 90} or extend the spec categories."
    )
    captured = capsys.readouterr()
    assert "Collected upload steps" in captured.err


# ---------------------------------------------------------------------------
# Issue #1223: an artifact that a later job of the same run downloads must
# outlive the window in which "Re-run failed jobs" is realistic. A 1-day
# handoff made every re-run after day 1 fail with "Artifact not found".
# ---------------------------------------------------------------------------


def _handoff_spec(tmp_path: Path, min_days: int = 7) -> Path:
    spec_path = tmp_path / "spec.toml"
    spec_path.write_text(
        _spec_toml(mode="fail")
        + textwrap.dedent(f"""
            [handoff]
            min_retention_days = {min_days}
        """)
    )
    return spec_path


def _same_file_handoff(upload_retention: int, download_key: str = "name") -> str:
    return textwrap.dedent(f"""
        name: handoff
        on: push
        jobs:
          build:
            runs-on: ubuntu-24.04
            steps:
              - uses: actions/upload-artifact@v7.0.2
                with:
                  name: lib-${{{{ matrix.abi }}}}
                  path: out/
                  retention-days: {upload_retention}
          test:
            needs: build
            runs-on: ubuntu-24.04
            steps:
              - uses: actions/download-artifact@v8.0.1
                with:
                  {download_key}: lib-*
    """)


def test_same_run_handoff_with_one_day_retention_fails(
    mod, tmp_path: Path, capsys: pytest.CaptureFixture
):
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    (wf_dir / "a.yml").write_text(_same_file_handoff(1, "pattern"))
    rc = mod.main(
        ["--spec", str(_handoff_spec(tmp_path)), "--workflows-dir", str(wf_dir)]
    )
    err = capsys.readouterr().err
    assert rc == 1
    assert "a.yml" in err
    assert "lib-*" in err
    assert "min_retention_days=7" in err


def test_same_run_handoff_at_minimum_passes(mod, tmp_path: Path):
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    (wf_dir / "a.yml").write_text(_same_file_handoff(7))
    rc = mod.main(
        ["--spec", str(_handoff_spec(tmp_path)), "--workflows-dir", str(wf_dir)]
    )
    assert rc == 0


def test_one_day_upload_without_downstream_download_is_allowed(
    mod, tmp_path: Path
):
    """The ephemeral category stays valid for artifacts no later job reads."""
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    (wf_dir / "a.yml").write_text(_workflow_with_retention(1))
    rc = mod.main(
        ["--spec", str(_handoff_spec(tmp_path)), "--workflows-dir", str(wf_dir)]
    )
    assert rc == 0


def test_download_with_unrelated_name_is_not_a_handoff(mod, tmp_path: Path):
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    body = _same_file_handoff(1).replace("name: lib-*", "name: other-thing")
    (wf_dir / "a.yml").write_text(body)
    assert mod.find_handoffs(wf_dir) == []


def test_download_without_name_takes_every_artifact(mod, tmp_path: Path):
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    body = _same_file_handoff(1).replace(
        "            with:\n              name: lib-*\n", ""
    )
    (wf_dir / "a.yml").write_text(body)
    handoffs = mod.find_handoffs(wf_dir)
    assert [(h.artifact, h.retention_days) for h in handoffs] == [("lib-*", 1)]


def test_reusable_workflow_upload_read_by_caller_is_a_handoff(
    mod, tmp_path: Path, capsys: pytest.CaptureFixture
):
    """build-piper.yml case: the reusable workflow uploads, the caller reads."""
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    (wf_dir / "reusable.yml").write_text(
        textwrap.dedent("""
            name: reusable
            on:
              workflow_call:
                inputs:
                  artifact-name:
                    type: string
            jobs:
              build:
                runs-on: ubuntu-24.04
                steps:
                  - uses: actions/upload-artifact@v7.0.2
                    with:
                      name: ${{ inputs.artifact-name }}
                      path: dist/
                      retention-days: 1
        """)
    )
    (wf_dir / "caller.yml").write_text(
        textwrap.dedent("""
            name: caller
            on: push
            jobs:
              build:
                uses: ./.github/workflows/reusable.yml
                with:
                  artifact-name: piper-${{ github.sha }}
              test:
                needs: build
                runs-on: ubuntu-24.04
                steps:
                  - uses: actions/download-artifact@v8.0.1
                    with:
                      name: piper-${{ github.sha }}
        """)
    )
    rc = mod.main(
        ["--spec", str(_handoff_spec(tmp_path)), "--workflows-dir", str(wf_dir)]
    )
    err = capsys.readouterr().err
    assert rc == 1
    assert "reusable.yml" in err
    assert "caller.yml" in err


def test_invalid_handoff_minimum_returns_two(mod, tmp_path: Path, capsys):
    rc = mod.main(["--spec", str(_handoff_spec(tmp_path, min_days=0))])
    assert rc == 2
    assert "min_retention_days" in capsys.readouterr().err


def test_real_spec_pins_handoff_minimum(mod):
    spec = mod.load_spec(mod.SPEC)
    minimum = spec["handoff"]["min_retention_days"]
    # Must be an allowed category value, and longer than the 1-day value
    # that caused #1223.
    assert minimum in mod.allowed_values(spec)
    assert minimum > 1


def test_real_workflows_have_no_short_handoff(mod):
    spec = mod.load_spec(mod.SPEC)
    minimum = spec["handoff"]["min_retention_days"]
    short = [
        h for h in mod.find_handoffs(mod.WORKFLOWS_DIR) if h.retention_days < minimum
    ]
    assert short == []
    # The scan must keep seeing the #1223 handoffs (silent-zero guard).
    artifacts = {h.artifact for h in mod.find_handoffs(mod.WORKFLOWS_DIR)}
    assert "mb-istft-speaker-embedding-fixture" in artifacts
    # swift-g2p-ci.yml's xcframework handoff went away when its two macOS
    # jobs became one; the bundle-size gate's per-ABI handoff stays.
    assert "bundle-gate-libpiper_plus-*" in artifacts


# ---------------------------------------------------------------------------
# Issue #1051: `no-implicit-retention`. An upload step without
# `retention-days` keeps its artifact for GitHub's default 90 days. The gate
# used to read only the `retention-days:` lines, so such a step passed.
# ---------------------------------------------------------------------------


def _upload_without_retention(step_name: str = "Upload thing") -> str:
    return textwrap.dedent(f"""
        name: test
        on: push
        jobs:
          build:
            runs-on: ubuntu-24.04
            steps:
              - name: {step_name}
                uses: actions/upload-artifact@v7.0.2
                with:
                  name: thing
                  path: out/
    """)


def _composite_action(retention_line: str) -> str:
    return textwrap.dedent(f"""
        name: composite
        description: test
        runs:
          using: composite
          steps:
            - name: Upload composite output
              uses: actions/upload-artifact@v7.0.2
              with:
                name: composite-out
                path: out/
                {retention_line}
    """)


def _allowlist_entry(
    file: str = ".github/workflows/a.yml",
    job: str = "build",
    step: str = "Upload thing",
    expires: str = "2027-01-31",
    reason: str = "Fixed in #1051.",
    extra: str = "",
) -> str:
    return textwrap.dedent(f"""
        [[missing_retention_allowlist]]
        file = "{file}"
        job = "{job}"
        step = "{step}"
        expires = "{expires}"
        reason = "{reason}"
        {extra}
    """)


def _write_spec(tmp_path: Path, extra: str = "", mode: str = "fail") -> Path:
    spec_path = tmp_path / "spec.toml"
    spec_path.write_text(_spec_toml(mode=mode) + extra)
    return spec_path


def _run(mod, spec_path: Path, wf_dir: Path, *extra: str) -> int:
    return mod.main(
        ["--spec", str(spec_path), "--workflows-dir", str(wf_dir), *extra]
    )


def test_upload_without_retention_days_fails(
    mod, tmp_path: Path, capsys: pytest.CaptureFixture
):
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    (wf_dir / "a.yml").write_text(_upload_without_retention())
    rc = _run(mod, _write_spec(tmp_path), wf_dir)
    err = capsys.readouterr().err
    assert rc == 1
    assert ".github/workflows/a.yml" in err
    assert "job 'build'" in err
    assert "step 'Upload thing'" in err
    assert "no retention-days" in err


def test_upload_without_with_block_fails(mod, tmp_path: Path):
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    (wf_dir / "a.yml").write_text(
        textwrap.dedent("""
            on: push
            jobs:
              build:
                runs-on: ubuntu-24.04
                steps:
                  - uses: actions/upload-artifact@v7.0.2
        """)
    )
    assert _run(mod, _write_spec(tmp_path), wf_dir) == 1


def test_missing_retention_respects_warn_mode(
    mod, tmp_path: Path, capsys: pytest.CaptureFixture
):
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    (wf_dir / "a.yml").write_text(_upload_without_retention())
    rc = _run(mod, _write_spec(tmp_path, mode="warn"), wf_dir)
    assert rc == 0
    assert "::warning::" in capsys.readouterr().err


def test_templated_retention_counts_as_explicit(mod, tmp_path: Path):
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    body = _workflow_with_retention(7).replace(": 7", ": ${{ env.RETENTION }}")
    (wf_dir / "a.yml").write_text(body)
    assert _run(mod, _write_spec(tmp_path), wf_dir) == 0


def test_workflow_without_upload_steps_fails_as_silent_zero(
    mod, tmp_path: Path, capsys: pytest.CaptureFixture
):
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    (wf_dir / "a.yml").write_text(
        "on: push\njobs:\n  j:\n    runs-on: x\n    steps:\n      - run: true\n"
    )
    rc = _run(mod, _write_spec(tmp_path, mode="warn"), wf_dir)
    assert rc == 1
    assert "0 upload steps" in capsys.readouterr().err


def test_composite_action_without_retention_fails(
    mod, tmp_path: Path, capsys: pytest.CaptureFixture
):
    """`.github/actions/**` sits next to the workflows dir and is scanned too."""
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    (wf_dir / "a.yml").write_text(_workflow_with_retention(7))
    action_dir = tmp_path / "actions" / "e2e"
    action_dir.mkdir(parents=True)
    (action_dir / "action.yml").write_text(_composite_action(""))
    rc = _run(mod, _write_spec(tmp_path), wf_dir)
    err = capsys.readouterr().err
    assert rc == 1
    assert ".github/actions/e2e/action.yml" in err
    assert "step 'Upload composite output'" in err


def test_composite_action_retention_value_is_checked(
    mod, tmp_path: Path, capsys: pytest.CaptureFixture
):
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    (wf_dir / "a.yml").write_text(_workflow_with_retention(7))
    action_dir = tmp_path / "actions" / "e2e"
    action_dir.mkdir(parents=True)
    (action_dir / "action.yml").write_text(_composite_action("retention-days: 14"))
    rc = _run(mod, _write_spec(tmp_path), wf_dir)
    assert rc == 1
    assert "retention-days=14" in capsys.readouterr().err


def test_composite_only_scan_is_not_silent_zero(mod, tmp_path: Path):
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    action_dir = tmp_path / "actions" / "e2e"
    action_dir.mkdir(parents=True)
    (action_dir / "action.yml").write_text(_composite_action("retention-days: 7"))
    assert _run(mod, _write_spec(tmp_path), wf_dir) == 0


def test_allowlisted_missing_retention_passes(mod, tmp_path: Path):
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    (wf_dir / "a.yml").write_text(_upload_without_retention())
    spec = _write_spec(tmp_path, _allowlist_entry())
    assert _run(mod, spec, wf_dir, "--today", "2027-01-31") == 0


def test_unnamed_step_is_keyed_by_action_without_ref(mod, tmp_path: Path):
    """Dependabot bumps the ref; the allowlist key must not carry it."""
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    (wf_dir / "a.yml").write_text(
        textwrap.dedent("""
            on: push
            jobs:
              build:
                runs-on: ubuntu-24.04
                steps:
                  - uses: actions/upload-artifact@v7.0.2
                    with:
                      path: out/
        """)
    )
    spec = _write_spec(tmp_path, _allowlist_entry(step="actions/upload-artifact"))
    assert _run(mod, spec, wf_dir, "--today", "2027-01-01") == 0


def test_expired_allowlist_entry_fails(
    mod, tmp_path: Path, capsys: pytest.CaptureFixture
):
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    (wf_dir / "a.yml").write_text(_upload_without_retention())
    spec = _write_spec(tmp_path, _allowlist_entry(), mode="warn")
    rc = _run(mod, spec, wf_dir, "--today", "2027-02-01")
    err = capsys.readouterr().err
    # An expired entry fails even in warn mode: the deadline is the point.
    assert rc == 1
    assert "expired on 2027-01-31" in err


def test_stale_allowlist_entry_fails(
    mod, tmp_path: Path, capsys: pytest.CaptureFixture
):
    """Once the step gets retention-days, its entry has to go."""
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    (wf_dir / "a.yml").write_text(_workflow_with_retention(7))
    spec = _write_spec(tmp_path, _allowlist_entry(job="j", step="Upload thing"))
    rc = _run(mod, spec, wf_dir, "--today", "2027-01-01")
    err = capsys.readouterr().err
    assert rc == 1
    assert "matches no upload step without retention-days" in err


@pytest.mark.parametrize(
    ("entry", "needle"),
    [
        (_allowlist_entry(expires="soon"), "expires"),
        (_allowlist_entry(reason=""), "reason"),
        (_allowlist_entry(extra='expire = "2027-01-31"'), "unknown field"),
        (_allowlist_entry() + _allowlist_entry(), "duplicate"),
    ],
)
def test_malformed_allowlist_returns_two(
    mod, tmp_path: Path, capsys: pytest.CaptureFixture, entry: str, needle: str
):
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    (wf_dir / "a.yml").write_text(_upload_without_retention())
    rc = _run(mod, _write_spec(tmp_path, entry), wf_dir, "--today", "2027-01-01")
    assert rc == 2
    assert needle in capsys.readouterr().err


def test_real_repo_scans_composite_actions(mod):
    uploads = mod.collect_uploads(mod.WORKFLOWS_DIR, mod.ACTIONS_DIR)
    composite = [u for u in uploads if u.file.startswith(".github/actions/")]
    assert composite, "composite actions under .github/actions are not scanned"
    assert all(u.retention is not None for u in composite)


def test_real_repo_has_no_upload_without_retention(mod):
    """#1051: every upload step names a category, so the allowlist is empty.

    The allowlist only shrinks; a new upload step gets retention-days, not an
    entry. The real tree must also pass with --strict (mode=fail).
    """
    spec = mod.load_spec(mod.SPEC)
    assert spec.get("missing_retention_allowlist", []) == []
    uploads = mod.collect_uploads(mod.WORKFLOWS_DIR, mod.ACTIONS_DIR)
    missing = [mod._where(u) for u in uploads if u.retention is None]
    assert missing == []
    assert mod.main(["--strict"]) == 0


def test_release_shared_lib_uploads_keep_release_retention(mod):
    """Release recovery reads these artifacts from the original build run.

    scripts/check_shared_release_recovery.py and prepare_release_draft.py
    fail on an expired artifact, so a shorter category would break a release
    recovered after the artifact expired (invariant
    release-artifact-not-pr-retention).
    """
    spec = mod.load_spec(mod.SPEC)
    release_days = {
        days for days, name in mod.allowed_values(spec).items()
        if name == "release-publish"
    }
    assert release_days == {90}
    uploads = [
        u
        for u in mod.collect_uploads(mod.WORKFLOWS_DIR, mod.ACTIONS_DIR)
        if u.file in (
            ".github/workflows/release-shared-lib.yml",
            ".github/workflows/release-verify.yml",
        )
    ]
    assert uploads, "release workflows have no upload step: path changed?"
    # The MB-iSTFT fixture is a test model built for the Windows smoke job of
    # the same run, not a release asset: it keeps the handoff minimum.
    short = [
        mod._where(u)
        for u in uploads
        if u.retention != "90" and u.step != "Upload fixture"
    ]
    assert short == []
