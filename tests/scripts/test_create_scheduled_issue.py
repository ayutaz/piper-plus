"""Mocked tests for one-shot scheduled notification creation."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "create_scheduled_issue.py"


def _module():
    spec = importlib.util.spec_from_file_location("create_scheduled_issue", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _args(mod, **overrides):
    values = {
        "--label": "security:typosquatting",
        "--title": "Typosquatting watch",
        "--body-file": "/tmp/report.md",
        "--repository": "ayutaz/piper-plus",
        "--event": "schedule",
        "--ref": "refs/heads/dev",
        "--ref-protected": "true",
        "--actor": "maintainer",
    }
    values.update({f"--{k.replace('_', '-')}": str(v) for k, v in overrides.items()})
    return mod.build_parser().parse_args([x for pair in values.items() for x in pair])


def test_create_once_then_attach_label_without_retry(monkeypatch):
    mod = _module()
    calls = []

    def fake(args):
        calls.append(args)
        if args[:2] == ["issue", "create"]:
            return subprocess.CompletedProcess(args, 0, "https://github.com/ayutaz/piper-plus/issues/42\n", "")
        return subprocess.CompletedProcess(args, 0, "", "")

    assert mod.create_notification(_args(mod), runner=fake) == 0
    assert len(calls) == 2
    assert calls[0][:2] == ["issue", "create"]
    assert calls[1][:3] == ["issue", "edit", "42"]
    assert "create" not in calls[1]


def test_label_failure_preserves_created_issue(capsys):
    mod = _module()
    calls = []

    def fake(args):
        calls.append(args)
        if args[:2] == ["issue", "create"]:
            return subprocess.CompletedProcess(args, 0, "https://github.com/ayutaz/piper-plus/issues/7", "")
        return subprocess.CompletedProcess(args, 1, "", "label not found")

    assert mod.create_notification(_args(mod), runner=fake) == 0
    assert len(calls) == 2
    assert "created but label" in capsys.readouterr().err


def test_create_timeout_fails_without_a_second_create():
    mod = _module()
    calls = []

    def fake(args):
        calls.append(args)
        raise subprocess.TimeoutExpired(args, 30)

    with pytest.raises(RuntimeError, match="no retry"):
        mod.create_notification(_args(mod), runner=fake)
    assert len(calls) == 1


def test_malformed_create_output_fails_before_label_edit():
    mod = _module()
    calls = []

    def fake(args):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, "created without URL", "")

    with pytest.raises(RuntimeError, match="unambiguous Issue URL"):
        mod.create_notification(_args(mod), runner=fake)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"repository": "fork-owner/piper-plus"},
        {"event": "pull_request"},
        {"ref": "refs/heads/main"},
        {"ref_protected": "false"},
        {"actor": "dependabot[bot]"},
    ],
)
def test_untrusted_context_fails_before_any_gh_call(monkeypatch, overrides):
    mod = _module()
    monkeypatch.setattr(mod, "_run", lambda _: pytest.fail("gh write"))
    with pytest.raises(ValueError):
        mod.create_notification(_args(mod, **overrides))


def test_validate_only_does_not_call_gh(monkeypatch):
    mod = _module()
    monkeypatch.setattr(mod, "_run", lambda _: pytest.fail("gh call"))
    args = _args(mod)
    args.validate_only = True
    assert mod.create_notification(args) == 0


def test_workflow_run_on_protected_dev_is_trusted(monkeypatch):
    """release-verify's post-publish hook runs on workflow_run (#1121).

    A workflow_run run always executes the default branch's workflow, so on
    protected dev it is as trusted as a scheduled run.
    """
    mod = _module()
    monkeypatch.setattr(mod, "_run", lambda _: pytest.fail("gh call"))
    args = _args(mod, event="workflow_run")
    args.validate_only = True
    assert mod.create_notification(args) == 0
