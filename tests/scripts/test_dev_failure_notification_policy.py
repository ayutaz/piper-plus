"""Pure tests for the future dev-failure notification policy."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


SCRIPT = Path(__file__).parents[2] / "scripts" / "dev_failure_notification_policy.py"


def _load():
    spec = importlib.util.spec_from_file_location("dev_failure_notification_policy", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_inventory_is_derived_from_push_dev_and_schedule(tmp_path):
    mod = _load()
    (tmp_path / "dev.yml").write_text(
        "name: dev\non:\n  push:\n    branches: [dev]\n  schedule:\n    - cron: '0 0 * * *'\n",
        encoding="utf-8",
    )
    (tmp_path / "main.yml").write_text(
        "name: main\non:\n  push:\n    branches: [main]\n",
        encoding="utf-8",
    )
    (tmp_path / "pr.yml").write_text("name: pr\non: [pull_request]\n", encoding="utf-8")
    assert mod.derive_inventory(tmp_path) == [
        mod.WorkflowTarget("dev.yml", ("schedule", "push:dev"))
    ]


def test_trusted_source_rejects_fork_dependabot_and_unprotected_contexts():
    mod = _load()
    common = dict(
        repository=mod.REPOSITORY,
        ref=mod.DEV_REF,
        actor="maintainer",
        head_repository=mod.REPOSITORY,
        ref_protected=True,
    )
    assert mod.trusted_source(event="push", **common)
    assert mod.trusted_source(event="schedule", **common)
    assert not mod.trusted_source(event="pull_request", **common)
    assert not mod.trusted_source(event="push", **{**common, "actor": "dependabot[bot]"})
    assert not mod.trusted_source(event="push", **{**common, "head_repository": "fork/x"})
    assert not mod.trusted_source(event="push", **{**common, "ref_protected": False})


def test_dedup_decision_is_bounded_and_side_effect_free():
    mod = _load()
    title = "[ci-failure] deploy-huggingface.yml failed on dev"
    assert mod.dedup_action([], title) == "create"
    assert mod.dedup_action([title], title) == "comment"
    assert mod.dedup_action([title, title], title) == "fail-closed"
