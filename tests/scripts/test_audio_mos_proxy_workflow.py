"""Contract tests for the real, manual Audio MOS Proxy workflow."""

from __future__ import annotations

import tomllib
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/audio-mos-proxy.yml"
ALLOWLIST = ROOT / "docs/spec/continue-on-error-allowlist.toml"


def _workflow() -> dict:
    return yaml.load(WORKFLOW.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def test_workflow_keeps_contract_checks_and_manual_real_run():
    workflow = _workflow()
    triggers = workflow["on"]
    assert "pull_request" in triggers
    assert "push" in triggers
    assert "workflow_dispatch" in triggers
    assert set(workflow["jobs"]) == {"contract", "audio-mos"}
    assert workflow["jobs"]["contract"]["if"] == "github.event_name != 'workflow_dispatch'"
    assert workflow["jobs"]["audio-mos"]["if"] == "github.event_name == 'workflow_dispatch'"


def test_workflow_has_no_continue_on_error():
    workflow = _workflow()
    for job in workflow["jobs"].values():
        assert "continue-on-error" not in job
        for step in job.get("steps", []):
            assert "continue-on-error" not in step


def test_manual_run_uses_same_runner_for_baseline_and_candidate():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "path: baseline" in text
    assert "baseline/src/python_run" in text
    assert "PIPER_PLUS_DISABLE_CACHE: '1'" in text
    assert text.count("audio_quality_metrics.py synthesize") >= 2
    assert text.count("audio_quality_metrics.py compute") >= 2
    assert "--languages ja,en" in text
    assert "96ec4d9823e9d0211944172da35f9f29134af990" in text
    assert "f281eb45af861ab5e5297d23694b7d46e090c02c" in text
    assert "422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898" in text


def test_manual_run_does_not_upload_audio_samples():
    text = WORKFLOW.read_text(encoding="utf-8")
    upload_section = text[text.index("uses: actions/upload-artifact") :]
    assert "baseline-samples" not in upload_section
    assert "candidate-samples" not in upload_section
    assert "audio-mos-baseline.json" in upload_section
    assert "audio-mos-candidate.json" in upload_section
    assert "diff.md" in upload_section


def test_audio_mos_allowlist_entry_is_removed():
    data = tomllib.loads(ALLOWLIST.read_text(encoding="utf-8"))
    assert not any(
        entry.get("workflow") == "audio-mos-proxy.yml"
        for entry in data.get("entry", [])
    )


def test_pinned_hashes_are_whole_and_match_the_manifest():
    # A truncated hash (the provenance config_sha256 once lost "f20") is a
    # hex run that is not 64 characters long, or a 64-character one that is
    # not the manifest value.
    import re

    text = WORKFLOW.read_text(encoding="utf-8")
    manifest = tomllib.loads(
        (ROOT / "docs/spec/model-sha256-manifest.toml").read_text(encoding="utf-8")
    )
    manifest_hashes = {
        artifact["sha256"]
        for model in manifest.get("models", [])
        for artifact in model.get("artifacts", [])
        if "sha256" in artifact
    }
    whisper_model_sha = "422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898"
    runs = re.findall(r"(?<![0-9a-f])[0-9a-f]{41,}(?![0-9a-f])", text)
    assert runs
    for run in runs:
        assert len(run) == 64, f"hash is not 64 hex characters: {run}"
        assert run == whisper_model_sha or run in manifest_hashes, (
            f"hash is not in docs/spec/model-sha256-manifest.toml: {run}"
        )


def test_contract_job_runs_signal_metric_tests_with_numpy():
    workflow = _workflow()
    run = " ".join(
        step.get("run", "") for step in workflow["jobs"]["contract"]["steps"]
    )
    assert "--with numpy" in run
    assert "tests/scripts/test_audio_signal_metrics.py" in run
    for event in ("pull_request", "push"):
        paths = workflow["on"][event]["paths"]
        assert "scripts/audio_signal_metrics.py" in paths
        assert "tests/scripts/test_audio_signal_metrics.py" in paths


def test_manual_run_writes_and_uploads_the_per_language_report():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "audio_quality_metrics.py language-report" in text
    upload_section = text[text.index("uses: actions/upload-artifact") :]
    assert "audio-mos-language-report.json" in upload_section
    assert "audio-mos-language-report.md" in upload_section
