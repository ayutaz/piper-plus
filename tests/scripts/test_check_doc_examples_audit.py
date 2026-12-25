"""Unit tests for scripts/check_doc_examples.py audit subcommand (T-009)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_doc_examples.py"
CONTRACT = REPO_ROOT / "docs" / "spec" / "doc-examples-contract.toml"
SAMPLE_DOCS = REPO_ROOT / "tests" / "fixtures" / "doc_examples_audit" / "sample_docs"


def _load_module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "check_doc_examples",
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


@pytest.fixture(scope="module")
def classifier_mod():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from doc_examples import classifier

    return classifier


@pytest.fixture(scope="module")
def extractor_mod():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from doc_examples import extractor

    return extractor


@pytest.fixture(scope="module")
def config(classifier_mod):
    return classifier_mod.load_config(CONTRACT)


# ----- extractor (UT-1) -----


def test_extractor_returns_blocks_with_metadata(extractor_mod):
    text = (
        "intro\n\n"
        "```bash\n"
        "echo hi\n"
        "```\n\n"
        "between\n\n"
        "```python\n"
        "print(1)\n"
        "print(2)\n"
        "```\n"
    )
    blocks = extractor_mod.extract_from_text(text, file="x.md")
    assert len(blocks) == 2
    assert blocks[0].language == "bash"
    assert blocks[0].body.strip() == "echo hi"
    assert blocks[1].language == "python"
    assert blocks[1].body.count("print") == 2
    # Hash determinism: same body → same hash.
    assert (
        blocks[0].hash_sha1
        == extractor_mod.extract_from_text(text, file="other.md")[0].hash_sha1
    )


# ----- classifier (UT-2 〜 UT-5) -----


def test_classifier_flags_placeholder(classifier_mod, config):
    res = classifier_mod.classify(
        language="bash",
        body="curl http://<HA_TOKEN>:8123/api/",
        config=config,
    )
    assert res.category == classifier_mod.CATEGORY_NEEDS_PLACEHOLDER
    assert "<HA_TOKEN>" in res.placeholders_detected


def test_classifier_respects_doctest_skip(classifier_mod, config):
    res = classifier_mod.classify(
        language="python",
        body="# doctest:skip\nimport torch\n",
        config=config,
    )
    assert res.category == classifier_mod.CATEGORY_SKIP_WARRANTED
    assert any("doctest:skip" in d for d in res.directives_detected)


def test_classifier_detects_env_dependency(classifier_mod, config):
    res = classifier_mod.classify(
        language="bash",
        body="ls /data/piper/output-multilingual/",
        config=config,
    )
    assert res.category == classifier_mod.CATEGORY_SKIP_WARRANTED
    assert "/data/piper/" in res.env_dependencies


def test_classifier_passes_clean_block(classifier_mod, config):
    res = classifier_mod.classify(
        language="python",
        body="from pathlib import Path\nprint(Path('.').resolve())\n",
        config=config,
    )
    assert res.category == classifier_mod.CATEGORY_EXECUTABLE


def test_classifier_routes_unknown_language_to_skip(
    classifier_mod,
    config,
):
    res = classifier_mod.classify(
        language="erlang",
        body="-module(hello).\n",
        config=config,
    )
    assert res.category == classifier_mod.CATEGORY_SKIP_WARRANTED
    assert "unknown_language" in res.directives_detected


def test_classifier_normalises_aliases(classifier_mod, config):
    assert classifier_mod.normalize_language("sh", config) == "bash"
    assert classifier_mod.normalize_language("py3", config) == "python"
    assert classifier_mod.normalize_language("javascript", config) == "wasm"
    assert classifier_mod.normalize_language("erlang", config) == ""


# ----- silent-zero (UT-6) -----


def test_main_silent_zero_when_no_docs(
    mod,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
):
    empty = tmp_path / "docs"
    empty.mkdir()
    rc = mod.main(
        [
            "audit",
            "--config",
            str(CONTRACT),
            "--docs-root",
            str(empty),
            "--repo-root",
            str(tmp_path),
            "--generated-at",
            "2026-05-19T00:00:00Z",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert "Collected blocks (total=0)" in captured.err
    assert "::warning::" in captured.err


# ----- audit JSON shape (UT-8) -----


def test_audit_fixture_run_produces_expected_categories(
    mod,
    tmp_path: Path,
):
    """Run the audit over the three category fixtures and verify counts."""
    out = tmp_path / "audit.json"
    # Stage the sample-docs under a tmp repo so the contract's
    # exclude_dirs (docs/proposals etc.) don't apply.
    docs_root = tmp_path / "docs"
    docs_root.mkdir()
    for name in ("executable.md", "placeholder.md", "skip.md"):
        (docs_root / name).write_text((SAMPLE_DOCS / name).read_text(encoding="utf-8"))
    rc = mod.main(
        [
            "audit",
            "--config",
            str(CONTRACT),
            "--docs-root",
            str(docs_root),
            "--repo-root",
            str(tmp_path),
            "--output",
            str(out),
        ]
    )
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 2
    # The snapshot holds only what a docs reviewer has to look at: one
    # record per block, keyed by its body hash. Totals and line numbers
    # change with every unrelated docs edit, so they are not committed.
    assert set(payload) == {"schema_version", "blocks"}
    for rec in payload["blocks"]:
        assert "line_start" not in rec
        assert "line_end" not in rec
    totals = mod.summarise(payload["blocks"])["totals"]
    # executable.md: 1 bash + 1 python (both clean) → 2 executable
    # placeholder.md: 1 bash (<HA_TOKEN>) + 1 python (YOUR_API_KEY) → 2 placeholder
    # skip.md: 1 bash (doctest:skip) + 1 python (noexec) + 1 text (unknown lang) → 3 skip
    assert totals["executable"] == 2
    assert totals["needs_placeholder"] == 2
    assert totals["skip_warranted"] == 3
    assert totals["total"] == 7


def _audit(mod, docs_root: Path, repo_root: Path, *extra: str) -> int:
    return mod.main(
        [
            "audit",
            "--config",
            str(CONTRACT),
            "--docs-root",
            str(docs_root),
            "--repo-root",
            str(repo_root),
            *extra,
        ]
    )


def test_lines_added_above_a_block_leave_the_snapshot_unchanged(
    mod,
    tmp_path: Path,
):
    """Editing prose around a block must not make the snapshot drift.

    Every PR that touched docs used to rewrite audit.json (the line
    numbers moved), so two such PRs conflicted on it. The snapshot is
    keyed by the block body, so only a change to a block itself drifts.
    """
    docs_root = tmp_path / "docs"
    docs_root.mkdir()
    page = docs_root / "guide.md"
    page.write_text("# Guide\n\n```bash\necho ok\n```\n", encoding="utf-8")
    snapshot = tmp_path / "snapshot.json"
    assert _audit(mod, docs_root, tmp_path, "--output", str(snapshot)) == 0
    before = snapshot.read_text(encoding="utf-8")

    page.write_text(
        "# Guide\n\nA new paragraph.\n\nAnother one.\n\n```bash\necho ok\n```\n",
        encoding="utf-8",
    )
    assert _audit(mod, docs_root, tmp_path, "--check-snapshot", str(snapshot)) == 0
    regenerated = tmp_path / "regenerated.json"
    assert _audit(mod, docs_root, tmp_path, "--output", str(regenerated)) == 0
    assert regenerated.read_text(encoding="utf-8") == before


def test_changing_a_block_body_drifts_the_snapshot(mod, tmp_path: Path):
    docs_root = tmp_path / "docs"
    docs_root.mkdir()
    page = docs_root / "guide.md"
    page.write_text("```bash\necho ok\n```\n", encoding="utf-8")
    snapshot = tmp_path / "snapshot.json"
    assert _audit(mod, docs_root, tmp_path, "--output", str(snapshot)) == 0
    page.write_text("```bash\necho changed\n```\n", encoding="utf-8")
    assert _audit(mod, docs_root, tmp_path, "--check-snapshot", str(snapshot)) == 1


def test_a_schema_1_snapshot_is_rejected_with_a_regenerate_hint(
    mod,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
):
    docs_root = tmp_path / "docs"
    docs_root.mkdir()
    (docs_root / "guide.md").write_text("```bash\necho ok\n```\n", encoding="utf-8")
    old = tmp_path / "old.json"
    old.write_text(
        json.dumps({"schema_version": 1, "totals": {}, "blocks": []}),
        encoding="utf-8",
    )
    assert _audit(mod, docs_root, tmp_path, "--check-snapshot", str(old)) == 1
    err = capsys.readouterr().err
    assert "schema_version 1" in err
    assert "--output" in err


def test_contract_pins_the_script_schema_version(mod):
    import tomllib

    output = tomllib.loads(CONTRACT.read_text(encoding="utf-8"))["output"]
    assert output["schema_version"] == mod.SCHEMA_VERSION == 2
    snapshot = json.loads(
        (REPO_ROOT / output["audit_json_path"]).read_text(encoding="utf-8")
    )
    assert list(snapshot) == output["snapshot_fields"]
    assert snapshot["blocks"], "anti-vacuity: the repo docs have blocks"
    for rec in snapshot["blocks"]:
        assert list(rec) == output["block_fields"]


def test_check_snapshot_drift_returns_one(
    mod,
    tmp_path: Path,
):
    """Modifying the corpus and comparing to a snapshot must exit 1."""
    out = tmp_path / "snapshot.json"
    docs_root = tmp_path / "docs"
    docs_root.mkdir()
    (docs_root / "executable.md").write_text(
        (SAMPLE_DOCS / "executable.md").read_text(encoding="utf-8")
    )
    mod.main(
        [
            "audit",
            "--config",
            str(CONTRACT),
            "--docs-root",
            str(docs_root),
            "--repo-root",
            str(tmp_path),
            "--output",
            str(out),
        ]
    )
    # Mutate the docs and re-run with --check-snapshot.
    (docs_root / "extra.md").write_text("```bash\necho new\n```\n")
    rc = mod.main(
        [
            "audit",
            "--config",
            str(CONTRACT),
            "--docs-root",
            str(docs_root),
            "--repo-root",
            str(tmp_path),
            "--check-snapshot",
            str(out),
            "--generated-at",
            "2026-05-19T00:00:00Z",
        ]
    )
    assert rc == 1


def test_committed_snapshot_matches_repo_docs(mod):
    """Running the audit against the repo's docs must match the snapshot.

    This is the public guarantee: anyone running the same script + spec
    against the same docs/ tree gets the same audit JSON.
    """
    snapshot = REPO_ROOT / "tests" / "fixtures" / "doc_examples_audit" / "audit.json"
    if not snapshot.exists():
        pytest.skip("audit.json snapshot not committed yet")
    rc = mod.main(
        [
            "audit",
            "--config",
            str(CONTRACT),
            "--docs-root",
            str(REPO_ROOT / "docs"),
            "--repo-root",
            str(REPO_ROOT),
            "--check-snapshot",
            str(snapshot),
        ]
    )
    assert rc == 0, (
        "audit drifted from the committed snapshot — regenerate via "
        "`scripts/check_doc_examples.py audit --output "
        "tests/fixtures/doc_examples_audit/audit.json` and commit."
    )
