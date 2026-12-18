"""Unit tests for scripts/check_model_sha256_manifest.py (M2 T-005)."""

from __future__ import annotations

import importlib.util
import json
import sys
import tomllib
import textwrap
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_model_sha256_manifest.py"


def _load_module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "check_model_sha256_manifest",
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


def _well_formed_manifest_toml() -> str:
    """Return a minimal TOML that satisfies every gate in check_manifest.

    Mirrors the real manifest's required surfaces but with placeholder
    hashes only. Tests start from this body and mutate it to introduce
    drift on purpose.
    """
    body = """
        [meta]
        spec_version = "1.0"
        canonical_source = "docs/spec/model-sha256-manifest.toml"
        hash_algorithm = "SHA-256"
        hash_encoding = "lowercase hex, 64 chars"
        update_policy = "n/a in test"
        forward_compat_policy = "strict"
    """
    for name in [
        "multilingual-6lang-base",
        "multilingual-6lang-mb-istft",
        "tsukuyomi-6lang-v2",
        "tsukuyomi-mb-istft",
        "css10-ja-6lang",
        "speaker-encoder-ecapa-tdnn",
        "zero-shot-base-zs-v1",
        "tsukuyomi-zs-v1",
        "tsukuyomi-chan-6lang-fp16",
        "css10-ja-6lang-fp16",
    ]:
        body += textwrap.dedent(f"""
            [[models]]
            name = "{name}"
            description = "test entry"

            [[models.artifacts]]
            filename = "{name}.onnx"
            sha256 = "<computed-on-publish>"
        """)
    return textwrap.dedent(body)


def test_real_manifest_passes(mod, capsys: pytest.CaptureFixture):
    """The committed manifest must pass the structural gate.

    A drift here means CLAUDE.md and the manifest disagree about which
    models exist — exactly what this gate is meant to surface.
    """
    rc = mod.main([])
    captured = capsys.readouterr()
    assert rc == 0, f"Committed manifest unexpectedly failed:\n{captured.err}"
    assert "Collected manifest entries" in captured.err


def test_well_formed_fixture_passes(mod, tmp_path: Path, capsys):
    manifest = tmp_path / "manifest.toml"
    manifest.write_text(_well_formed_manifest_toml())
    rc = mod.main(["--manifest", str(manifest)])
    captured = capsys.readouterr()
    assert rc == 0, f"Well-formed fixture failed:\n{captured.err}"


def test_missing_manifest_returns_2(mod, tmp_path: Path, capsys):
    rc = mod.main(["--manifest", str(tmp_path / "nope.toml")])
    assert rc == 2
    assert "manifest missing" in capsys.readouterr().err


def test_malformed_toml_returns_2(mod, tmp_path: Path):
    bad = tmp_path / "bad.toml"
    bad.write_text("[meta\nthis is not toml")
    assert mod.main(["--manifest", str(bad)]) == 2


def test_missing_meta_key_returns_1(mod, tmp_path: Path, capsys):
    body = _well_formed_manifest_toml().replace(
        'forward_compat_policy = "strict"\n', ""
    )
    manifest = tmp_path / "m.toml"
    manifest.write_text(body)
    rc = mod.main(["--manifest", str(manifest)])
    assert rc == 1
    assert "forward_compat_policy" in capsys.readouterr().err


def test_unexpected_model_entry_returns_1(mod, tmp_path: Path, capsys):
    """Adding a model only to the manifest (not CLAUDE.md) is drift."""
    body = _well_formed_manifest_toml() + textwrap.dedent("""
        [[models]]
        name = "rogue-model"
        description = "should fail"

        [[models.artifacts]]
        filename = "rogue.onnx"
        sha256 = "<computed-on-publish>"
    """)
    manifest = tmp_path / "m.toml"
    manifest.write_text(body)
    rc = mod.main(["--manifest", str(manifest)])
    captured = capsys.readouterr()
    assert rc == 1
    assert "unexpected entries" in captured.err
    assert "rogue-model" in captured.err


def test_missing_expected_model_returns_1(mod, tmp_path: Path, capsys):
    body = _well_formed_manifest_toml()
    # Drop the css10 block (3 consecutive non-blank lines + leading newline).
    lines = body.splitlines(keepends=True)
    out: list[str] = []
    skip = 0
    for line in lines:
        if "css10-ja-6lang" in line:
            # Skip this and the next 5 lines (model + artifact stanza).
            skip = 5
            continue
        if skip > 0:
            skip -= 1
            continue
        out.append(line)
    manifest = tmp_path / "m.toml"
    manifest.write_text("".join(out))
    rc = mod.main(["--manifest", str(manifest)])
    captured = capsys.readouterr()
    assert rc == 1
    assert "missing expected entries" in captured.err
    assert "css10-ja-6lang" in captured.err


def test_real_sha256_value_accepted(mod, tmp_path: Path):
    """A computed 64-char lowercase hex MUST be accepted (post-publish path)."""
    real = "a" * 64
    body = _well_formed_manifest_toml().replace(
        'sha256 = "<computed-on-publish>"',
        f'sha256 = "{real}"',
        1,
    )
    manifest = tmp_path / "m.toml"
    manifest.write_text(body)
    assert mod.main(["--manifest", str(manifest)]) == 0


def test_uppercase_sha256_rejected(mod, tmp_path: Path, capsys):
    """spec [meta].hash_encoding pins lowercase hex; uppercase MUST fail."""
    upper = "A" * 64
    body = _well_formed_manifest_toml().replace(
        'sha256 = "<computed-on-publish>"',
        f'sha256 = "{upper}"',
        1,
    )
    manifest = tmp_path / "m.toml"
    manifest.write_text(body)
    rc = mod.main(["--manifest", str(manifest)])
    assert rc == 1
    assert "64-char lowercase hex" in capsys.readouterr().err


def test_wrong_length_sha256_rejected(mod, tmp_path: Path, capsys):
    body = _well_formed_manifest_toml().replace(
        'sha256 = "<computed-on-publish>"',
        'sha256 = "abc123"',
        1,
    )
    manifest = tmp_path / "m.toml"
    manifest.write_text(body)
    rc = mod.main(["--manifest", str(manifest)])
    assert rc == 1
    assert "64-char lowercase hex" in capsys.readouterr().err


def test_forward_compat_within_known_schema(mod, tmp_path: Path):
    """schema_version <= MAX_KNOWN_SCHEMA_VERSION must pass."""
    assert mod.MAX_KNOWN_SCHEMA_VERSION >= 2
    body = _well_formed_manifest_toml().replace(
        'spec_version = "1.0"', f'spec_version = "{mod.MAX_KNOWN_SCHEMA_VERSION}.0"'
    )
    manifest = tmp_path / "m.toml"
    manifest.write_text(body)
    assert mod.main(["--manifest", str(manifest)]) == 0


def test_forward_compat_beyond_known_schema_fails(mod, tmp_path: Path, capsys):
    """Bumping schema_version past MAX_KNOWN MUST fail with a guidance message.

    This is a reverse-direction safety: the gate cannot auto-trust a
    future schema (which may add new required keys); it forces the script
    to be bumped in the same PR.
    """
    body = _well_formed_manifest_toml().replace(
        'spec_version = "1.0"',
        f'spec_version = "{mod.MAX_KNOWN_SCHEMA_VERSION + 1}.0"',
    )
    manifest = tmp_path / "m.toml"
    manifest.write_text(body)
    rc = mod.main(["--manifest", str(manifest)])
    assert rc == 1
    err = capsys.readouterr().err
    assert "MAX_KNOWN_SCHEMA_VERSION" in err


def test_silent_zero_warning_when_models_empty(mod, tmp_path: Path, capsys):
    body = textwrap.dedent("""
        [meta]
        spec_version = "1.0"
        canonical_source = "docs/spec/model-sha256-manifest.toml"
        hash_algorithm = "SHA-256"
        hash_encoding = "lowercase hex, 64 chars"
        update_policy = "n/a"
        forward_compat_policy = "strict"
    """)
    manifest = tmp_path / "m.toml"
    manifest.write_text(body)
    rc = mod.main(["--manifest", str(manifest)])
    captured = capsys.readouterr()
    assert rc == 1  # missing every expected model
    assert "Collected manifest entries (models=0" in captured.err
    assert "::warning::" in captured.err


# ---------------------------------------------------------------------------
# Mirror URLs and voice catalog coverage (Issue #1083)
# ---------------------------------------------------------------------------

REV = "d15064792c4e4f2ffd66c10ecc2fd5a99ff0e16a"
REAL_SHA = "5289e9b6eaf21080803b7fe1c4dc85b5491d4c216121207a41df18dd5f68e5d7"


def _published_entry(
    *,
    url: str,
    status: str = "published",
    revision: str | None = REV,
    filename: str = "voice.onnx",
) -> dict:
    model = {
        "name": "x",
        "description": "x",
        "hf_mirror_repo": "owner/repo",
        "hf_mirror_url": url,
        "publish_status": status,
        "artifacts": [
            {"filename": filename, "sha256": REAL_SHA, "bytes": 1},
            {"filename": "config.json", "role": "config", "sha256": REAL_SHA, "bytes": 1},
        ],
    }
    if revision is not None:
        model["hf_revision"] = revision
    return model


def test_pinned_mirror_url_accepted(mod):
    url = f"https://huggingface.co/owner/repo/resolve/{REV}/voice.onnx"
    assert mod._check_mirror_url("x", _published_entry(url=url)) == []


def test_mirror_url_on_main_rejected(mod):
    """`resolve/main` was how six manifest URLs went 404 unnoticed."""
    url = "https://huggingface.co/owner/repo/resolve/main/voice.onnx"
    errors = mod._check_mirror_url("x", _published_entry(url=url, revision=None))
    assert any("hf_revision" in e for e in errors)


def test_mirror_url_on_unpublished_entry_rejected(mod):
    url = f"https://huggingface.co/owner/repo/resolve/{REV}/voice.onnx"
    errors = mod._check_mirror_url(
        "x", _published_entry(url=url, status="pending")
    )
    assert any("publish_status" in e for e in errors)


def test_mirror_url_must_name_an_artifact(mod):
    url = f"https://huggingface.co/owner/repo/resolve/{REV}/other.onnx"
    errors = mod._check_mirror_url("x", _published_entry(url=url))
    assert any("not one of the entry's artifacts" in e for e in errors)


def test_bare_artifact_filename_sits_next_to_the_url(mod):
    """zs-v1 lists `base.onnx` while the URL is under `releases/zs-v1/`."""
    url = f"https://huggingface.co/owner/repo/resolve/{REV}/releases/zs-v1/voice.onnx"
    model = _published_entry(url=url)
    assert mod._check_mirror_url("x", model) == []
    assert mod.artifact_paths(model) == {
        "releases/zs-v1/voice.onnx",
        "releases/zs-v1/config.json",
    }


def _catalog(**entry) -> dict:
    base = {
        "repo_id": "owner/repo",
        "onnx_file": "voice.onnx",
        "config_file": "config.json",
    }
    base.update(entry)
    return {"voice_catalog": {"_comment": "x", "k": base}}


def test_catalog_file_pinned_by_published_entry(mod):
    url = f"https://huggingface.co/owner/repo/resolve/{REV}/voice.onnx"
    manifest = {"models": [_published_entry(url=url)]}
    assert mod.check_catalog_coverage(manifest, _catalog()) == []


def test_catalog_file_missing_from_manifest_fails(mod):
    url = f"https://huggingface.co/owner/repo/resolve/{REV}/voice.onnx"
    manifest = {"models": [_published_entry(url=url)]}
    errors = mod.check_catalog_coverage(manifest, _catalog(onnx_file="other.onnx"))
    assert len(errors) == 1
    assert "owner/repo/other.onnx" in errors[0]


def test_catalog_revision_must_match(mod):
    url = f"https://huggingface.co/owner/repo/resolve/{REV}/voice.onnx"
    manifest = {"models": [_published_entry(url=url)]}
    errors = mod.check_catalog_coverage(manifest, _catalog(revision="0" * 40))
    assert len(errors) == 2


def test_catalog_file_on_unpublished_entry_fails(mod):
    model = _published_entry(
        url=f"https://huggingface.co/owner/repo/resolve/{REV}/voice.onnx",
        status="pending",
    )
    errors = mod.check_catalog_coverage({"models": [model]}, _catalog())
    assert len(errors) == 2


def test_catalog_check_runs_with_explicit_catalog(mod, tmp_path: Path, capsys):
    manifest = tmp_path / "m.toml"
    manifest.write_text(_well_formed_manifest_toml())
    catalog = tmp_path / "c.json"
    catalog.write_text(json.dumps(_catalog()))
    rc = mod.main(["--manifest", str(manifest), "--catalog", str(catalog)])
    assert rc == 1
    assert "no published manifest entry pins" in capsys.readouterr().err


def test_real_manifest_mirror_urls_are_pinned(mod):
    data = tomllib.loads(mod.MANIFEST.read_text(encoding="utf-8"))
    errors = [
        e
        for model in data["models"]
        for e in mod._check_mirror_url(model["name"], model)
    ]
    assert errors == []


def test_real_catalog_files_are_pinned(mod):
    """`--model tsukuyomi` / `css10` / `base` download only pinned bytes."""
    data = tomllib.loads(mod.MANIFEST.read_text(encoding="utf-8"))
    catalog = json.loads(mod.CATALOG.read_text(encoding="utf-8"))
    assert mod.check_catalog_coverage(data, catalog) == []
