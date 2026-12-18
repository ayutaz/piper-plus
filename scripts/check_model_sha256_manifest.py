#!/usr/bin/env python3
"""Structural drift check for docs/spec/model-sha256-manifest.toml (M2 T-005).

The companion `scripts/verify_model_checksums.py` is a release-time tool
that computes an actual file's SHA256 and looks it up here. This script
runs in CI / pre-commit and gates the *structure* of the manifest itself:
that every entry is well-formed, that the placeholder sentinel is uniform,
and that the model inventory matches the EXPECTED_MODELS set below — which
is a *hand-curated mirror* of CLAUDE.md's "学習済みモデル" table. The set
is hardcoded (not parsed from CLAUDE.md), so when models are added or
removed both this script and CLAUDE.md MUST be updated in the same PR.

Why split it out:
  * Most entries today carry `sha256 = "<computed-on-publish>"` placeholders
    because the hashes are filled in at publish time. A loader-vs-manifest
    diff (the original T-005 ambition) is therefore vacuous until the
    publish pipeline lands. This script enforces the *constraints we have
    now* so the manifest cannot silently rot before the publish gate.
  * The forward-compat schema_version loader pattern (mirroring
    check_loanword_consistency.py) is asserted so that a future
    schema_version=2 bump can add fields without breaking this gate.

Mirror URLs and the voice catalog:
  * An entry that names an `hf_mirror_url` must be `publish_status =
    "published"`, pin `hf_revision` (a 40-char commit), and point at
    `https://huggingface.co/<hf_mirror_repo>/resolve/<hf_revision>/<path>`
    where `<path>` is one of its artifacts. A `resolve/main` URL can stop
    existing without any signal (Issue #1083: six such URLs returned 404).
  * Every file the canonical voice catalog
    (`test/model_resolution_vectors.json` `voice_catalog`) downloads -- the
    `onnx_file` and `config_file` of each entry -- must be an artifact of a
    published entry with the same repo (and the same revision when the
    catalog pins one). Otherwise `--model tsukuyomi` fetches bytes the
    manifest has no hash for. The catalog check runs against the repo
    catalog by default; with `--manifest` alone (fixtures) it runs only when
    `--catalog` is also given.

Exit codes:
  0 -- structure is well-formed
  1 -- spec drift (model count, missing required keys, malformed placeholder)
  2 -- spec file missing / unreadable
"""

from __future__ import annotations

import argparse
import json
import posixpath
import re
import sys
import tomllib
from pathlib import Path

from platform_utils import force_utf8_output


force_utf8_output()

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = REPO_ROOT / "docs" / "spec" / "model-sha256-manifest.toml"
CATALOG = REPO_ROOT / "test" / "model_resolution_vectors.json"

HF_RESOLVE_PREFIX = "https://huggingface.co/"
HF_REVISION_RE = re.compile(r"[0-9a-f]{40}")

# Mirrored from CLAUDE.md "学習済みモデル" table + speaker encoder.
# Adding / removing a model requires updating BOTH this list and the
# manifest in the same commit — that is exactly what this gate enforces.
EXPECTED_MODELS = {
    "multilingual-6lang-base",  # [Archived/v1.11]
    "multilingual-6lang-mb-istft",  # legacy compatibility base
    "tsukuyomi-6lang-v2",  # [Archived/v1.11]
    "tsukuyomi-mb-istft",  # legacy compatibility fine-tune
    "css10-ja-6lang",  # CSS10 JA 6lang
    "speaker-encoder-ecapa-tdnn",  # voice cloning
    "zero-shot-base-zs-v1",  # public experimental v7 baseline
    "tsukuyomi-zs-v1",  # public fixed-voice fine-tune of the same generation
    "tsukuyomi-chan-6lang-fp16",  # file the catalog's `tsukuyomi` downloads
    "css10-ja-6lang-fp16",  # file the catalog's `css10` downloads
}

# Forward-compat boundary: schema_version values up to and including this
# number are accepted; a higher major fails the gate. The rationale is
# fail-fast — a future schema bump may add required keys this script does
# not yet validate, so we force the schema introduction PR to also bump
# MAX_KNOWN_SCHEMA_VERSION (and extend the validators) in the same change.
MAX_KNOWN_SCHEMA_VERSION = 2

REQUIRED_META_KEYS = (
    "spec_version",
    "canonical_source",
    "hash_algorithm",
    "hash_encoding",
    "update_policy",
    "forward_compat_policy",
)

REQUIRED_MODEL_KEYS = ("name", "description")
REQUIRED_ARTIFACT_KEYS = ("filename", "sha256")

PLACEHOLDER_SHA256 = "<computed-on-publish>"
SHA256_HEX_LEN = 64


def _silent_zero_log(*, models: int, artifacts: int) -> None:
    """Echo Collected line so a zero count is never invisible (NFR-5.3).

    The same defensive pattern used by check_action_sha_drift.py and
    verify_rekor_releases.py — fail loudly when the parser walked over an
    empty manifest. ::warning:: lifts the line into the GH Actions UI.
    """
    msg = f"Collected manifest entries (models={models}, artifacts={artifacts})"
    print(msg, file=sys.stderr)
    if models == 0 or artifacts == 0:
        print(
            "::warning::model-sha256-manifest is empty — paths filter mismatch?",
            file=sys.stderr,
        )


def _check_artifact(
    model_name: str, idx: int, artifact: dict, *, published: bool = False
) -> list[str]:
    errors: list[str] = []
    for key in REQUIRED_ARTIFACT_KEYS:
        if key not in artifact:
            errors.append(f"{model_name}.artifacts[{idx}] missing required key '{key}'")
    sha = artifact.get("sha256")
    if published and sha in (None, "", PLACEHOLDER_SHA256):
        errors.append(
            f"{model_name}.artifacts[{idx}].sha256 must be a real digest for a published model"
        )
    if published and (type(artifact.get("bytes")) is not int or artifact["bytes"] <= 0):
        errors.append(
            f"{model_name}.artifacts[{idx}].bytes must be a positive integer for a published model"
        )
    if sha != PLACEHOLDER_SHA256:
        if not (
            isinstance(sha, str)
            and len(sha) == SHA256_HEX_LEN
            and all(c in "0123456789abcdef" for c in sha)
        ):
            errors.append(
                f"{model_name}.artifacts[{idx}].sha256 is neither the "
                f"'{PLACEHOLDER_SHA256}' sentinel nor a 64-char lowercase "
                f"hex digest (got: {sha!r})"
            )
    return errors


def _mirror_url_path(model: dict) -> str | None:
    """Return the repo path an entry's `hf_mirror_url` points at, if any."""
    url = model.get("hf_mirror_url")
    repo = model.get("hf_mirror_repo")
    revision = model.get("hf_revision")
    if not (isinstance(url, str) and isinstance(repo, str) and isinstance(revision, str)):
        return None
    prefix = f"{HF_RESOLVE_PREFIX}{repo}/resolve/{revision}/"
    if not url.startswith(prefix):
        return None
    return url[len(prefix) :]


def artifact_paths(model: dict) -> set[str]:
    """Repo paths of an entry's artifacts.

    A bare filename sits next to the mirror URL's file (zs-v1 lists
    `base.onnx` under `releases/zs-v1/`); a filename with a `/` is already
    the full repo path.
    """
    url_path = _mirror_url_path(model)
    base_dir = posixpath.dirname(url_path) if url_path else ""
    paths: set[str] = set()
    for artifact in model.get("artifacts", []):
        filename = artifact.get("filename")
        if not isinstance(filename, str):
            continue
        if "/" in filename or not base_dir:
            paths.add(filename)
        else:
            paths.add(f"{base_dir}/{filename}")
    return paths


def _check_mirror_url(model_name: str, model: dict) -> list[str]:
    if "hf_mirror_url" not in model:
        return []
    errors: list[str] = []
    if model.get("publish_status") != "published":
        errors.append(
            f"{model_name}: hf_mirror_url is set but publish_status is not "
            "'published'; drop the URL for a file that is not on Hugging Face"
        )
    revision = model.get("hf_revision")
    if not (isinstance(revision, str) and HF_REVISION_RE.fullmatch(revision)):
        errors.append(
            f"{model_name}: hf_mirror_url needs hf_revision pinned to a "
            f"40-char commit (got {revision!r}); a `resolve/main` URL can "
            "disappear without notice"
        )
        return errors
    url_path = _mirror_url_path(model)
    if url_path is None:
        errors.append(
            f"{model_name}: hf_mirror_url must be "
            f"{HF_RESOLVE_PREFIX}<hf_mirror_repo>/resolve/<hf_revision>/<path> "
            f"(got {model.get('hf_mirror_url')!r})"
        )
    elif url_path not in artifact_paths(model):
        errors.append(
            f"{model_name}: hf_mirror_url points at {url_path!r}, which is not "
            "one of the entry's artifacts"
        )
    return errors


def check_catalog_coverage(manifest: dict, catalog: dict) -> list[str]:
    """Every file the voice catalog downloads must be pinned by the manifest."""
    errors: list[str] = []
    published = [
        model
        for model in manifest.get("models", [])
        if model.get("publish_status") == "published"
    ]
    entries = catalog.get("voice_catalog", {})
    for key, entry in entries.items():
        if key.startswith("_") or not isinstance(entry, dict):
            continue
        repo = entry.get("repo_id")
        wanted = [entry.get("onnx_file"), entry.get("config_file")]
        revision = entry.get("revision")
        candidates = [
            model
            for model in published
            if model.get("hf_mirror_repo") == repo
            and (revision is None or model.get("hf_revision") == revision)
        ]
        for path in wanted:
            if not any(path in artifact_paths(model) for model in candidates):
                pinned = f" at revision {revision}" if revision else ""
                errors.append(
                    f"voice_catalog[{key}] downloads {repo}/{path}{pinned}, "
                    "which no published manifest entry pins"
                )
    return errors


def check_manifest(data: dict) -> list[str]:
    errors: list[str] = []

    meta = data.get("meta", {})
    for key in REQUIRED_META_KEYS:
        if key not in meta:
            errors.append(f"[meta] missing required key '{key}'")

    schema_version = meta.get("spec_version")
    if schema_version is None:
        errors.append("[meta].spec_version missing")
    else:
        try:
            major = int(str(schema_version).split(".", 1)[0])
        except ValueError:
            errors.append(f"[meta].spec_version not parseable: {schema_version!r}")
        else:
            if major > MAX_KNOWN_SCHEMA_VERSION:
                errors.append(
                    f"[meta].spec_version major={major} exceeds "
                    f"MAX_KNOWN_SCHEMA_VERSION={MAX_KNOWN_SCHEMA_VERSION}; "
                    "bump the constant in check_model_sha256_manifest.py "
                    "and add forward-compat handling for the new fields."
                )

    models = data.get("models", [])
    seen_names: set[str] = set()
    artifact_count = 0
    for i, model in enumerate(models):
        for key in REQUIRED_MODEL_KEYS:
            if key not in model:
                errors.append(f"[[models]][{i}] missing required key '{key}'")
        name = model.get("name")
        if name:
            if name in seen_names:
                errors.append(f"[[models]] duplicate name '{name}'")
            seen_names.add(name)
        artifacts = model.get("artifacts", [])
        if not artifacts:
            errors.append(f"[[models]] '{name}' has no [[models.artifacts]]")
        errors.extend(_check_mirror_url(name or f"<idx-{i}>", model))
        for j, artifact in enumerate(artifacts):
            artifact_count += 1
            errors.extend(
                _check_artifact(
                    name or f"<idx-{i}>",
                    j,
                    artifact,
                    published=model.get("publish_status") == "published",
                )
            )

    missing = EXPECTED_MODELS - seen_names
    extra = seen_names - EXPECTED_MODELS
    if missing:
        errors.append(
            f"[[models]] missing expected entries: {sorted(missing)}. "
            "If you removed a model, also remove it from "
            "EXPECTED_MODELS in this script (CLAUDE.md mirror)."
        )
    if extra:
        errors.append(
            f"[[models]] unexpected entries: {sorted(extra)}. "
            "Add them to EXPECTED_MODELS in this script and to "
            "CLAUDE.md's 学習済みモデル table."
        )

    _silent_zero_log(models=len(seen_names), artifacts=artifact_count)
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=MANIFEST,
        help="Path to model-sha256-manifest.toml (default: docs/spec/...)",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=None,
        help=(
            "Path to model_resolution_vectors.json whose voice_catalog must be "
            "pinned (default: the repo catalog, unless --manifest is given)"
        ),
    )
    args = parser.parse_args(argv)
    catalog_path = args.catalog
    if catalog_path is None and args.manifest == MANIFEST:
        catalog_path = CATALOG

    if not args.manifest.exists():
        print(f"ERROR: manifest missing: {args.manifest}", file=sys.stderr)
        return 2

    try:
        data = tomllib.loads(args.manifest.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, OSError) as exc:
        print(f"ERROR: failed to parse {args.manifest}: {exc}", file=sys.stderr)
        return 2

    errors = check_manifest(data)
    if catalog_path is not None:
        try:
            catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            print(f"ERROR: failed to read {catalog_path}: {exc}", file=sys.stderr)
            return 2
        errors.extend(check_catalog_coverage(data, catalog))
    if errors:
        print(
            f"model-sha256-manifest.toml drift ({len(errors)} issues):", file=sys.stderr
        )
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("model-sha256-manifest.toml structure OK", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
