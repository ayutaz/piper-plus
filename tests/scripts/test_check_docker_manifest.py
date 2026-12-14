from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


def module():
    spec = importlib.util.spec_from_file_location(
        "check_docker_manifest",
        ROOT / "scripts/check_docker_manifest.py",
    )
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def manifest(include_arm64=True, invalid_digest=False, include_attestation=True):
    amd64_digest = "sha256:" + ("a" * 64 if not invalid_digest else "a")
    arm64_digest = "sha256:" + "b" * 64
    entries = [
        {
            "digest": amd64_digest,
            "platform": {"os": "linux", "architecture": "amd64"},
        }
    ]
    if include_arm64:
        entries.append(
            {
                "digest": arm64_digest,
                "platform": {"os": "linux", "architecture": "arm64"},
            }
        )
    if include_attestation:
        for index, target in enumerate((amd64_digest, arm64_digest)):
            entries.append(
                {
                    "digest": "sha256:" + chr(ord("c") + index) * 64,
                    "platform": {"os": "unknown", "architecture": "unknown"},
                    "annotations": {
                        "vnd.docker.reference.type": "attestation-manifest",
                        "vnd.docker.reference.digest": target,
                    },
                }
            )
    return {"manifests": entries}


def test_manifest_requires_both_platforms_and_attestation():
    platforms, attestations = module().validate_manifest(
        manifest(), {"linux/amd64", "linux/arm64"}
    )
    assert platforms == {"linux/amd64", "linux/arm64"}
    assert attestations == 2


@pytest.mark.parametrize(
    "payload,pattern",
    [
        (manifest(include_arm64=False), "platforms"),
        (manifest(invalid_digest=True), "invalid digest"),
        (manifest(include_attestation=False), "attestation"),
    ],
)
def test_manifest_rejects_incomplete_or_malformed_publish_inputs(payload, pattern):
    with pytest.raises(ValueError, match=pattern):
        module().validate_manifest(payload, {"linux/amd64", "linux/arm64"})


def test_manifest_rejects_duplicate_platform_descriptors():
    payload = manifest()
    payload["manifests"].insert(1, payload["manifests"][0].copy())
    with pytest.raises(ValueError, match="duplicate manifest platform"):
        module().validate_manifest(payload, {"linux/amd64", "linux/arm64"})


def test_manifest_rejects_unlinked_attestation():
    payload = manifest()
    payload["manifests"][-1]["annotations"][
        "vnd.docker.reference.digest"
    ] = "sha256:" + "d" * 64
    with pytest.raises(ValueError, match="missing attestation"):
        module().validate_manifest(payload, {"linux/amd64", "linux/arm64"})
