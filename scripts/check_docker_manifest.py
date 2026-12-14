"""Validate a published multi-platform Docker manifest before signing it."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
ATTESTATION_TYPE = "attestation-manifest"


def validate_manifest(
    payload: dict[str, object], expected_platforms: set[str]
) -> tuple[set[str], int]:
    manifests = payload.get("manifests")
    if not isinstance(manifests, list) or not manifests:
        raise ValueError("manifest index has no manifests")

    platforms: set[str] = set()
    platform_digests: dict[str, str] = {}
    attestation_targets: set[str] = set()
    attestation_count = 0
    for descriptor in manifests:
        if not isinstance(descriptor, dict):
            raise ValueError("manifest descriptor is not an object")
        digest = descriptor.get("digest")
        if not isinstance(digest, str) or not DIGEST_RE.fullmatch(digest):
            raise ValueError(f"manifest descriptor has invalid digest: {digest!r}")

        annotations = descriptor.get("annotations")
        if isinstance(annotations, dict) and annotations.get(
            "vnd.docker.reference.type"
        ) == ATTESTATION_TYPE:
            attestation_count += 1
            target = annotations.get("vnd.docker.reference.digest")
            if not isinstance(target, str) or not DIGEST_RE.fullmatch(target):
                raise ValueError(
                    f"attestation has invalid reference digest: {target!r}"
                )
            attestation_targets.add(target)

        platform = descriptor.get("platform")
        if not isinstance(platform, dict):
            continue
        operating_system = platform.get("os")
        architecture = platform.get("architecture")
        if operating_system == "unknown" and architecture == "unknown":
            continue
        if operating_system != "linux" or architecture not in {"amd64", "arm64"}:
            raise ValueError(f"unexpected manifest platform: {platform!r}")
        name = f"{operating_system}/{architecture}"
        if name in platform_digests:
            raise ValueError(f"duplicate manifest platform: {name}")
        platforms.add(name)
        platform_digests[name] = digest

    if platforms != expected_platforms:
        raise ValueError(
            f"manifest platforms {sorted(platforms)!r} do not match "
            f"expected {sorted(expected_platforms)!r}"
        )
    if attestation_count == 0:
        raise ValueError("manifest index has no attestation descriptor")
    missing_attestations = set(platform_digests.values()) - attestation_targets
    if missing_attestations:
        raise ValueError(
            "missing attestation descriptor for platform digest(s): "
            + ", ".join(sorted(missing_attestations))
        )
    return platforms, attestation_count


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--expected-platform", action="append", required=True)
    args = parser.parse_args()

    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    platforms, attestations = validate_manifest(
        payload, set(args.expected_platform)
    )
    print(
        f"validated {len(platforms)} platform(s) and "
        f"{attestations} attestation descriptor(s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
