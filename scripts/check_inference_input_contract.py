#!/usr/bin/env python3
# editorconfig-checker-disable-file (docstring uses aligned-table 2-space indent)
"""Inference-input contract verifier.

`docs/spec/inference-input-contract.toml` declares numeric constants and
error-prefix conventions that the canonical Python runtime is expected to
match. Without a CI gate, the contract drifts silently — a developer can
change ``MAX_TEXT_BYTES`` to 2 MiB without anyone touching the toml.

Constants checked against the Python implementation:

  toml [text].http_max_bytes              == python http_server.MAX_TEXT_BYTES
  toml [speaker_embedding].emb_dim        == ecapa_tdnn ECAPA_TDNN(emb_dim=...)

How config.json is interpreted (Issues #1071 / #1082), every runtime:

  - the shared fixture (tests/fixtures/config/config_interpretation_cases.json)
    agrees with the toml ([scales] defaults, [scales.resolution],
    [phoneme_type], [speaker_embedding.resolution]) and every case in it
    follows the rule the toml states (a small reference resolver below);
  - every runtime in ``runtimes`` has a test file that loads the fixture, for
    each of the three rules (the file must name the fixture path);
  - every [[scales.resolution.fallback_sites]] entry holds the fallback
    0.4 / 1.0 / 0.5 (a regex per scale captures the literal);
  - no [[scales.resolution.no_default_sites]] entry point (CLI flag, API
    argument, HTTP field) gives a scale a value of its own: its ``forbid``
    regexes must not match. Such a default turns "not given" into an
    explicit value and hides the config's ``inference`` section.

Out of scope (informational only, not gated):
  - per-runtime error-prefix conformance (toml's `implementation_status`
    already says most runtimes pass-through to ORT; gating would block
    merges on a not-yet-implemented contract).
  - phoneme_ids range — runtimes do not currently validate it (per toml
    `implementation_status`).
  - scales range — checked by the shared-fixture scale range gate under
    tests/scripts (fixture + per-runtime consumer tests, Issue #1084).

Usage:
    python scripts/check_inference_input_contract.py

Exit codes:
    0 -- contract matches the implementations
    1 -- drift detected
"""

from __future__ import annotations

import json
import re
import sys
import tomllib
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT = REPO_ROOT / "docs/spec/inference-input-contract.toml"

HTTP_SERVER = REPO_ROOT / "src/python_run/piper_plus/http_server.py"
ECAPA = REPO_ROOT / "src/python/piper_train/speaker_encoder/ecapa_tdnn.py"


def _eval_simple_int(expr: str) -> int | None:
    """Evaluate a literal-only integer expression like '1 * 1024 * 1024'.

    The whitelist below permits digits, whitespace, ``+ - * / ( )`` only,
    but two consecutive ``*`` reads as the Python power operator — which
    a hostile PR could weaponise (``10**10000000`` exhausts memory on
    the CI runner). Reject any ``**`` substring explicitly so the
    operator is never reachable.
    """
    if not re.match(r"^[\d\s*+\-/()]+$", expr):
        return None
    if "**" in expr:
        return None
    try:
        return int(eval(expr, {"__builtins__": {}}, {}))  # noqa: S307 — sandboxed
    except Exception:
        # Non-numeric RHS (e.g. a string literal slipped through the
        # whitelist via parens) — caller treats this as "no constant
        # found" and reports a contract miss.
        return None


def grep_constant(path: Path, name_pattern: str) -> str | None:
    """Find ``NAME = <expr>`` and return the evaluated RHS as a string."""
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(rf"^\s*{name_pattern}\s*=\s*([^#]+?)\s*(?:#.*)?$", line)
        if not m:
            continue
        rhs = m.group(1).strip().rstrip(",").strip()
        if rhs.startswith(("'", '"')):
            return rhs.strip("'\"")
        ival = _eval_simple_int(rhs)
        if ival is not None:
            return str(ival)
        try:
            return str(float(rhs))
        except ValueError:
            return rhs
    return None


FIXTURE_KEY = "fixture"
SCALE_NAMES = ("noise_scale", "length_scale", "noise_w")
TOLERANCE = 1e-6


def _load_fixture(rel: str) -> dict:
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


def reference_scales(case: dict, fallback: dict, config_keys: dict) -> dict:
    """The [scales.resolution] rule: explicit > config inference > fallback."""
    section = case.get("config_inference") or {}
    resolved = {}
    for name in SCALE_NAMES:
        if name in case.get("explicit", {}):
            resolved[name] = case["explicit"][name]
            continue
        resolved[name] = fallback[name]
        for key in config_keys[name]:
            if section.get(key) is not None:
                resolved[name] = section[key]
                break
    return resolved


def reference_phoneme_type(case: dict, rule: dict) -> tuple[str | None, str | None]:
    """(kind, error code) under the [phoneme_type] rule."""
    if not case.get("present", False):
        value = rule["default"]
    else:
        value = case.get("value")
    if not isinstance(value, str) or value not in rule["accepted"]:
        return None, rule["error_codes"]["codes"][0]
    return rule.get("aliases", {}).get(value, value), None


def reference_embedding_dim(case: dict) -> tuple[int | None, str | None]:
    """(width, error code) under the [speaker_embedding.resolution] rule."""
    graph, config = case["graph_dim"], case["config_dim"]
    if graph is None:
        return None, None
    if config is not None and (
        not isinstance(config, int) or isinstance(config, bool) or config <= 0
    ):
        return None, "invalid-config-dim"
    if isinstance(graph, int) and graph > 0:
        if config is not None and config != graph:
            return None, "config-dim-mismatch"
        return graph, None
    if config is None:
        return None, "dim-unknown"
    return config, None


def check_fixture(spec: dict) -> list[str]:
    """The fixture agrees with the toml, and each case with the toml's rule."""
    errors: list[str] = []
    scales = spec["scales"]
    resolution = scales["resolution"]
    rel = resolution[FIXTURE_KEY]
    for section, key in (
        (spec["phoneme_type"], FIXTURE_KEY),
        (spec["speaker_embedding"]["resolution"], FIXTURE_KEY),
    ):
        if section.get(key) != rel:
            errors.append(
                f"fixture path differs between sections: {section.get(key)!r} != {rel!r}"
            )
    if not (REPO_ROOT / rel).is_file():
        return errors + [f"fixture missing: {rel}"]
    fixture = _load_fixture(rel)

    fallback = {name: float(scales[f"default_{name}"]) for name in SCALE_NAMES}
    if {k: float(v) for k, v in fixture["scales"]["fallback"].items()} != fallback:
        errors.append(
            f"fixture scales.fallback {fixture['scales']['fallback']} != toml defaults {fallback}"
        )
    for case in fixture["scales"]["cases"]:
        want = reference_scales(case, fallback, resolution["config_keys"])
        got = case["expected"]
        if any(abs(float(got[n]) - float(want[n])) > TOLERANCE for n in SCALE_NAMES):
            errors.append(
                f"fixture scales case {case['name']!r}: expected {got} but the rule gives {want}"
            )

    rule = spec["phoneme_type"]
    pt = fixture["phoneme_type"]
    for key, want in (
        ("default", rule["default"]),
        ("accepted", rule["accepted"]),
        ("error_prefix", rule["error_codes"]["prefix"]),
        ("error_code", rule["error_codes"]["codes"][0]),
    ):
        if pt.get(key) != want:
            errors.append(
                f"fixture phoneme_type.{key} {pt.get(key)!r} != toml {want!r}"
            )
    for case in pt["cases"]:
        kind, code = reference_phoneme_type(case, rule)
        if (case.get("expected_kind"), case.get("expected_error")) != (kind, code):
            errors.append(
                f"fixture phoneme_type case {case['name']!r}: expected "
                f"{(case.get('expected_kind'), case.get('expected_error'))} but the rule gives {(kind, code)}"
            )

    emb = spec["speaker_embedding"]
    dim = fixture["speaker_embedding_dim"]
    if dim.get("config_key") != emb["resolution"]["config_key"]:
        errors.append(
            f"fixture speaker_embedding_dim.config_key {dim.get('config_key')!r} != toml {emb['resolution']['config_key']!r}"
        )
    if dim.get("error_prefix") != emb["error_codes"]["prefix"]:
        errors.append(
            "fixture speaker_embedding_dim.error_prefix != toml [speaker_embedding.error_codes].prefix"
        )
    for case in dim["cases"]:
        width, code = reference_embedding_dim(case)
        if code is not None and code not in emb["error_codes"]["codes"]:
            errors.append(
                f"error code {code!r} is not in toml [speaker_embedding.error_codes]"
            )
        if (case.get("expected"), case.get("expected_error")) != (width, code):
            errors.append(
                f"fixture speaker_embedding_dim case {case['name']!r}: expected "
                f"{(case.get('expected'), case.get('expected_error'))} but the rule gives {(width, code)}"
            )
    return errors


def check_consumers(label: str, section: dict, runtimes: list[str]) -> list[str]:
    """Every runtime has a test file that names the fixture."""
    errors: list[str] = []
    rel = section[FIXTURE_KEY]
    covered: set[str] = set()
    for entry in section.get("consumers", []):
        path = REPO_ROOT / entry["path"]
        if not path.is_file():
            errors.append(f"{label}: consumer missing: {entry['path']}")
            continue
        if rel not in path.read_text(encoding="utf-8"):
            errors.append(f"{label}: {entry['path']} does not load {rel}")
            continue
        covered.add(entry["runtime"])
    for runtime in runtimes:
        if runtime not in covered:
            errors.append(f"{label}: no consumer test for runtime {runtime!r}")
    return errors


def check_fallback_sites(spec: dict) -> list[str]:
    """Every fallback site holds the toml's 0.4 / 1.0 / 0.5."""
    errors: list[str] = []
    scales = spec["scales"]
    for site in scales["resolution"].get("fallback_sites", []):
        path = REPO_ROOT / site["path"]
        if not path.is_file():
            errors.append(f"fallback site missing: {site['path']}")
            continue
        text = path.read_text(encoding="utf-8")
        for name in SCALE_NAMES:
            m = re.search(site[name], text, re.MULTILINE)
            want = float(scales[f"default_{name}"])
            if not m:
                errors.append(
                    f"{site['path']}: no {name} fallback matches {site[name]!r}"
                )
            elif abs(float(m.group(1)) - want) > TOLERANCE:
                errors.append(
                    f"{site['path']}: {name} fallback {m.group(1)} != contract {want}"
                )
    return errors


def check_no_default_sites(spec: dict) -> list[str]:
    """No entry point gives a scale a default of its own."""
    errors: list[str] = []
    for site in spec["scales"]["resolution"].get("no_default_sites", []):
        path = REPO_ROOT / site["path"]
        if not path.is_file():
            errors.append(f"entry point missing: {site['path']} ({site['entry']})")
            continue
        text = path.read_text(encoding="utf-8")
        for pattern in site["forbid"]:
            m = re.search(pattern, text, re.MULTILINE)
            if m:
                line = text.count("\n", 0, m.start()) + 1
                errors.append(
                    f"{site['path']}:{line}: {site['entry']} gives a scale its own default "
                    f"({m.group(0).strip()!r}); leave it unset so the config's inference section applies"
                )
    return errors


def main(argv: list[str] | None = None) -> int:
    if not CONTRACT.exists():
        print(f"ERROR: contract missing: {CONTRACT}", file=sys.stderr)
        return 1

    with CONTRACT.open("rb") as f:
        spec = tomllib.load(f)

    expectations: list[tuple[str, str, str, str]] = []
    # (label, expected, actual, source-of-actual)

    expectations.append(
        (
            "http_max_bytes",
            str(spec["text"]["http_max_bytes"]),
            grep_constant(HTTP_SERVER, "MAX_TEXT_BYTES") or "<not found>",
            "http_server.py:MAX_TEXT_BYTES",
        )
    )

    # PR #222 (Zero-Shot TTS): emb_dim is split by export mode.
    # legacy_ecapa_tdnn=256 (ECAPA-TDNN), zero_shot_cam_plus=192 (CAM++).
    # Validate the legacy ECAPA dim against ecapa_tdnn.py (CAM++ uses a
    # different file and is validated by speaker-encoder-contract checks).
    spk_emb_spec = spec["speaker_embedding"]
    if "export_modes" in spk_emb_spec:
        # New split-by-export-mode schema
        legacy_dim = str(spk_emb_spec["export_modes"]["legacy_ecapa_tdnn"]["emb_dim"])
        expectations.append(
            (
                "speaker_embedding.export_modes.legacy_ecapa_tdnn.emb_dim",
                legacy_dim,
                grep_constant(ECAPA, "emb_dim: int") or "<not found>",
                "ecapa_tdnn.py:ECAPA_TDNN(emb_dim=...)",
            )
        )
    else:
        # Legacy flat schema (pre-PR-#222)
        expectations.append(
            (
                "speaker_embedding.emb_dim",
                str(spk_emb_spec["emb_dim"]),
                grep_constant(ECAPA, "emb_dim: int") or "<not found>",
                "ecapa_tdnn.py:ECAPA_TDNN(emb_dim=...)",
            )
        )

    rule_errors = check_fixture(spec)
    runtimes = spec["scales"]["resolution"]["runtimes"]
    for label, section in (
        ("[scales.resolution]", spec["scales"]["resolution"]),
        ("[phoneme_type]", spec["phoneme_type"]),
        ("[speaker_embedding.resolution]", spec["speaker_embedding"]["resolution"]),
        # The same width rule, through the shared ONNX I/O kinds fixture.
        (
            "[speaker_embedding.resolution.onnx_io_kinds]",
            spec["speaker_embedding"]["resolution"]["onnx_io_kinds"],
        ),
    ):
        rule_errors += check_consumers(label, section, runtimes)
    rule_errors += check_fallback_sites(spec)
    rule_errors += check_no_default_sites(spec)

    failed: list[tuple[str, str, str, str]] = []
    print(f"Contract: {CONTRACT.relative_to(REPO_ROOT)}")
    print()
    for label, expected, actual, source in expectations:
        if expected == actual:
            print(f"  OK   {label}: {expected}  ({source})")
        else:
            print(
                f"  FAIL {label}: contract={expected} != actual={actual}  ({source})",
                file=sys.stderr,
            )
            failed.append((label, expected, actual, source))

    for error in rule_errors:
        print(f"  FAIL {error}", file=sys.stderr)
    if not rule_errors:
        print(
            "  OK   config interpretation: fixture, consumers, fallback and entry points"
        )

    if failed or rule_errors:
        print(
            f"\n{len(failed) + len(rule_errors)} contract drift(s) detected. "
            f"Update the spec or the implementation, not both.",
            file=sys.stderr,
        )
        return 1

    print(f"\nOK contract matches the implementations ({len(expectations)} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
