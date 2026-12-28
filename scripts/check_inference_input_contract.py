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

The graph tensors of docs/spec/onnx-io-signature.toml (Issue #1442):

  - every input of a model kind that the runtimes load has a feed rule
    ([runtime_feed].<name> there, or a section of this contract) and every
    output a [runtime_feed] dtype equal to its own: a new required input
    that no runtime knows to feed fails here;
  - every such input appears in tests/fixtures/onnx_io_kinds/cases.json, and
    every case of a kind has the spec's dtype / rank / fixed axes: a dtype
    changed in the spec without rebuilding the fixture fails here.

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


# ---------------------------------------------------------------------------
# Graph tensors and their feed rules (Issue #1442)
# ---------------------------------------------------------------------------
# docs/spec/onnx-io-signature.toml lists the tensors of every model kind
# ([tensors], [[variants]]) and how a runtime feeds and reads them
# ([runtime_feed]). tests/fixtures/onnx_io_kinds/cases.json (written by
# build_fixtures.py) is the fixture every runtime's tests synthesize. Checked:
#   - every input of a runtime kind has a feed rule: a [runtime_feed].<name>
#     key of the signature, or a section of this contract (``input`` is
#     [phoneme_ids]); every output has [runtime_feed].<dtype key> equal to its
#     dtype. A new input without a rule is one runtimes do not know to feed.
#   - every input appears in a fixture case of a spec kind, so every runtime
#     has fed it in a test; every fixture case of a kind has that kind's
#     names, dtype, rank and fixed / dynamic axes (spec changed, fixture not
#     rebuilt -> drift). Fault cases (kind = null, base_kind = the kind they
#     break) differ on purpose and only need a known base_kind.
# A kind with ``abi`` other than "tts" ("streaming-encoder" /
# "streaming-decoder": export_onnx_streaming.py, which no runtime loads) is outside
# these checks, and so are the tensors only such kinds use (z / y_mask / g).

SIGNATURE = REPO_ROOT / "docs/spec/onnx-io-signature.toml"
RUNTIME_ABI = "tts"
# A graph input whose rule in this contract has another section name.
INPUT_SECTIONS = {"input": "phoneme_ids"}
# A graph output whose [runtime_feed] dtype key is not "<name>_dtype".
OUTPUT_DTYPE_KEYS = {"output": "audio_dtype"}
REBUILD_HINT = "rebuild with tests/fixtures/onnx_io_kinds/build_fixtures.py"


def _runtime_kinds(signature: dict) -> list[dict]:
    return [
        v
        for v in signature.get("variants", [])
        if v.get("abi", RUNTIME_ABI) == RUNTIME_ABI
    ]


def _kind_tensors(signature: dict, kind: dict, role: str) -> dict:
    """``{name: (dtype, shape)}`` of a kind's inputs or outputs, overrides applied."""
    overrides = kind.get("overrides", {})
    out = {}
    for name in kind[role]:
        tensor = {**signature["tensors"].get(name, {}), **overrides.get(name, {})}
        out[name] = (tensor.get("dtype"), list(tensor.get("shape", [])))
    return out


def check_signature_feed(signature: dict, contract: dict) -> list[str]:
    """Every runtime-kind tensor has a feed / read rule."""
    errors: list[str] = []
    tensors = signature.get("tensors", {})
    feed = signature.get("runtime_feed", {})
    used = {
        name
        for kind in signature.get("variants", [])
        for key in ("inputs", "outputs", "optional_inputs", "optional_outputs")
        for name in kind.get(key, [])
    }
    for name in sorted(set(tensors) - used):
        errors.append(
            f"onnx-io-signature.toml [tensors.{name}]: no model kind declares it"
        )
    kinds = _runtime_kinds(signature)
    inputs = sorted({name for kind in kinds for name in kind["inputs"]})
    outputs = sorted({name for kind in kinds for name in kind["outputs"]})
    for name in sorted(set(inputs + outputs) - set(tensors)):
        errors.append(
            f"onnx-io-signature.toml: tensor {name!r} is used by a kind but has "
            f"no [tensors.{name}]"
        )
    for name in inputs:
        section = INPUT_SECTIONS.get(name, name)
        if name not in feed and section not in contract:
            errors.append(
                f"input tensor {name!r} has no feed rule: add [runtime_feed].{name} "
                f"to onnx-io-signature.toml or [{section}] to "
                "inference-input-contract.toml (what every runtime feeds, and when)"
            )
    for name in outputs:
        key = OUTPUT_DTYPE_KEYS.get(name, f"{name}_dtype")
        want = tensors.get(name, {}).get("dtype")
        if key not in feed:
            errors.append(
                f"output tensor {name!r} has no read rule: add [runtime_feed].{key} "
                "to onnx-io-signature.toml"
            )
        elif feed[key] != want:
            errors.append(
                f"onnx-io-signature.toml [runtime_feed].{key} = {feed[key]!r}, "
                f"but [tensors.{name}] dtype = {want!r}"
            )
    return errors


def _compare_case_tensors(case: str, role: str, got: dict, want: dict) -> list[str]:
    errors = []
    missing = sorted(set(want) - set(got))
    extra = sorted(set(got) - set(want))
    if missing:
        errors.append(f"missing {role}(s) {missing}")
    if extra:
        errors.append(f"unexpected {role}(s) {extra}")
    for name in [n for n in want if n in got]:
        want_dtype, want_shape = want[name]
        got_dtype = got[name].get("dtype")
        got_shape = list(got[name].get("shape") or [])
        if got_dtype != want_dtype:
            errors.append(f"{role} {name}: dtype {got_dtype}, spec {want_dtype}")
        if len(got_shape) != len(want_shape):
            errors.append(
                f"{role} {name}: rank {len(got_shape)}, spec rank {len(want_shape)}"
            )
            continue
        for axis, (g, w) in enumerate(zip(got_shape, want_shape, strict=True)):
            if isinstance(w, str) and isinstance(g, int):
                errors.append(
                    f"{role} {name}: axis {axis} is fixed at {g}, spec dynamic ({w})"
                )
            elif isinstance(w, int) and not isinstance(g, int):
                errors.append(
                    f"{role} {name}: axis {axis} is dynamic ({g}), spec fixed {w}"
                )
            elif isinstance(w, int) and g != w:
                errors.append(f"{role} {name}: axis {axis} is {g}, spec {w}")
    return [f"cases.json case {case!r}: {e} ({REBUILD_HINT})" for e in errors]


def check_feed_fixture(signature: dict, cases: dict) -> list[str]:
    """The ONNX I/O kinds fixture covers every input and matches the spec."""
    errors: list[str] = []
    kinds = {k["name"]: k for k in _runtime_kinds(signature)}
    covered: set[str] = set()
    for case in cases.get("cases", []):
        name = case.get("name")
        kind_name = case.get("kind")
        if kind_name is None:
            base = case.get("base_kind")
            if base not in kinds:
                errors.append(
                    f"cases.json case {name!r}: base_kind {base!r} is not a kind of "
                    f"onnx-io-signature.toml ({REBUILD_HINT})"
                )
            continue
        kind = kinds.get(kind_name)
        if kind is None:
            errors.append(
                f"cases.json case {name!r}: kind {kind_name!r} is not a kind of "
                f"onnx-io-signature.toml ({REBUILD_HINT})"
            )
            continue
        for role, key in (("input", "inputs"), ("output", "outputs")):
            errors += _compare_case_tensors(
                name, role, case.get(key, {}), _kind_tensors(signature, kind, key)
            )
        covered |= set(case.get("inputs", {}))
    inputs = sorted({n for kind in kinds.values() for n in kind["inputs"]})
    for tensor in inputs:
        if tensor not in covered:
            errors.append(
                f"input tensor {tensor!r} appears in no case of a model kind in "
                f"cases.json, so no runtime test feeds it: add a case ({REBUILD_HINT})"
            )
    return errors


def check_signature_contract(contract: dict) -> list[str]:
    """The checks above against the signature spec and fixture in the repository."""
    if not SIGNATURE.is_file():
        return [f"signature spec missing: {SIGNATURE}"]
    with SIGNATURE.open("rb") as f:
        signature = tomllib.load(f)
    errors = check_signature_feed(signature, contract)
    rel = signature.get("runtime_feed", {}).get("fixture")
    if not rel or not (REPO_ROOT / rel).is_file():
        return errors + [
            f"onnx-io-signature.toml [runtime_feed].fixture missing: {rel}"
        ]
    return errors + check_feed_fixture(signature, _load_fixture(rel))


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
    rule_errors += check_signature_contract(spec)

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
