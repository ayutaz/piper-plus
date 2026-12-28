#!/usr/bin/env python3
"""Judge the ONNX compatibility cells from the runtimes' dumps (#1442).

Every cell is model x runtime x check. ``docs/spec/onnx-compat-matrix.toml``
says what each cell should be (``checked`` by a producer, a known ``gap``, or
``n/a``); the dumps of ``scripts/onnx_parity_driver.py`` and the WASM runner
(``<dir>/report.json`` + one WAV per case of
``tests/fixtures/audio-corpus/parity/onnx_compat_cases.json``) and the
``--extra-results`` of other producers say what happened. The status:

    definition \\ result   pass   fail          insensitive   missing
    checked                pass   fail          fail          unverified (out of the PR's runtimes: unverified-pr-scope)
    gap                    fail   existing-gap  existing-gap  existing-gap-not-run
    n/a                    fail   fail          n/a           n/a

``fail`` and ``unverified`` exit 1, so a runtime that could not run is never
a pass. ``insensitive`` is a sensitivity control whose changed input did not
change the audio: that model cannot show the input missing.

How a result is made (pairs are judged by ``scripts/audio_parity.py``
``compare_pair`` with the model's threshold):

* fixed_ids / short / prosody / length / speaker: every case of the model and
  check, the runtime's WAV against the reference runtime's. The reference is
  the first of python, rust, csharp, go, cpp, wasm that matches another
  runtime; it passes when it matches one. A runtime whose cell of the check
  is a ``gap`` is neither the reference nor the runtime it matches: it is
  judged against the reference of the others, and its output decides no
  other runtime's cell.
* e2e: the phoneme sequence of the timing output must equal the reference's
  before the audio is judged. timing: the same sequence, and every start and
  end within one frame (hop_length / sample_rate).
* streaming / cache: the case against the same runtime's batch case
  (``same_runtime_as``) and against the reference runtime.
* load: every case of the model synthesized. A case that did not, and whose
  every other cell (its ``cells`` and the controls it is a side of) is a
  ``gap`` for that runtime, is not counted: the runtime loaded the model, and
  the gap cells already show the case it cannot run (the evidence names it).
* sensitivity:<input>: the control's two cases fail as a pair (sensitive).

    python scripts/onnx_compat_report.py --dumps d/python d/rust ... \\
        --producer runtime-parity-deep:compare --out onnx-compat-report.json --markdown report.md
    python scripts/onnx_compat_report.py check-matrix
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tomllib
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE = REPO_ROOT / "tests/fixtures/audio-corpus/parity/onnx_compat_cases.json"
MATRIX = REPO_ROOT / "docs/spec/onnx-compat-matrix.toml"
CONTRACT = REPO_ROOT / "docs/spec/audio-parity-contract.toml"
REPORT_SCHEMA = "onnx-compat-report/1"
RESULTS_SCHEMA = "onnx-compat-results/1"
SEED_NOTE = "noise_scale = noise_w = 0: no random draw"

EXPECTS = ("checked", "gap", "n/a")
RESULTS = ("pass", "fail", "insensitive", "missing")
FAILING_STATUSES = frozenset({"fail", "unverified"})
STATUSES = (
    "pass",
    "fail",
    "unverified",
    "unverified-pr-scope",
    "existing-gap",
    "existing-gap-not-run",
    "n/a",
    "elsewhere",
)
REFERENCE_ORDER = ("python", "rust", "csharp", "go", "cpp", "wasm")
CROSS_CHECKS = ("fixed_ids", "short", "prosody", "length", "speaker")
TWIN_CHECKS = ("streaming", "cache")
PUBLIC_MODEL_PREFIX = "public/"
# A graph ABI the six runtimes do not load (streaming encoder / decoder):
# "abi/<abi>" names an `abi` of docs/spec/onnx-io-signature.toml.
ABI_MODEL_PREFIX = "abi/"
SIGNATURE = REPO_ROOT / "docs/spec/onnx-io-signature.toml"
MARKS = {
    "pass": "pass",
    "fail": "FAIL",
    "unverified": "unverified",
    "unverified-pr-scope": "unverified (PR scope)",
    "existing-gap": "gap",
    "existing-gap-not-run": "gap (not run)",
    "n/a": "n/a",
    "elsewhere": "elsewhere",
}


def _load_sibling(name: str):
    """A script next to this one, by path (scripts/ is not a package)."""
    path = Path(__file__).resolve().with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_onnx_compat_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


audio_parity = _load_sibling("audio_parity")
driver = _load_sibling("onnx_parity_driver")


class InputError(ValueError):
    """A matrix, fixture, dump or results file that cannot be used (exit 2)."""


# --------------------------------------------------------------------------
# The status table
# --------------------------------------------------------------------------


def cell_status(expect: str, result: str, in_scope: bool = True) -> str:
    """The status of a cell from its definition and its result (module doc)."""
    if expect not in EXPECTS:
        raise ValueError(f"unknown definition {expect!r}")
    if result not in RESULTS:
        raise ValueError(f"unknown result {result!r}")
    if expect == "checked":
        if result == "pass":
            return "pass"
        if result == "missing":
            return "unverified" if in_scope else "unverified-pr-scope"
        return "fail"
    if expect == "gap":
        if result == "pass":
            return "fail"
        if result == "missing":
            return "existing-gap-not-run"
        return "existing-gap"
    if result in ("insensitive", "missing"):
        return "n/a"
    return "fail"


def _reason(
    expect: str, result: str, status: str, definition: dict, detail: str
) -> str:
    if expect == "gap" and result == "pass":
        return (
            "unexpected pass: the gap is closed; remove the gap row and lower max_gaps "
            f"in docs/spec/onnx-compat-matrix.toml ({detail})"
        )
    if expect == "n/a" and result in ("pass", "fail"):
        return f"defined n/a ({definition.get('reason')}) but a result exists: {detail}"
    if expect == "checked" and result == "insensitive":
        return f"the control did not change the audio, so this model cannot show the input missing: {detail}"
    if status in ("existing-gap", "existing-gap-not-run", "n/a"):
        return definition.get("reason") or detail
    return detail


# --------------------------------------------------------------------------
# The matrix
# --------------------------------------------------------------------------


def contract_runtimes(contract: dict) -> list[str]:
    """The runtime ids of audio-parity-contract.toml [runtimes], in order."""
    return list(contract.get("runtimes", {}))


def _load_toml(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise InputError(f"{path}: {error}") from error


def expand_matrix(data: dict, runtimes: list[str]) -> tuple[dict, list[str]]:
    """``{(model, runtime, check): row}`` and the structural errors.

    ``runtimes = ["*"]`` is every runtime; a model-level check (``signature``)
    has the runtime ``meta.model_level_runtime`` ("-").
    """
    meta = data.get("meta", {})
    checks = set(meta.get("checks", []))
    model_level = meta.get("model_level_runtime", "-")
    cells: dict[tuple[str, str, str], dict] = {}
    errors: list[str] = []
    if not isinstance(data.get("max_gaps"), int) or data["max_gaps"] < 0:
        errors.append("max_gaps must be an integer >= 0")
    for index, row in enumerate(data.get("cells", [])):
        where = f"cells[{index}] ({row.get('model')}, {row.get('check')})"
        expect = row.get("expect")
        if expect not in EXPECTS:
            errors.append(f"{where}: expect must be one of {EXPECTS}, got {expect!r}")
            continue
        check = row.get("check")
        if check not in checks:
            errors.append(f"{where}: unknown check {check!r} (meta.checks)")
            continue
        if not row.get("model"):
            errors.append(f"{where}: no model")
            continue
        if expect in ("gap", "n/a") and not row.get("reason"):
            errors.append(f"{where}: {expect} needs a reason")
        if expect == "gap" and not row.get("gap_ref"):
            errors.append(
                f"{where}: gap needs gap_ref (feature-matrix key or known_divergences id)"
            )
        if expect in ("checked", "gap") and not row.get("producer"):
            errors.append(f"{where}: {expect} needs a producer")
        listed = row.get("runtimes", ["*"])
        if listed == [model_level]:
            targets = [model_level]
        elif listed == ["*"]:
            targets = list(runtimes)
        else:
            targets = list(listed)
            unknown = [r for r in targets if r not in runtimes]
            if unknown:
                errors.append(f"{where}: unknown runtime(s) {unknown}")
                continue
        for runtime in targets:
            key = (row["model"], runtime, check)
            if key in cells:
                errors.append(f"{where}: duplicate cell {key}")
                continue
            cells[key] = row
    return cells, errors


def fixture_cells(fixture: dict, runtimes: list[str]) -> set[tuple[str, str, str]]:
    """The cells the fixture's cases and controls give results for."""
    out = set()
    for case in fixture["cases"]:
        for check in case["cells"]:
            out |= {(case["model"], runtime, check) for runtime in runtimes}
    for control in fixture.get("controls", []):
        out |= {(control["model"], runtime, control["check"]) for runtime in runtimes}
    return out


def check_matrix(
    matrix_path: Path = MATRIX,
    fixture_path: Path = FIXTURE,
    runtimes: list[str] | None = None,
    contract_path: Path = CONTRACT,
    signature_path: Path = SIGNATURE,
) -> list[str]:
    """The static gate: structure, holes, control/definition agreement, ratchet."""
    data = _load_toml(Path(matrix_path))
    fixture = json.loads(Path(fixture_path).read_text(encoding="utf-8"))
    if runtimes is None:
        runtimes = contract_runtimes(_load_toml(Path(contract_path)))
    cells, errors = expand_matrix(data, runtimes)
    for key in sorted(fixture_cells(fixture, runtimes) - set(cells)):
        errors.append(
            f"no definition for the cell {key} that the fixture gives a result for"
        )
    models = set(fixture["models"])
    abis = {
        v["abi"]
        for v in _load_toml(Path(signature_path)).get("variants", [])
        if v.get("abi")
    }
    for model in sorted({key[0] for key in cells}):
        if model.startswith(ABI_MODEL_PREFIX):
            if model[len(ABI_MODEL_PREFIX) :] not in abis:
                errors.append(
                    f"model {model!r} names no abi of {Path(signature_path).name} "
                    f"(known: {sorted(abis)})"
                )
        elif model not in models and not model.startswith(PUBLIC_MODEL_PREFIX):
            errors.append(
                f"model {model!r} is neither in the fixture nor public/* nor abi/*"
            )
    for control in fixture.get("controls", []):
        for runtime in runtimes:
            row = cells.get((control["model"], runtime, control["check"]))
            if row is None:
                continue
            if control["expect"] == "identical" and row["expect"] != "n/a":
                errors.append(
                    f"{control['key']}: the model ignores {control['input']} (expect identical), "
                    f"so the cell ({control['model']}, {runtime}, {control['check']}) must be n/a"
                )
            if control["expect"] == "differs" and row["expect"] == "n/a":
                errors.append(
                    f"{control['key']}: expect differs, but ({control['model']}, {runtime}, "
                    f"{control['check']}) is n/a"
                )
    gaps = sum(1 for row in cells.values() if row["expect"] == "gap")
    limit = data.get("max_gaps")
    if isinstance(limit, int) and gaps != limit:
        if gaps > limit:
            errors.append(
                f"{gaps} gap cells, max_gaps is {limit}: a new gap; fix it or raise max_gaps with the reason"
            )
        else:
            errors.append(
                f"{gaps} gap cells, max_gaps is {limit}: lower max_gaps to {gaps}"
            )
    return errors


# --------------------------------------------------------------------------
# Results from the dumps
# --------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _timing_rows(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):  # one result per sentence
        rows = []
        for item in data:
            rows.extend(item.get("phonemes", []))
        return rows
    return data.get("phonemes", [])


class Judge:
    """Compares the dumps once and answers per (model, runtime, check)."""

    def __init__(
        self,
        fixture: dict,
        contract: dict,
        dumps: dict[str, tuple[Path, dict]],
        definitions: dict[tuple[str, str, str], dict] | None = None,
    ):
        self.fixture = fixture
        self.contract = contract
        self.dumps = dumps  # runtime -> (directory, report)
        # (model, runtime, check) -> matrix row (expand_matrix)
        self.definitions = definitions or {}
        self.cases = {case["key"]: case for case in fixture["cases"]}
        self.entries = {
            runtime: {entry["key"]: entry for entry in report["cases"]}
            for runtime, (_, report) in dumps.items()
        }
        self.pairs: list[dict] = []
        self.controls: list[dict] = []
        self._pair_cache: dict[tuple[str, str, str, str], object] = {}
        self._snapshots: dict[tuple[str, str], object] = {}

    # -- primitives ------------------------------------------------------

    def entry(self, runtime: str, key: str) -> dict | None:
        return self.entries.get(runtime, {}).get(key)

    def ok(self, runtime: str, key: str) -> bool:
        entry = self.entry(runtime, key)
        return entry is not None and entry["status"] == "ok"

    def _snapshot(self, runtime: str, key: str):
        cache_key = (runtime, key)
        if cache_key not in self._snapshots:
            directory = self.dumps[runtime][0]
            self._snapshots[cache_key] = audio_parity.snapshot(
                runtime, directory / self.entry(runtime, key)["wav"]
            )
        return self._snapshots[cache_key]

    def pair(self, key_a: str, runtime_a: str, key_b: str, runtime_b: str, kind: str):
        if key_a == key_b and runtime_b < runtime_a:
            # One record per pair of runtimes, whichever side asked first.
            runtime_a, runtime_b = runtime_b, runtime_a
        cache_key = (key_a, runtime_a, key_b, runtime_b)
        if cache_key in self._pair_cache:
            return self._pair_cache[cache_key]
        model = self.cases[key_a]["model"]
        result = audio_parity.compare_pair(
            self._snapshot(runtime_a, key_a),
            self._snapshot(runtime_b, key_b),
            self.contract,
            model,
        )
        record = {
            "case": key_a if key_a == key_b else f"{key_a} vs {key_b}",
            "a": runtime_a,
            "b": runtime_b,
            "kind": kind,
            **{
                k: result.metrics[k]
                for k in (
                    "passed",
                    "frames",
                    "sha256_equal",
                    "identical",
                    "snr_db",
                    "peak_rms_diff",
                    "snr_min_db",
                )
            },
        }
        self.pairs.append(record)
        self._pair_cache[cache_key] = result
        return result

    def timing(self, runtime: str, key: str) -> list[dict] | None:
        entry = self.entry(runtime, key)
        if entry is None or not entry.get("timing"):
            return None
        return _timing_rows(self.dumps[runtime][0] / entry["timing"])

    # -- per-case agreement ---------------------------------------------

    def _phonemes_equal(self, a: str, b: str, key: str) -> tuple[bool, str]:
        ta, tb = self.timing(a, key), self.timing(b, key)
        if ta is None or tb is None:
            return False, f"{key}: no timing output from {a if ta is None else b}"
        pa = [row["phoneme"] for row in ta]
        pb = [row["phoneme"] for row in tb]
        if pa == pb:
            return True, ""
        index = next(
            (i for i, (x, y) in enumerate(zip(pa, pb, strict=False)) if x != y),
            min(len(pa), len(pb)),
        )
        return False, (
            f"{key}: phoneme sequence of {a} differs from {b} at {index} "
            f"({pa[index : index + 3]} vs {pb[index : index + 3]}; {len(pa)} vs {len(pb)} phonemes)"
        )

    def _timing_close(self, a: str, b: str, key: str) -> tuple[bool, str]:
        same, why = self._phonemes_equal(a, b, key)
        if not same:
            return False, why
        model = self.fixture["models"][self.cases[key]["model"]]
        frame_ms = model["hop_length"] / model["sample_rate"] * 1000.0
        worst = 0.0
        for ra, rb in zip(self.timing(a, key), self.timing(b, key), strict=True):
            worst = max(
                worst,
                abs(ra["start_ms"] - rb["start_ms"]),
                abs(ra["end_ms"] - rb["end_ms"]),
            )
        if worst <= frame_ms + 1e-9:
            return (
                True,
                f"{key}: {a} vs {b} timing within {worst:.2f} ms (one frame {frame_ms:.2f} ms)",
            )
        return (
            False,
            f"{key}: {a} vs {b} timing differs by {worst:.2f} ms (> one frame {frame_ms:.2f} ms)",
        )

    def agree(self, check: str, key: str, a: str, b: str) -> tuple[bool, str]:
        """Do runtimes ``a`` and ``b`` agree on case ``key`` for ``check``?"""
        if check == "timing":
            return self._timing_close(a, b, key)
        if check == "e2e":
            same, why = self._phonemes_equal(a, b, key)
            if not same:
                return False, why
        result = self.pair(key, a, key, b, "cross_runtime")
        snr = result.metrics["snr_db"]
        frames = list(result.metrics["frames"])
        if b < a:  # pair() keeps the pair sorted; name the frames as "a vs b"
            frames.reverse()
        text = (
            "identical"
            if result.metrics["identical"]
            else (f"SNR {snr:.2f} dB" if snr is not None else f"frames {frames}")
        )
        return result.passed, f"{key}: {a} vs {b} {text}"

    def is_gap(self, check: str, key: str, runtime: str) -> bool:
        """Is the cell of ``check`` for ``runtime`` on the case's model a gap?"""
        row = self.definitions.get((self.cases[key]["model"], runtime, check))
        return (row or {}).get("expect") == "gap"

    def reference(self, check: str, key: str, present: list[str]) -> str:
        """The first runtime (python first) that agrees with another one.

        ``present`` holds the runtimes that may be the reference: the caller
        leaves out the ones whose cell is a gap."""
        ordered = [r for r in REFERENCE_ORDER if r in present] + [
            r for r in present if r not in REFERENCE_ORDER
        ]
        for candidate in ordered:
            if any(
                self.agree(check, key, candidate, other)[0]
                for other in ordered
                if other != candidate
            ):
                return candidate
        return ordered[0]

    def cross_result(self, check: str, key: str, runtime: str) -> tuple[str, str]:
        if not self.ok(runtime, key):
            entry = self.entry(runtime, key)
            why = (
                "not in the dump"
                if entry is None
                else f"{entry['status']}: {entry.get('reason')}"
            )
            return "fail", f"{key}: {why}"
        # A gap runtime is not a peer: it neither becomes the reference nor
        # lets the reference pass (Runtime Parity Deep run 52267632228: the
        # Python e2e cell, a gap, agreed with C++ and became the reference).
        # When every other runtime is a gap, they are the only peers.
        present = sorted(r for r in self.dumps if self.ok(r, key))
        checked = [r for r in present if r == runtime or not self.is_gap(check, key, r)]
        if len(checked) > 1:
            present = checked
        if len(present) < 2:
            return "missing", f"{key}: no other runtime to compare with"
        if self.is_gap(check, key, runtime):
            peers = [r for r in present if r != runtime]
            ref = self.reference(check, key, peers) if len(peers) > 1 else peers[0]
            agreed, why = self.agree(check, key, runtime, ref)
            return ("pass" if agreed else "fail"), why
        ref = self.reference(check, key, present)
        if runtime == ref:
            for other in present:
                if other != ref:
                    agreed, why = self.agree(check, key, ref, other)
                    if agreed:
                        return "pass", f"{why} (reference)"
            return "fail", f"{key}: {runtime} matches no other runtime"
        agreed, why = self.agree(check, key, runtime, ref)
        return ("pass" if agreed else "fail"), why

    # -- per-cell results ------------------------------------------------

    def result(self, model: str, runtime: str, check: str) -> tuple[str, list[str]]:
        if runtime not in self.dumps:
            return "missing", [f"no dump from {runtime}"]
        if check == "load":
            return self._load_result(model, runtime)
        if check.startswith("sensitivity:"):
            return self._control_result(model, runtime, check)
        keys = [
            c["key"]
            for c in self.fixture["cases"]
            if c["model"] == model and check in c["cells"]
        ]
        results, evidence = [], []
        for key in keys:
            if check in TWIN_CHECKS:
                outcome, why = self._twin_result(key, runtime)
            else:
                outcome, why = self.cross_result(check, key, runtime)
            results.append(outcome)
            evidence.append(why)
        if "fail" in results:
            return "fail", evidence
        if "missing" in results or not results:
            return "missing", evidence
        return "pass", evidence

    def _gap_only(self, key: str, runtime: str) -> bool:
        """Is every cell of case ``key`` but load a gap for ``runtime``?"""
        case = self.cases[key]
        checks = set(case["cells"]) | {
            control["check"]
            for control in self.fixture.get("controls", [])
            if key in (control["a"], control["b"])
        }
        checks.discard("load")
        return bool(checks) and all(
            (self.definitions.get((case["model"], runtime, check)) or {}).get("expect")
            == "gap"
            for check in checks
        )

    def _load_result(self, model: str, runtime: str) -> tuple[str, list[str]]:
        keys = [c["key"] for c in self.fixture["cases"] if c["model"] == model]
        # A gap-only case that did synthesize still counts; only the ones the
        # runtime could not run are left out.
        excluded = [
            k for k in keys if not self.ok(runtime, k) and self._gap_only(k, runtime)
        ]
        counted = [k for k in keys if k not in excluded]
        evidence = []
        if excluded:
            evidence.append(
                f"not counted ({runtime}: every cell of the case is a gap): "
                + ", ".join(excluded)
            )
        if not counted:
            return "missing", [*evidence, "no case of the model to count"]
        bad = [k for k in counted if not self.ok(runtime, k)]
        if bad:
            return "fail", [f"not synthesized: {', '.join(bad)}", *evidence]
        return "pass", [f"{len(counted)} case(s) synthesized", *evidence]

    def _twin_result(self, key: str, runtime: str) -> tuple[str, str]:
        twin = self.cases[key]["compare"]["same_runtime_as"]
        if not self.ok(runtime, key) or not self.ok(runtime, twin):
            bad = key if not self.ok(runtime, key) else twin
            entry = self.entry(runtime, bad)
            return "fail", f"{bad}: " + (
                "not in the dump"
                if entry is None
                else f"{entry['status']}: {entry.get('reason')}"
            )
        result = self.pair(key, runtime, twin, runtime, "same_runtime")
        if not result.passed:
            snr = result.metrics["snr_db"]
            return (
                "fail",
                f"{key} vs {twin} in {runtime}: frames {result.metrics['frames']}, SNR {snr}",
            )
        outcome, why = self.cross_result("fixed_ids", key, runtime)
        if outcome != "pass":
            return outcome, why
        return "pass", f"{key} matches {twin} in {runtime}; {why}"

    def _control_result(
        self, model: str, runtime: str, check: str
    ) -> tuple[str, list[str]]:
        controls = [
            c
            for c in self.fixture.get("controls", [])
            if c["model"] == model and c["check"] == check
        ]
        results, evidence = [], []
        for control in controls:
            a, b = control["a"], control["b"]
            if not (self.ok(runtime, a) and self.ok(runtime, b)):
                results.append("fail")
                evidence.append(f"{control['key']}: {a} or {b} not synthesized")
                continue
            pair = self.pair(a, runtime, b, runtime, "control")
            outcome = audio_parity.evaluate_control(pair)
            snr = pair.metrics["snr_db"]
            self.controls.append(
                {
                    "key": control["key"],
                    "runtime": runtime,
                    "input": control["input"],
                    "expect": control["expect"],
                    "outcome": outcome,
                    "snr_db": snr,
                    "identical": pair.metrics["identical"],
                    "frames": pair.metrics["frames"],
                }
            )
            measured = (
                "identical"
                if pair.metrics["identical"]
                else f"SNR {snr} dB, frames {pair.metrics['frames']}"
            )
            results.append("pass" if outcome == "sensitive" else "insensitive")
            evidence.append(f"{control['key']}: {outcome} ({measured})")
        if "fail" in results:
            return "fail", evidence
        if "insensitive" in results:
            return "insensitive", evidence
        if not results:
            return "missing", evidence
        return "pass", evidence


# --------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------


def _load_extra(path: Path, producer: str) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise InputError(f"{path}: {error}") from error
    if data.get("schema") != RESULTS_SCHEMA:
        raise InputError(
            f"{path}: schema {data.get('schema')!r}, expected {RESULTS_SCHEMA!r}"
        )
    if data.get("producer") != producer:
        raise InputError(
            f"{path}: producer {data.get('producer')!r}, expected {producer!r}"
        )
    for item in data.get("results", []):
        if item.get("result") not in ("pass", "fail", "insensitive"):
            raise InputError(
                f"{path}: result {item.get('result')!r} for {item.get('model')}/{item.get('runtime')}/{item.get('check')}"
            )
    return data


def build_report(args: argparse.Namespace) -> dict:
    contract = audio_parity.load_contract(args.contract)
    runtimes = contract_runtimes(contract)
    fixture_text = args.cases.read_bytes()
    fixture = json.loads(fixture_text.decode("utf-8"))
    fixture_sha = hashlib.sha256(fixture_text).hexdigest()
    matrix = _load_toml(args.matrix)
    cells, errors = expand_matrix(matrix, runtimes)
    if errors:
        raise InputError("matrix: " + "; ".join(errors))
    model_level = matrix.get("meta", {}).get("model_level_runtime", "-")

    expected = list(runtimes)
    if args.runtimes is not None:
        expected = json.loads(args.runtimes)
        unknown = [r for r in expected if r not in runtimes]
        if unknown or not expected:
            raise InputError(f"--runtimes: unknown or empty {expected}")

    dumps: dict[str, tuple[Path, dict]] = {}
    for directory in args.dumps:
        try:
            report = driver.load_dump(directory, fixture, fixture_sha)
        except (driver.DumpError, OSError) as error:
            raise InputError(str(error)) from error
        if report["runtime"] in dumps:
            raise InputError(
                f"two dumps from {report['runtime']}: {dumps[report['runtime']][0]} and {directory}"
            )
        dumps[report["runtime"]] = (directory, report)

    extras = [_load_extra(path, args.producer) for path in args.extra_results]
    judge = Judge(fixture, contract, dumps, cells)
    results: dict[tuple[str, str, str], tuple[str, list[str]]] = {}
    for key in sorted(fixture_cells(fixture, runtimes)):
        model, runtime, check = key
        if runtime not in dumps:
            continue
        results[key] = judge.result(model, runtime, check)
    ran = set(dumps)
    known_gaps: dict[tuple[str, str, str], dict] = {}
    for extra in extras:
        ran |= set(extra.get("runtimes_ran", []))
        for item in extra["results"]:
            key = (item["model"], item["runtime"], item["check"])
            if key in results:
                raise InputError(f"two results for {key}")
            results[key] = (item["result"], [item.get("detail") or ""])
            if item.get("known_gap"):
                known_gaps[key] = item["known_gap"]

    out_cells, unknown = [], []
    for key, value in sorted(results.items()):
        if key not in cells:
            unknown.append(
                {
                    "model": key[0],
                    "runtime": key[1],
                    "check": key[2],
                    "result": value[0],
                    "evidence": value[1],
                }
            )
    for (model, runtime, check), row in sorted(cells.items()):
        known_gap_cell, gap_ref = None, None
        if row.get("producer") and row["producer"] != args.producer:
            status, result, evidence = (
                "elsewhere",
                "missing",
                [f"judged by {row['producer']}"],
            )
            reason = f"judged by {row['producer']}"
        else:
            result, evidence = results.get((model, runtime, check), ("missing", []))
            if result == "missing" and runtime != model_level and runtime not in ran:
                evidence = [*evidence, f"{runtime} did not run"]
            in_scope = runtime == model_level or runtime in expected
            status = cell_status(row["expect"], result, in_scope=in_scope)
            reason = _reason(
                row["expect"], result, status, row, "; ".join(e for e in evidence if e)
            )
            known = known_gaps.get((model, runtime, check))
            if known and row["expect"] == "checked":
                # A released version's known difference, named by the producer
                # from [[released_known_gaps]] of audio-parity-contract.toml.
                known_gap_cell = known
                if result in ("fail", "insensitive"):
                    status, reason = "existing-gap", known.get("reason") or reason
                    gap_ref = f"released_known_gaps:{known.get('id')}"
                elif result == "pass":
                    status = "fail"
                    reason = (
                        f"known gap {known.get('id')} passes now: remove it from "
                        "[[released_known_gaps]] in docs/spec/audio-parity-contract.toml"
                    )
        out_cells.append(
            {
                "model": model,
                "runtime": runtime,
                "check": check,
                "expect": row["expect"],
                "result": result,
                "status": status,
                "reason": reason,
                "gap_ref": gap_ref if known_gap_cell else row.get("gap_ref"),
                "known_gap": known_gap_cell,
                "note": row.get("note"),
                "evidence": evidence,
            }
        )

    summary = dict.fromkeys(STATUSES, 0)
    for cell in out_cells:
        summary[cell["status"]] += 1
    failing = any(cell["status"] in FAILING_STATUSES for cell in out_cells) or bool(
        unknown
    )

    models = {
        key: {"path": model["model"], "sha256": model["model_sha256"], "revision": None}
        for key, model in fixture["models"].items()
    }
    for extra in extras:
        for key, info in extra.get("models", {}).items():
            models[key] = {
                "path": info.get("path"),
                "sha256": info.get("sha256"),
                "revision": info.get("revision"),
            }
    not_run = [
        {"runtime": runtime, "reason": "no dump directory"}
        for runtime in runtimes
        if runtime in expected and runtime not in ran
    ]
    return {
        "schema": REPORT_SCHEMA,
        "producer": args.producer,
        "commit": args.commit or os.environ.get("GITHUB_SHA"),
        "event": args.event or os.environ.get("GITHUB_EVENT_NAME"),
        "rerun": args.rerun,
        "fixture": _display(args.cases),
        "fixture_sha256": fixture_sha,
        "matrix_sha256": _sha256(args.matrix),
        "contract_sha256": _sha256(args.contract),
        "seed": None,
        "seed_note": SEED_NOTE,
        "quality_approval": False,
        "runtimes": {
            runtime: {
                "runtime_version": dumps[runtime][1]["runtime_version"]
                if runtime in dumps
                else None,
                "ort_version": dumps[runtime][1]["ort_version"]
                if runtime in dumps
                else None,
                "provider": dumps[runtime][1]["provider"] if runtime in dumps else None,
                "dumped": runtime in dumps,
                "ran": runtime in ran,
                "expected": runtime in expected,
            }
            for runtime in runtimes
        },
        "models": models,
        "pairs": judge.pairs,
        "controls": judge.controls,
        "cells": out_cells,
        "not_run": not_run,
        "unknown_cells": unknown,
        "summary": summary,
        "exit_code": 1 if failing else 0,
    }


def _display(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def render_markdown(
    report: dict, runtimes: list[str], checks: list[str] | None = None
) -> str:
    lines = [
        f"## ONNX compatibility ({report['producer']})",
        "",
        "Generated audio is not a quality approval (`quality_approval: false`). "
        f"Commit `{report['commit']}`, fixture `{report['fixture_sha256'][:12]}`, noise 0 (no seed).",
        "",
        "Summary: "
        + ", ".join(f"{MARKS[k]} {v}" for k, v in report["summary"].items() if v),
        "",
    ]
    grid: dict[tuple[str, str], dict[str, str]] = {}
    model_level: list[dict] = []
    for cell in report["cells"]:
        if cell["runtime"] not in runtimes:
            model_level.append(cell)
            continue
        grid.setdefault((cell["model"], cell["check"]), {})[cell["runtime"]] = MARKS[
            cell["status"]
        ]
    order = {check: index for index, check in enumerate(checks or [])}
    elsewhere = 0
    lines.append("| model | check | " + " | ".join(runtimes) + " |")
    lines.append("|---|---|" + "---|" * len(runtimes))
    for (model, check), row in sorted(
        grid.items(),
        key=lambda item: (item[0][0], order.get(item[0][1], len(order)), item[0][1]),
    ):
        if all(mark == MARKS["elsewhere"] for mark in row.values()):
            elsewhere += len(row)
            continue
        lines.append(
            f"| `{model}` | {check} | "
            + " | ".join(row.get(r, "") for r in runtimes)
            + " |"
        )
    if elsewhere:
        lines += ["", f"{elsewhere} cell(s) are judged by other producers (not shown)."]
    model_level = [c for c in model_level if c["status"] != "elsewhere"]
    if model_level:
        lines += ["", "| model | check | status |", "|---|---|---|"]
        lines += [
            f"| `{c['model']}` | {c['check']} | {MARKS[c['status']]} |"
            for c in model_level
        ]
    bad = [c for c in report["cells"] if c["status"] in FAILING_STATUSES]
    if bad:
        lines += [
            "",
            "### Failing cells",
            "",
            "| model | runtime | check | status | reason |",
            "|---|---|---|---|---|",
        ]
        for cell in bad:
            reason = (cell["reason"] or "").replace("|", "\\|")
            lines.append(
                f"| `{cell['model']}` | {cell['runtime']} | {cell['check']} | {MARKS[cell['status']]} | {reason} |"
            )
    if report["unknown_cells"]:
        lines += [
            "",
            "### Results without a definition in docs/spec/onnx-compat-matrix.toml",
            "",
        ]
        lines += [
            f"- `{c['model']}` {c['runtime']} {c['check']}: {c['result']}"
            for c in report["unknown_cells"]
        ]
    if report["not_run"]:
        lines += ["", "### Runtimes that did not run", ""]
        lines += [
            f"- {item['runtime']}: {item['reason']}" for item in report["not_run"]
        ]
    if report.get("rerun"):
        lines += ["", f"Re-run: `{report['rerun']}`"]
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dumps", nargs="*", type=Path, default=[])
    parser.add_argument("--producer", required=True)
    parser.add_argument("--cases", type=Path, default=FIXTURE)
    parser.add_argument("--matrix", type=Path, default=MATRIX)
    parser.add_argument("--contract", type=Path, default=CONTRACT)
    parser.add_argument("--extra-results", nargs="*", type=Path, default=[])
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--require-all",
        action="store_true",
        help="every runtime must have run (default)",
    )
    scope.add_argument(
        "--runtimes",
        help="JSON list of the runtimes this run was meant to cover (a PR)",
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--commit")
    parser.add_argument("--event")
    parser.add_argument("--rerun")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "check-matrix":
        parser = argparse.ArgumentParser(prog="onnx_compat_report.py check-matrix")
        parser.add_argument("--matrix", type=Path, default=MATRIX)
        parser.add_argument("--cases", type=Path, default=FIXTURE)
        parser.add_argument("--contract", type=Path, default=CONTRACT)
        args = parser.parse_args(argv[1:])
        try:
            errors = check_matrix(args.matrix, args.cases, contract_path=args.contract)
        except InputError as error:
            print(error, file=sys.stderr)
            return 2
        for error in errors:
            print(f"{_display(args.matrix)}: {error}", file=sys.stderr)
        if not errors:
            print(f"{_display(args.matrix)}: consistent")
        return 1 if errors else 0
    args = build_parser().parse_args(argv)
    try:
        report = build_report(args)
    except (InputError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    runtimes = list(report["runtimes"])
    checks = _load_toml(args.matrix).get("meta", {}).get("checks", [])
    markdown = render_markdown(report, runtimes, checks)
    print(markdown)
    if args.out:
        args.out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    if args.markdown:
        args.markdown.write_text(markdown, encoding="utf-8")
    return report["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
