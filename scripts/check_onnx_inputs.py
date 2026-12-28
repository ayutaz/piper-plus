#!/usr/bin/env python3
"""Validate the input graph of a Piper-Plus ONNX model before distribution.

History
-------
- Issue #385 (v1.12.0 era): the tsukuyomi 6lang model was accidentally
    exported in voice-cloning mode and CLI runtimes did not yet know how
    to feed `speaker_embedding` / `speaker_embedding_mask`, so the model
    failed with `Required inputs missing`. The gate originally rejected
    those inputs outright.
- PR #320 / Issue #426: MB-iSTFT-VITS2 + Voice Cloning support made
    `speaker_embedding` / `speaker_embedding_mask` declared inputs of the
    v1.12 voice-cloning export (#579 later dropped the mask and `sid` from
    export_onnx.py; zero-shot exports declare `speaker_embedding` only). Mainline CLI runtimes (`src/python_run/piper_plus/voice.py`,
    `docker/python-inference/inference.py`, Rust, Go, C#) now feed zero
    embedding + mask=0 so the model falls back to `emb_g(sid)`
    (`src/python/piper_train/vits/models.py`). The two tensors are
    therefore normal optional inputs, not leakage.

Usage
-----
    # Validate a single .onnx
    python scripts/check_onnx_inputs.py path/to/model.onnx

    # Strict mode: require an exact input set (e.g. CI gate per release)
    python scripts/check_onnx_inputs.py --strict \
        --expected input,input_lengths,scales,lid,prosody_features,speaker_embedding,speaker_embedding_mask \
        model.onnx

    # Signature mode (Issue #1442): dtype, rank, dynamic axes and opset of
    # every input and output against docs/spec/onnx-io-signature.toml. The
    # model kind is found from the input / output names, or named with
    # --variant.
    python scripts/check_onnx_inputs.py --signature model.onnx
    python scripts/check_onnx_inputs.py --variant zero-shot-multilingual-prosody model.onnx

    # Signature mode also checks rules that do not depend on the kind: IR
    # version, operator domains, the operator allowlist, default-valued
    # inputs and precision ([graph] / [precision] of the spec). The streaming
    # encoder / decoder of export_onnx_streaming.py are kinds too:
    python scripts/check_onnx_inputs.py --variant streaming-encoder encoder.onnx

Exit codes
----------
    0 — model is fine for distribution
    1 — model has unexpected / unknown input(s)
    2 — bad invocation / file not found
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
SIGNATURE_SPEC = REPO_ROOT / "docs" / "spec" / "onnx-io-signature.toml"


# The set of inputs that mainline CLI runtimes know how to feed today.
# Anything outside this set means the model needs a special caller (and
# is therefore not safe to drop into a generic distribution slot).
# speaker_embedding / speaker_embedding_mask are listed here because PR #320
# declared them in the v1.12 voice-cloning export; runtimes feed zero+mask=0
# to route through emb_g(sid). The set equals the input tensors of
# docs/spec/onnx-io-signature.toml (tests compare them).
KNOWN_OPTIONAL_INPUTS = {
    "input",
    "input_lengths",
    "scales",
    "sid",  # multispeaker
    "lid",  # multilingual
    "prosody_features",  # OpenJTalk A1/A2/A3 features
    "speaker_embedding",  # PR #320 — zero+mask=0 fallback via emb_g(sid)
    "speaker_embedding_mask",
}

# Retained for the deprecated --allow-voice-cloning flag so existing CI
# invocations keep working. The flag is now a no-op (kept as a name only).
VOICE_CLONING_INPUTS = {
    "speaker_embedding",
    "speaker_embedding_mask",
}


def get_input_names(onnx_path: Path) -> list[str]:
    """Return the model's required input names (in graph order)."""
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise RuntimeError(
            "onnxruntime is required. Install with `uv pip install onnxruntime`."
        ) from e

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    return [inp.name for inp in session.get_inputs()]


def check(
    onnx_path: Path,
    *,
    allow_voice_cloning: bool,
    strict_expected: set[str] | None,
) -> tuple[bool, str]:
    """Return (ok, message).

    Output messages preserve graph order for the actual input list (so the
    user can correlate output with what export_onnx.py produced). Set-diff
    fields (extra/missing) are sorted because set ordering is undefined.
    """
    inputs = get_input_names(onnx_path)
    inputs_set = set(inputs)

    if strict_expected is not None:
        if inputs_set != strict_expected:
            extra = inputs_set - strict_expected
            missing = strict_expected - inputs_set
            return False, (
                f"Strict mismatch. Got: {inputs}. "
                f"Expected: {sorted(strict_expected)}. "
                f"Extra: {sorted(extra)}. Missing: {sorted(missing)}."
            )
        return True, f"OK (strict): {inputs}"

    # `allow_voice_cloning` is preserved for backward compatibility with CI
    # scripts that still pass --allow-voice-cloning; after PR #320 the flag
    # is a no-op because speaker_embedding / speaker_embedding_mask are
    # ordinary optional inputs.
    del allow_voice_cloning

    unknown = inputs_set - KNOWN_OPTIONAL_INPUTS
    if unknown:
        return False, (
            f"Unknown input name(s): {sorted(unknown)}. "
            f"Known: {sorted(KNOWN_OPTIONAL_INPUTS)}. "
            f"Update KNOWN_OPTIONAL_INPUTS in scripts/check_onnx_inputs.py "
            f"if the export now legitimately produces this input."
        )

    return True, f"OK: {inputs}"


# ---------------------------------------------------------------------------
# Signature mode (Issue #1442): docs/spec/onnx-io-signature.toml
# ---------------------------------------------------------------------------

# ONNX TensorProto element types the spec may name.
DTYPE_NAMES = {
    1: "float32",
    2: "uint8",
    3: "int8",
    5: "int16",
    6: "int32",
    7: "int64",
    9: "bool",
    10: "float16",
    11: "float64",
    16: "bfloat16",
}


def load_signature_spec(path: Path = SIGNATURE_SPEC) -> dict:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def _axis(dim) -> int | str:
    """A fixed axis as its size, a dynamic one (symbolic or unknown) as a str."""
    if dim.HasField("dim_value"):
        return dim.dim_value
    return dim.dim_param or "?"


DEFAULT_DOMAINS = ("", "ai.onnx")

# IR 4 stopped requiring every initializer to be a graph input; from then on
# a graph input with an initializer of the same name has a default value.
_IR_DEFAULTS = 4


def read_signature(onnx_path: Path) -> dict:
    """The opset, IR version, operators and declared inputs / outputs.

    Reads the graph proto only (no external data, no session), so a model
    that onnxruntime cannot load is still described. ``inputs`` holds every
    input a caller can feed: from IR 4 on, an input with an initializer of
    the same name too (listed again in ``defaults``); before IR 4 every
    weight was also listed as a graph input, and those are left out.
    """
    import onnx

    model = onnx.load(str(onnx_path), load_external_data=False)

    def tensors(values) -> dict[str, tuple[str, list]]:
        out = {}
        for value in values:
            tensor_type = value.type.tensor_type
            out[value.name] = (_dtype_name(tensor_type.elem_type), _shape(tensor_type))
        return out

    initializers = {init.name for init in model.graph.initializer}
    inputs = tensors(model.graph.input)
    if model.ir_version >= _IR_DEFAULTS:
        defaults = {name for name in inputs if name in initializers}
    else:
        inputs = {k: v for k, v in inputs.items() if k not in initializers}
        defaults = set()
    opset = next(
        (o.version for o in model.opset_import if o.domain in DEFAULT_DOMAINS),
        None,
    )
    return {
        "opset": opset,
        "ir_version": model.ir_version,
        "opset_domains": sorted({o.domain for o in model.opset_import}),
        "ops": _operators(model.graph),
        "initializer_dtypes": sorted(
            {_dtype_name(init.data_type) for init in model.graph.initializer}
        ),
        "inputs": inputs,
        "defaults": defaults,
        "outputs": tensors(model.graph.output),
    }


def _dtype_name(elem_type: int) -> str:
    return DTYPE_NAMES.get(elem_type, f"type{elem_type}")


def _shape(tensor_type) -> list | None:
    if not tensor_type.HasField("shape"):
        return None
    return [_axis(d) for d in tensor_type.shape.dim]


def _operators(graph) -> set[tuple[str, str]]:
    """``(domain, op_type)`` of every node, nodes in If / Loop / Scan bodies too."""
    import onnx

    found = set()
    for node in graph.node:
        found.add((node.domain, node.op_type))
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                found |= _operators(attr.g)
            for sub in attr.graphs:
                found |= _operators(sub)
    return found


def accepted_precision(spec: dict) -> tuple[set[str], set[str]]:
    """``(float I/O dtypes, float weight dtypes)`` of the spec's accepted
    [precision] forms."""
    forms = [f for f in spec["precision"]["forms"] if f["checker"] == "accept"]
    return {f["io"] for f in forms}, {w for f in forms for w in f["weights"]}


_FLOAT_DTYPES = {"float16", "bfloat16", "float32", "float64"}


def check_graph(actual: dict, spec: dict) -> list[str]:
    """Problems with the rules that do not depend on the kind: opset, IR
    version, operator domains, operator allowlist and precision."""
    graph = spec["graph"]
    precision = spec["precision"]
    problems = []
    if actual["opset"] != graph["opset"]:
        problems.append(f"opset {actual['opset']}, expected {graph['opset']}")
    if actual["ir_version"] > graph["ir_version_max"]:
        problems.append(
            f"IR version {actual['ir_version']}, at most {graph['ir_version_max']} "
            "(the highest IR version run through the runtimes)"
        )

    allowed_domains = set(graph["domains"])
    if allowed_domains & set(DEFAULT_DOMAINS):
        allowed_domains |= set(DEFAULT_DOMAINS)
    foreign = sorted(
        {d for d in actual["opset_domains"] if d not in allowed_domains}
        | {d for d, _ in actual["ops"] if d not in allowed_domains}
    )
    for domain in foreign:
        ops = sorted(op for d, op in actual["ops"] if d == domain)
        problems.append(
            f"operator domain {domain!r} (operators {ops}): only the default "
            "domain ai.onnx is allowed ([graph] domains)"
        )

    quantization = set(precision["quantization_ops"])
    allowed_ops = set(graph["ops"]) | set(graph["legacy_ops"])
    default_ops = {op for d, op in actual["ops"] if d in DEFAULT_DOMAINS}
    for op in sorted(default_ops & quantization):
        problems.append(
            f"precision: quantization operator {op}; no exporter or runtime "
            "supports quantised models ([precision] int8)"
        )
    unknown_ops = sorted(default_ops - allowed_ops - quantization)
    if unknown_ops:
        problems.append(
            f"operator(s) {unknown_ops} not in [graph] ops: an operator the "
            "runtimes have not run (add it only after it runs on every runtime)"
        )

    io_ok, weights_ok = accepted_precision(spec)
    for kind, tensors in (("input", actual["inputs"]), ("output", actual["outputs"])):
        for name, (dtype, _) in tensors.items():
            if dtype in _FLOAT_DTYPES and dtype not in io_ok:
                problems.append(
                    f"precision: {kind} {name} is {dtype}; graph I/O must be "
                    f"{' / '.join(sorted(io_ok))} ([precision]: an FP16 export "
                    "converts the weights only and keeps the I/O float32)"
                )
    allowed_weights = weights_ok | set(precision["other_initializer_dtypes"])
    for dtype in actual["initializer_dtypes"]:
        if dtype not in allowed_weights:
            problems.append(
                f"precision: {dtype} weights; [precision] accepts "
                f"{sorted(weights_ok)} weights"
            )
    return problems


def expected_signature(spec: dict, variant: dict, present: dict | None = None) -> dict:
    """``{"inputs": {name: (dtype, shape)}, "outputs": ...}`` of one kind.

    ``present`` (a read signature) adds the kind's optional inputs / outputs
    that the model declares; without it only the required ones are listed.
    """
    overrides = variant.get("overrides", {})

    def tensors(names) -> dict[str, tuple[str, list]]:
        out = {}
        for name in names:
            tensor = {**spec["tensors"][name], **overrides.get(name, {})}
            out[name] = (tensor["dtype"], list(tensor["shape"]))
        return out

    def names(kind: str) -> list[str]:
        required = list(variant[kind])
        if present is None:
            return required
        optional = variant.get(f"optional_{kind}", [])
        return required + [n for n in optional if n in present[kind]]

    return {
        "inputs": tensors(names("inputs")),
        "outputs": tensors(names("outputs")),
    }


def _name_sets_fit(actual: dict, variant: dict) -> bool:
    """The model's input / output names are the kind's required names plus
    some of its optional ones."""
    for kind in ("inputs", "outputs"):
        got = set(actual[kind])
        required = set(variant[kind])
        optional = set(variant.get(f"optional_{kind}", []))
        if not required <= got <= required | optional:
            return False
    return True


def _compare_tensors(kind: str, actual: dict, expected: dict) -> list[str]:
    problems = []
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing:
        problems.append(f"missing {kind}(s): {missing}")
    if extra:
        problems.append(f"unexpected {kind}(s): {extra}")
    for name in [n for n in expected if n in actual]:
        want_dtype, want_shape = expected[name]
        got_dtype, got_shape = actual[name]
        if got_dtype != want_dtype:
            problems.append(f"{kind} {name}: dtype {got_dtype}, expected {want_dtype}")
        if got_shape is None:
            problems.append(f"{kind} {name}: no shape declared, expected {want_shape}")
            continue
        if len(got_shape) != len(want_shape):
            problems.append(
                f"{kind} {name}: rank {len(got_shape)} {got_shape}, "
                f"expected rank {len(want_shape)} {want_shape}"
            )
            continue
        for index, (got, want) in enumerate(zip(got_shape, want_shape, strict=True)):
            if isinstance(want, str) and want.startswith("fixed:"):
                if not isinstance(got, int):
                    problems.append(
                        f"{kind} {name}: axis {index} is dynamic ({got}), "
                        f"expected fixed ({want.removeprefix('fixed:')})"
                    )
            elif isinstance(want, str) and isinstance(got, int):
                problems.append(
                    f"{kind} {name}: axis {index} is fixed at {got}, "
                    f"expected dynamic ({want})"
                )
            elif isinstance(want, int) and isinstance(got, str):
                problems.append(
                    f"{kind} {name}: axis {index} is dynamic ({got}), "
                    f"expected fixed {want}"
                )
            elif isinstance(want, int) and got != want:
                problems.append(
                    f"{kind} {name}: axis {index} is {got}, expected {want}"
                )
    return problems


def compare_signature(actual: dict, spec: dict, variant: dict) -> list[str]:
    """Every difference between a read signature and one spec kind, the
    kind-independent rules (check_graph) included."""
    expected = expected_signature(spec, variant, present=actual)
    problems = check_graph(actual, spec)
    problems += _compare_tensors("input", actual["inputs"], expected["inputs"])
    problems += _compare_tensors("output", actual["outputs"], expected["outputs"])
    # Some readers take outputs by position (C++ checks that index 1 is
    # `durations`; docker/python-inference and infer_onnx.py read index 0
    # as audio), so the order is part of the signature. Inputs are fed by
    # name everywhere, so their order is not.
    got_order = list(actual["outputs"])
    want_order = list(expected["outputs"])
    if set(got_order) == set(want_order) and got_order != want_order:
        problems.append(f"output order {got_order}, expected {want_order}")
    # Default-valued inputs (an initializer of the same name): onnxruntime
    # leaves them out of the session inputs the runtimes read.
    got_defaults = set(actual.get("defaults", ()))
    want_defaults = set(variant.get("default_inputs", []))
    for name in sorted(got_defaults - want_defaults):
        problems.append(
            f"input {name} has a default value (an initializer of the same "
            "name): runtimes that list the session inputs do not see it and "
            "the model runs on the default"
        )
    for name in sorted(want_defaults - got_defaults):
        problems.append(f"input {name} lost its default value: it is now required")
    # An optional output that must be declared exactly when one of the
    # listed inputs is (the streaming encoder's g).
    for output, inputs in variant.get("declared_iff_any", {}).items():
        has_output = output in actual["outputs"]
        has_input = any(name in actual["inputs"] for name in inputs)
        if has_output != has_input:
            problems.append(
                f"output {output} is {'declared' if has_output else 'missing'} "
                f"but the model {'has' if has_input else 'has none of'} {inputs}: "
                f"{output} is declared exactly when one of them is"
            )
    return problems


def check_signature(
    onnx_path: Path, *, variant: str | None = None, spec: dict | None = None
) -> tuple[bool, str]:
    """Return (ok, message) for one model against onnx-io-signature.toml.

    With ``variant`` the model must be that kind. Without it the kinds whose
    input and output name sets equal the model's are tried, and the model
    passes when one of them matches in full.
    """
    spec = spec if spec is not None else load_signature_spec()
    kinds = {v["name"]: v for v in spec["variants"]}
    actual = read_signature(onnx_path)

    if variant is not None:
        if variant not in kinds:
            raise ValueError(f"unknown model kind {variant!r}; known: {sorted(kinds)}")
        candidates = [kinds[variant]]
    else:
        candidates = [v for v in spec["variants"] if _name_sets_fit(actual, v)]
        if not candidates:
            return False, (
                "no model kind in docs/spec/onnx-io-signature.toml has inputs "
                f"{sorted(actual['inputs'])} and outputs {sorted(actual['outputs'])}. "
                "A new or removed input breaks every runtime that feeds by name; "
                "add the kind to the spec only together with the runtime feeds."
            )

    failures = []
    for candidate in candidates:
        problems = compare_signature(actual, spec, candidate)
        if not problems:
            return (
                True,
                f"OK (signature '{candidate['name']}'): {sorted(actual['inputs'])}",
            )
        failures.append(f"'{candidate['name']}': " + "; ".join(problems))
    return False, "Signature mismatch. " + " | ".join(failures)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "onnx_paths",
        nargs="+",
        type=Path,
        help="Path(s) to ONNX model file(s) to validate",
    )
    parser.add_argument(
        "--allow-voice-cloning",
        action="store_true",
        help="Deprecated since PR #320: speaker_embedding / speaker_embedding_mask "
        "are now ordinary optional inputs that mainline runtimes feed as "
        "zero+mask=0. Kept as a no-op for CI backward compatibility.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require the input set to exactly match --expected (no extras, no missing).",
    )
    parser.add_argument(
        "--expected",
        type=lambda s: {x.strip() for x in s.split(",") if x.strip()},
        default=None,
        help="Comma-separated expected input names (used with --strict). "
        "Example: input,input_lengths,scales,lid,prosody_features",
    )
    parser.add_argument(
        "--signature",
        action="store_true",
        help="Check dtype, rank, dynamic axes of every input and output, and "
        "the opset, IR version, operator domains and allowlist, default-valued "
        "inputs and precision, against docs/spec/onnx-io-signature.toml; the "
        "model kind is found from the input / output names (Issue #1442).",
    )
    parser.add_argument(
        "--variant",
        default=None,
        help="Model kind of docs/spec/onnx-io-signature.toml the model must "
        "be (implies --signature).",
    )
    parser.add_argument(
        "--spec",
        type=Path,
        default=SIGNATURE_SPEC,
        help="Signature spec to read (default: docs/spec/onnx-io-signature.toml).",
    )
    args = parser.parse_args()

    if args.strict and args.expected is None:
        parser.error("--strict requires --expected")

    any_failed = False
    for path in args.onnx_paths:
        if not path.exists():
            print(f"ERROR: {path} does not exist", file=sys.stderr)
            return 2
        signature_mode = bool(args.signature or args.variant)
        try:
            if signature_mode and not args.strict:
                # The signature names the exact input set of a kind, which
                # covers the name-only gate (whose known set is the TTS ABI
                # and would refuse the streaming graphs). The graph is
                # checked before onnxruntime loads it, so an unknown
                # operator is a FAIL line, not a load error; a model that
                # passes must still load.
                ok, msg = check_signature(
                    path, variant=args.variant, spec=load_signature_spec(args.spec)
                )
                if ok:
                    get_input_names(path)
            else:
                ok, msg = check(
                    path,
                    allow_voice_cloning=args.allow_voice_cloning,
                    strict_expected=args.expected if args.strict else None,
                )
                if ok and signature_mode:
                    ok, msg = check_signature(
                        path, variant=args.variant, spec=load_signature_spec(args.spec)
                    )
        except Exception as e:
            # InferenceSession can raise onnxruntime.capi exceptions for
            # corrupt/incompatible ONNX, plus IOError, ValueError, etc.
            # Treat any unexpected exception as a hard failure (Copilot review
            # on PR #395) — don't let it leak as a Python traceback to CI.
            print(f"ERROR: {path}: {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        prefix = "OK  " if ok else "FAIL"
        print(f"{prefix}  {path}: {msg}")
        if not ok:
            any_failed = True

    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
