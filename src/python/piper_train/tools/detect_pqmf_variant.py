"""Tell which PQMF filter bank a checkpoint or ONNX model carries (issue #1444).

The MB-iSTFT PQMF bank was fixed in 2026-08 (see the ``PQMF`` docstring in
``piper_train/vits/mb_istft.py``). The buffer shapes did not change, so a
checkpoint trained before the fix restores its legacy coefficients through
``state_dict`` and every export of it keeps them. Neither the checkpoint nor
``config.json`` records which bank a model has; this tool reads the
coefficients themselves and reports one of:

``legacy``
    The pre-2026-08 bank (``legacy_pqmf_coefficients``).
``canonical``
    The current bank (``PQMF()``).
``unknown``
    PQMF-shaped tensors are present but do not match either bank, match
    different banks, or are incomplete. ``reasons`` says which.
``absent``
    No PQMF-shaped tensor at all (for example a HiFi-GAN model).

The tool only reports. It never rewrites a model: swapping a trained
decoder's synthesis filter for the canonical one makes it worse, because the
decoder was trained against the legacy bank (issue #1444).

Recorded bank
-------------
A model saved or exported since the explicit switch (``piper_train
--pqmf-bank canonical``, ``piper_train.tools.train_decoder_only``) also
records its bank: ``checkpoint["pqmf_bank"]`` and the ONNX metadata entry
``piper_plus.pqmf_bank`` (JSON) hold ``{"schema", "bank", "switched_from",
"source_global_step"}``. Each result carries it as ``recorded`` (``null`` when
the model has none), so a model moved from the legacy bank
(``switched_from: "legacy"``) is told apart from one trained on the canonical
bank from the start (``switched_from: null``). The verdict still comes from
the coefficients; a record that names another bank than the coefficients makes
the result ``unknown``.

What is compared
----------------
Checkpoint
    Every ``<prefix>{analysis,synthesis,updown}_filter`` group in the model
    ``state_dict`` (``ckpt["state_dict"]`` for Lightning, else the top-level
    mapping). A Lightning checkpoint has two groups, ``model_g.dec.pqmf.`` and
    ``pqmf.``, written from one shared module; if they disagree the result is
    ``unknown``. EMA state is not used: EMA copies parameters only, and the
    PQMF filters are buffers.
ONNX
    Initializers and ``Constant`` node tensors (subgraphs included) by shape,
    not by name, since the exporter names folded constants automatically
    (``onnx::Conv_39``): ``(1, 4, 63)`` (folded ``synthesis.permute(1,0,2)``),
    ``(4, 1, 63)`` / ``(4, 63)`` (unfolded synthesis or analysis), and
    ``(4, 1, 4)`` (``updown``, x1 or x4 after folding the synthesis scale).
    A model is ``legacy`` / ``canonical`` only when both a filter and the
    ``updown`` tensor are found and every PQMF-shaped tensor matches that bank.

Tolerance
---------
Tensors match when ``max |x - ref| <= max(atol, 2 * eps(dtype) * max |ref|)``.
The default ``atol = 1e-3``:

* FP16 rounding of these coefficients (``max |ref| ~ 0.28``) is at most
  ~1.2e-4 (measured 6.4e-5), so FP16 exports match with ~8x margin.
* The two banks differ by >= 0.34 per tensor, far beyond any tolerance.
* Near misses are rejected: a phase-correct bank at the legacy cutoff 0.15 is
  1.3e-2 from canonical and Kaiser beta 8 instead of 9 is 2.2e-3. A tolerance
  of 1e-2 would still accept the beta-8 bank as canonical.
* bfloat16 tensors get ~4e-3 from the dtype term (bf16 eps 2^-7; bf16
  rounding itself is <= ~1e-3), so a bf16 checkpoint still matches but cannot
  separate the beta-8 bank.

Usage::

    python -m piper_train.tools.detect_pqmf_variant model.ckpt model.onnx

Inputs: ONNX models, Lightning checkpoints, raw state dicts (nested dicts are
searched; ``export_generator`` files keep the weights under ``state_dict``),
pickled ``nn.Module`` objects (``export_generator`` before #1512) and
TorchScript archives (``export_torchscript``). The format is chosen from the first bytes
(ZIP or pickle: checkpoint, anything else: ONNX) unless ``--format`` says.

Prints a JSON array, one object per input in input order; an input that cannot
be read gets ``{"path", "error"}`` instead of a ``variant``. Exit status: 0
when every input is ``legacy`` / ``canonical`` / ``absent``, 1 when any is
``unknown``, 2 when any cannot be read (2 wins over 1).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import pickle
import sys
import zipfile
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np


DEFAULT_ATOL = 1e-3
SUBBANDS = 4
FILTERS = ("analysis_filter", "synthesis_filter", "updown_filter")
VARIANTS = ("legacy", "canonical")

_FILTER_SHAPES = {(1, SUBBANDS, 63), (SUBBANDS, 1, 63), (SUBBANDS, 63)}
_UPDOWN_SHAPES = {(SUBBANDS, 1, SUBBANDS)}

# Machine epsilon by dtype name, for the rounding term of the tolerance.
_EPS = {
    "float64": float(np.finfo(np.float64).eps),
    "float32": float(np.finfo(np.float32).eps),
    "float16": float(np.finfo(np.float16).eps),
    "bfloat16": 2.0**-7,
}


class DetectionError(Exception):
    """The input could not be read or is not a supported format."""


def reference_banks(subbands: int = SUBBANDS) -> dict[str, dict[str, np.ndarray]]:
    """Reference buffers of both banks, built from the library code.

    No coefficient values are stored here: ``canonical`` comes from the
    current ``PQMF`` constructor and ``legacy`` from
    ``legacy_pqmf_coefficients``, so the references follow the code.
    """
    from piper_train.vits.mb_istft import (  # noqa: PLC0415
        PQMF,
        legacy_pqmf_coefficients,
    )

    canonical = PQMF(subbands=subbands)
    legacy = legacy_pqmf_coefficients(subbands=subbands)
    return {
        "legacy": {
            name: tensor.detach().cpu().numpy()
            for name, tensor in zip(FILTERS, legacy, strict=True)
        },
        "canonical": {
            name: getattr(canonical, name).detach().cpu().numpy() for name in FILTERS
        },
    }


def _tolerance(atol: float, dtype: str, ref: np.ndarray) -> float:
    eps = _EPS.get(dtype, 0.0)
    return max(atol, 2.0 * eps * float(np.abs(ref).max()))


def _max_diff(value: np.ndarray, ref: np.ndarray) -> float:
    return float(np.abs(value.astype(np.float64) - ref.astype(np.float64)).max())


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


def _is_torchscript(path: pathlib.Path) -> bool:
    if not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as archive:
        return any(
            name.endswith("/constants.pkl") or "/code/" in name
            for name in archive.namelist()
        )


def _load_checkpoint(path: pathlib.Path, trust: bool) -> Any:
    import torch  # noqa: PLC0415

    if _is_torchscript(path):
        # torch.jit.load runs no pickled Python code; the buffers keep their
        # names (``...pqmf.synthesis_filter``) in the module's state_dict.
        try:
            return torch.jit.load(str(path), map_location="cpu")
        except Exception as exc:  # noqa: BLE001 - torch raises several types
            raise DetectionError(f"{path}: unreadable TorchScript ({exc})") from exc

    if trust:
        from piper_train.checkpoint_io import load_trusted_checkpoint  # noqa: PLC0415

        try:
            return load_trusted_checkpoint(path, mmap=zipfile.is_zipfile(path))
        except Exception as exc:  # noqa: BLE001
            raise DetectionError(f"{path}: unreadable checkpoint ({exc})") from exc

    # weights_only=True: only tensors, containers and the pathlib classes that
    # ``piper_train._compat`` registers (every pickled spelling, mapped to a
    # class this OS can build) are accepted. No extra safe globals here: a
    # second registration of the same name would race with _compat's.
    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=True,
            mmap=zipfile.is_zipfile(path),
        )
    except Exception as exc:  # noqa: BLE001 - torch raises several types
        first = (str(exc).splitlines() or [type(exc).__name__])[0]
        hint = ""
        if isinstance(exc, (pickle.UnpicklingError, NotImplementedError)):
            # NotImplementedError: pathlib.UnsupportedOperation, e.g. a
            # WindowsPath pickled on Windows and read on Linux.
            hint = (
                " The checkpoint pickles objects that weights_only loading "
                "refuses; if you trust the file, rerun with --trust-checkpoint."
            )
        raise DetectionError(
            f"{path}: unreadable checkpoint ({type(exc).__name__}: {first}).{hint}"
        ) from exc


# Top-level checkpoint entries that are not the model weights.
_NON_MODEL_KEYS = frozenset(
    {
        "pqmf_bank",
        "ema_generator_state",
        "ema_spk_proj_state",
        "optimizer_states",
        "lr_schedulers",
        "callbacks",
        "loops",
        "hyper_parameters",
        "hparams",
    }
)


def _flatten(mapping: Mapping, prefix: str = "", depth: int = 0) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in mapping.items():
        if not isinstance(key, str):
            continue
        if isinstance(value, Mapping) and depth < 4:
            if depth == 0 and key in _NON_MODEL_KEYS:
                continue
            flat.update(_flatten(value, f"{prefix}{key}.", depth + 1))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def _model_state_dict(obj: Any) -> Mapping:
    import torch  # noqa: PLC0415

    if isinstance(obj, (torch.nn.Module, torch.jit.ScriptModule)):
        return obj.state_dict()
    if isinstance(obj, Mapping) and isinstance(obj.get("state_dict"), Mapping):
        return _flatten(obj["state_dict"])
    if isinstance(obj, Mapping):
        # Raw state dicts, also nested ones from other tools ({"model": sd}).
        return _flatten(obj)
    raise DetectionError(f"unsupported checkpoint object: {type(obj).__name__}")


def _pqmf_groups(state: Mapping) -> dict[str, dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    for key, value in state.items():
        if not isinstance(key, str):
            continue
        for name in FILTERS:
            if key == name or key.endswith("." + name):
                prefix = key[: len(key) - len(name)]
                groups.setdefault(prefix, {})[name] = value
    return dict(sorted(groups.items()))


def _tensor_info(value: Any) -> tuple[np.ndarray | None, str, tuple[int, ...]]:
    import torch  # noqa: PLC0415

    if not isinstance(value, torch.Tensor):
        return None, type(value).__name__, ()
    dtype = str(value.dtype).removeprefix("torch.")
    shape = tuple(int(d) for d in value.shape)
    if not value.is_floating_point():
        return None, dtype, shape
    return value.detach().to("cpu", torch.float64).numpy(), dtype, shape


def _classify_group(
    prefix: str, group: Mapping, refs: dict, atol: float
) -> tuple[str, dict, list[str]]:
    reasons: list[str] = []
    filters: dict[str, Any] = {}
    matched_per_filter: list[set[str]] = []
    for name in FILTERS:
        if name not in group:
            reasons.append(f"{prefix}{name} is missing")
            continue
        array, dtype, shape = _tensor_info(group[name])
        info: dict[str, Any] = {"shape": list(shape), "dtype": dtype}
        filters[name] = info
        ref_shape = refs["canonical"][name].shape
        if array is None:
            reasons.append(f"{prefix}{name} is {dtype}, not a floating tensor")
            matched_per_filter.append(set())
            continue
        if shape != ref_shape:
            reasons.append(
                f"{prefix}{name} has shape {shape}, expected {tuple(ref_shape)}"
            )
            matched_per_filter.append(set())
            continue
        distance = {v: _max_diff(array, refs[v][name]) for v in VARIANTS}
        tol = _tolerance(atol, dtype, refs["canonical"][name])
        matches = {v for v in VARIANTS if distance[v] <= tol}
        info.update(max_abs_diff=distance, tolerance=tol, matches=sorted(matches))
        matched_per_filter.append(matches)
        if not matches:
            reasons.append(
                f"{prefix}{name} matches neither bank (max |diff| legacy "
                f"{distance['legacy']:.3g}, canonical {distance['canonical']:.3g}, "
                f"tolerance {tol:.3g})"
            )

    common = set(VARIANTS)
    for matches in matched_per_filter:
        common &= matches
    if len(matched_per_filter) == len(FILTERS) and len(common) == 1 and not reasons:
        return common.pop(), filters, []
    if not reasons:
        found = {name: info.get("matches") for name, info in filters.items()}
        reasons.append(f"{prefix} filters match different banks: {found}")
    return "unknown", filters, reasons


def detect_state_dict(state: Mapping, *, atol: float = DEFAULT_ATOL) -> dict:
    """Classify the PQMF groups of a model ``state_dict``."""
    refs = reference_banks()
    groups = []
    reasons: list[str] = []
    for prefix, group in _pqmf_groups(state).items():
        variant, filters, why = _classify_group(prefix, group, refs, atol)
        groups.append({"prefix": prefix, "variant": variant, "filters": filters})
        reasons.extend(why)

    if not groups:
        return {"variant": "absent", "reasons": ["no PQMF filter keys"], "groups": []}

    verdicts = {g["variant"] for g in groups}
    if len(verdicts) == 1 and verdicts <= set(VARIANTS):
        return {"variant": verdicts.pop(), "reasons": reasons, "groups": groups}
    if len(groups) > 1 and len(verdicts) > 1:
        listing = ", ".join(f"{g['prefix']}={g['variant']}" for g in groups)
        reasons.append(
            f"PQMF key groups disagree ({listing}); VitsModel shares one PQMF, "
            "so loading this checkpoint keeps the `pqmf.*` values (loaded "
            "after `model_g`)"
        )
    return {"variant": "unknown", "reasons": reasons, "groups": groups}


# ---------------------------------------------------------------------------
# Recorded bank (``--pqmf-bank``, issue #1444)
# ---------------------------------------------------------------------------

_RECORD_FIELDS = ("schema", "bank", "switched_from", "source_global_step")


def record_keys() -> tuple[str, str]:
    """``(checkpoint key, ONNX metadata key)`` of the recorded bank."""
    from piper_train.vits.mb_istft import (  # noqa: PLC0415
        PQMF_BANK_ONNX_METADATA_KEY,
        PQMF_BANK_RECORD_KEY,
    )

    return PQMF_BANK_RECORD_KEY, PQMF_BANK_ONNX_METADATA_KEY


def _clean_record(record: Any) -> dict | None:
    if not isinstance(record, Mapping):
        return None
    clean: dict[str, Any] = {}
    for field in _RECORD_FIELDS:
        value = record.get(field)
        if value is None or isinstance(value, (str, int, float, bool)):
            clean[field] = value
        else:
            clean[field] = str(value)
    return clean


def _apply_record(result: dict, recorded: dict | None) -> dict:
    """Add ``recorded``; a record that contradicts the values is ``unknown``.

    The verdict always comes from the coefficients. The record only says
    whether the bank was switched by ``--pqmf-bank canonical`` and from which
    bank; a model whose record names another bank than its coefficients was
    edited after it was saved, so it is not trusted either way.
    """
    result["recorded"] = recorded
    bank = recorded.get("bank") if recorded else None
    if bank in VARIANTS and result["variant"] in (*VARIANTS, "absent"):
        if result["variant"] != bank:
            result["reasons"].append(
                f"recorded bank is {bank!r} but the coefficients are "
                f"{result['variant']!r}"
            )
            result["variant"] = "unknown"
    return result


def detect_checkpoint(
    path: str | pathlib.Path,
    *,
    atol: float = DEFAULT_ATOL,
    trust_checkpoint: bool = False,
) -> dict:
    path = pathlib.Path(path)
    obj = _load_checkpoint(path, trust_checkpoint)
    result = detect_state_dict(_model_state_dict(obj), atol=atol)
    checkpoint_key, _ = record_keys()
    recorded = (
        _clean_record(obj.get(checkpoint_key)) if isinstance(obj, Mapping) else None
    )
    _apply_record(result, recorded)

    ema = obj.get("ema_generator_state") if isinstance(obj, Mapping) else None
    shadow = ema.get("shadow_params") if isinstance(ema, Mapping) else None
    if isinstance(shadow, Mapping) and _pqmf_groups(shadow):
        result["reasons"].append(
            "EMA shadow_params contain PQMF keys; ignored, because EMA applies "
            "parameters only and the PQMF filters are buffers"
        )
    return {"format": "checkpoint", **result}


# ---------------------------------------------------------------------------
# ONNX
# ---------------------------------------------------------------------------


def _iter_onnx_tensors(graph, scope: str = "") -> Iterator[tuple[str, Any]]:
    from onnx import AttributeProto  # noqa: PLC0415

    for init in getattr(graph, "initializer", ()):
        yield f"{scope}initializer:{init.name}", init
    for sparse in getattr(graph, "sparse_initializer", ()):
        yield f"{scope}sparse_initializer:{sparse.values.name}", sparse
    for node in graph.node:
        label = node.name or (node.output[0] if node.output else node.op_type)
        for attr in node.attribute:
            if node.op_type == "Constant" and attr.type == AttributeProto.TENSOR:
                yield f"{scope}Constant:{label}", attr.t
            elif attr.type == AttributeProto.GRAPH:
                yield from _iter_onnx_tensors(attr.g, f"{scope}{label}/")
            elif attr.type == AttributeProto.GRAPHS:
                for i, sub in enumerate(attr.graphs):
                    yield from _iter_onnx_tensors(sub, f"{scope}{label}[{i}]/")


def detect_onnx(path: str | pathlib.Path, *, atol: float = DEFAULT_ATOL) -> dict:
    import onnx  # noqa: PLC0415
    from onnx import numpy_helper  # noqa: PLC0415

    path = pathlib.Path(path)
    try:
        model = onnx.load(str(path))
    except Exception as exc:  # noqa: BLE001 - onnx raises several types
        raise DetectionError(f"{path}: not a readable ONNX model ({exc})") from exc
    # Protobuf parses many byte strings (an empty file included) as an empty
    # ModelProto; that is not a model without PQMF, it is not a model.
    if model.ir_version <= 0 or not (model.graph.node or model.graph.initializer):
        raise DetectionError(f"{path}: not an ONNX model (no IR version or graph)")

    refs = reference_banks()
    ref_filters = {
        v: [refs[v]["synthesis_filter"], refs[v]["analysis_filter"]] for v in VARIANTS
    }
    ref_updown = {
        v: [refs[v]["updown_filter"], refs[v]["updown_filter"] * SUBBANDS]
        for v in VARIANTS
    }

    def _all_tensors():
        yield from _iter_onnx_tensors(model.graph)
        for function in model.functions:
            yield from _iter_onnx_tensors(function, f"function:{function.name}/")

    tensors = []
    reasons: list[str] = []
    for location, proto in _all_tensors():
        if isinstance(proto, onnx.SparseTensorProto):
            proto = numpy_helper.from_array(
                numpy_helper.to_array(proto), name=proto.values.name
            )
        shape = tuple(int(d) for d in proto.dims)
        if shape in _FILTER_SHAPES:
            role, candidates = "filter", ref_filters
        elif shape in _UPDOWN_SHAPES:
            role, candidates = "updown", ref_updown
        else:
            continue
        if proto.data_type == onnx.TensorProto.BFLOAT16:
            dtype = "bfloat16"
        else:
            dtype = onnx.helper.tensor_dtype_to_np_dtype(proto.data_type).name
        info: dict[str, Any] = {
            "location": location,
            "role": role,
            "shape": list(shape),
            "dtype": dtype,
        }
        tensors.append(info)
        if dtype not in _EPS:
            info["matches"] = []
            reasons.append(f"{location} {shape} is {dtype}, not a floating tensor")
            continue
        try:
            array = numpy_helper.to_array(proto).astype(np.float64)
        except Exception as exc:  # noqa: BLE001
            info["matches"] = []
            reasons.append(f"{location} {shape} could not be read ({exc})")
            continue
        flat = array.reshape(SUBBANDS, -1)
        distance = {
            v: min(_max_diff(flat, r.reshape(SUBBANDS, -1)) for r in candidates[v])
            for v in VARIANTS
        }
        tol = _tolerance(atol, dtype, refs["canonical"]["synthesis_filter"])
        matches = sorted(v for v in VARIANTS if distance[v] <= tol)
        info.update(max_abs_diff=distance, tolerance=tol, matches=matches)
        if not matches:
            reasons.append(
                f"{location} {shape} ({role}) matches neither bank (max |diff| "
                f"legacy {distance['legacy']:.3g}, canonical "
                f"{distance['canonical']:.3g}, tolerance {tol:.3g})"
            )

    _, metadata_key = record_keys()
    recorded = None
    for prop in model.metadata_props:
        if prop.key == metadata_key:
            try:
                recorded = _clean_record(json.loads(prop.value))
            except ValueError:
                recorded = {"schema": None, "bank": None, "raw": prop.value}
                reasons.append(f"metadata {metadata_key} is not JSON")

    if not tensors:
        return _apply_record(
            {
                "format": "onnx",
                "variant": "absent",
                "reasons": ["no PQMF-shaped tensor"],
                "tensors": [],
            },
            recorded,
        )

    verdict = "unknown"
    seen = {v for t in tensors for v in t.get("matches", [])}
    roles = {t["role"] for t in tensors if t.get("matches")}
    if not reasons:
        if len(seen) > 1:
            listing = ", ".join(
                f"{t['location']}={'/'.join(t['matches'])}" for t in tensors
            )
            reasons.append(f"PQMF tensors match different banks ({listing})")
        elif roles != {"filter", "updown"}:
            missing = {"filter", "updown"} - roles
            reasons.append(
                f"incomplete PQMF: no {' / '.join(sorted(missing))} tensor next to "
                f"the {'/'.join(sorted(seen))} one"
            )
        else:
            verdict = seen.pop()
    return _apply_record(
        {
            "format": "onnx",
            "variant": verdict,
            "reasons": reasons,
            "tensors": tensors,
        },
        recorded,
    )


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def _guess_format(path: pathlib.Path) -> str:
    """ZIP (torch.save / TorchScript) or pickle: checkpoint; else ONNX."""
    with path.open("rb") as handle:
        head = handle.read(2)
    if head == b"PK" or head[:1] == b"\x80":
        return "checkpoint"
    return "onnx"


def detect(
    path: str | pathlib.Path,
    *,
    fmt: str = "auto",
    atol: float = DEFAULT_ATOL,
    trust_checkpoint: bool = False,
) -> dict:
    """Classify one file. Raises :class:`DetectionError` if it cannot be read."""
    path = pathlib.Path(path)
    if not path.is_file():
        raise DetectionError(f"{path}: no such file")
    if fmt == "auto":
        fmt = _guess_format(path)
    if fmt == "onnx":
        result = detect_onnx(path, atol=atol)
    elif fmt == "checkpoint":
        result = detect_checkpoint(path, atol=atol, trust_checkpoint=trust_checkpoint)
    else:
        raise DetectionError(f"unknown format {fmt!r}")
    return {"path": str(path), "atol": atol, **result}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m piper_train.tools.detect_pqmf_variant",
        description=(
            "Report which PQMF bank (legacy / canonical / unknown / absent) a "
            "checkpoint or ONNX model carries. Read-only: nothing is rewritten."
        ),
    )
    parser.add_argument("paths", nargs="+", help=".ckpt / .pt / .onnx files")
    parser.add_argument(
        "--format",
        choices=("auto", "checkpoint", "onnx"),
        default="auto",
        help="input format (auto: .onnx is ONNX, anything else a checkpoint)",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=DEFAULT_ATOL,
        help=f"absolute tolerance (default {DEFAULT_ATOL}; see module docstring)",
    )
    parser.add_argument(
        "--trust-checkpoint",
        action="store_true",
        help=(
            "load checkpoints with weights_only=False (only for files you "
            "trust; needed when a checkpoint pickles other Python objects)"
        ),
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.atol) or args.atol < 0:
        parser.error(f"--atol must be a finite number >= 0, got {args.atol}")

    results: list[dict] = []
    status = 0
    for raw in args.paths:
        try:
            report = detect(
                raw,
                fmt=args.format,
                atol=args.atol,
                trust_checkpoint=args.trust_checkpoint,
            )
        except Exception as exc:  # noqa: BLE001 - one bad input must not hide the rest
            message = str(exc)
            if not isinstance(exc, DetectionError):
                message = f"{raw}: {type(exc).__name__}: {exc}"
            print(f"detect_pqmf_variant: {message}", file=sys.stderr)
            results.append({"path": str(raw), "error": message})
            status = 2
            continue
        results.append(report)
        if report["variant"] == "unknown" and status == 0:
            status = 1
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return status


if __name__ == "__main__":
    sys.exit(main())
