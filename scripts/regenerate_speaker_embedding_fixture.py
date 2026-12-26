#!/usr/bin/env python3
"""Regenerate ``tests/fixtures/speaker_embedding/`` (Issue #1422).

The ``--speaker-embedding`` file of the Python, Rust, Go, C# and C++ CLIs is a
NumPy ``.npy`` file or, except in Python, raw float32 little-endian. The
``.npy`` cases here pin how every runtime reads one; ``cases.json`` lists, per
file, the float32 values it gives or that it is an error.

Rules (the Python runtime's ``np.load(path).flatten()`` cast to float32,
narrowed to what an embedding can be):

* ``descr`` ``<f4`` / ``>f4`` are read as float32, ``<f8`` / ``>f8`` are read
  as float64 and cast to float32 (round to nearest), in either byte order.
* Any other ``descr`` (integers, float16, complex, structured, ...) is an
  error.
* The values are the array flattened in C order. ``fortran_order: True`` is
  read only when at most one dimension is larger than 1 (the order is then
  the same); otherwise it is an error.
* Fewer data bytes than ``shape`` needs is an error; bytes after them are
  ignored, as ``np.load`` does.
* Format versions 1.0, 2.0 and 3.0 are read (3.0 differs only in the header
  encoding, which these keys keep ASCII).

Run::

    uv run --no-sync python scripts/regenerate_speaker_embedding_fixture.py
    uv run --no-sync python scripts/regenerate_speaker_embedding_fixture.py --check
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
from numpy.lib import format as npy_format


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "speaker_embedding"
CASES = FIXTURE_DIR / "cases.json"


def _npy(header: dict, data: bytes, version: tuple[int, int] = (1, 0)) -> bytes:
    """An .npy file with this header dict and data, as numpy writes it."""
    buf = io.BytesIO()
    if version == (1, 0):
        npy_format.write_array_header_1_0(buf, header)
    else:
        npy_format.write_array_header_2_0(buf, header)
        if version == (3, 0):
            # 3.0 is 2.0 with a UTF-8 header; only the version byte differs.
            raw = bytearray(buf.getvalue())
            raw[6] = 3
            buf = io.BytesIO(bytes(raw))
            buf.seek(0, io.SEEK_END)
    buf.write(data)
    return buf.getvalue()


def _array(
    values, descr: str, shape=None, fortran: bool = False, version=(1, 0)
) -> bytes:
    arr = np.asarray(values, dtype=np.dtype(descr))
    shape = tuple(shape) if shape is not None else arr.shape
    header = {"descr": arr.dtype.str, "fortran_order": fortran, "shape": shape}
    order = "F" if fortran else "C"
    return _npy(header, arr.reshape(shape).tobytes(order=order), version)


F4 = [0.5, -1.25, 2.0, 0.1]
F8 = [0.1, -1.25, 1e-3, 3.141592653589793]


def build() -> tuple[dict[str, bytes], list[dict]]:
    files: dict[str, bytes] = {}
    cases: list[dict] = []

    def ok(name: str, data: bytes, note: str) -> None:
        files[name] = data
        cases.append({"file": name, "note": note})

    def err(name: str, data: bytes, error: str, note: str) -> None:
        files[name] = data
        cases.append({"file": name, "error": error, "note": note})

    ok("f4_le.npy", _array(F4, "<f4"), "float32 little-endian, format 1.0")
    ok(
        "f4_le_v2.npy",
        _array(F4, "<f4", version=(2, 0)),
        "format 2.0 (uint32 header length)",
    )
    ok("f4_le_v3.npy", _array(F4, "<f4", version=(3, 0)), "format 3.0")
    ok("f4_be.npy", _array(F4, ">f4"), "float32 big-endian")
    ok("f8_le.npy", _array(F8, "<f8"), "float64 cast to float32")
    ok("f8_be.npy", _array(F8, ">f8"), "float64 big-endian cast to float32")
    ok("f4_row.npy", _array(F4, "<f4", shape=(1, 4)), "shape (1, 4) is flattened")
    ok(
        "f4_fortran_row.npy",
        _array(F4, "<f4", shape=(1, 4), fortran=True),
        "fortran_order with one dimension above 1: same order",
    )
    ok(
        "f4_trailing.npy",
        _array(F4, "<f4") + b"\x00\x00\x80\x3f",
        "bytes after the data are ignored, as np.load does",
    )
    err(
        "f4_fortran_2x2.npy",
        _array([1.0, 2.0, 3.0, 4.0], "<f4", shape=(2, 2), fortran=True),
        "fortran_order",
        "fortran_order with two dimensions above 1",
    )
    err("i4.npy", _array([1, 2, 3], "<i4"), "dtype", "integers are not an embedding")
    err("f2.npy", _array([0.5, 1.0], "<f2"), "dtype", "float16 is not read")
    err(
        "f4_short.npy",
        _npy(
            {"descr": "<f4", "fortran_order": False, "shape": (4,)},
            np.asarray(F4[:2], dtype="<f4").tobytes(),
        ),
        "truncated",
        "shape needs 16 data bytes, the file has 8",
    )

    for case in cases:
        if "error" in case:
            continue
        loaded = np.load(io.BytesIO(files[case["file"]]))
        case["descr"] = loaded.dtype.str
        case["values"] = [float(v) for v in loaded.flatten().astype(np.float32)]
    return files, cases


def render(cases: list[dict]) -> str:
    doc = {
        "schema_version": 1,
        "description": (
            "How a --speaker-embedding .npy file is read (Issue #1422). Each case "
            "names a file in this directory and either the float32 values it "
            "gives (np.load(file).flatten() cast to float32) or the reason it is "
            "an error. Generated by scripts/regenerate_speaker_embedding_fixture.py; "
            "do not edit."
        ),
        "rules": [
            "descr <f4 / >f4 / <f8 / >f8; float64 is cast to float32",
            "any other descr is an error (error: dtype)",
            "values in C order; fortran_order True only with at most one dimension above 1 (error: fortran_order)",
            "fewer data bytes than shape needs is an error (error: truncated); bytes after them are ignored",
            "format versions 1.0, 2.0 and 3.0",
        ],
        "cases": cases,
    }
    return json.dumps(doc, indent=2, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare, do not write")
    args = parser.parse_args()

    files, cases = build()
    expected = dict(files)
    expected["cases.json"] = render(cases).encode()

    if args.check:
        stale = [
            name
            for name, data in expected.items()
            if not (FIXTURE_DIR / name).is_file()
            or (FIXTURE_DIR / name).read_bytes() != data
        ]
        extra = sorted(
            p.name
            for p in FIXTURE_DIR.glob("*")
            if p.is_file() and p.name not in expected
        )
        if stale or extra:
            print(f"stale: {stale}, unexpected: {extra}", file=sys.stderr)
            print(
                "run: uv run --no-sync python scripts/regenerate_speaker_embedding_fixture.py",
                file=sys.stderr,
            )
            return 1
        print(f"OK: {FIXTURE_DIR.relative_to(ROOT)} is current ({len(cases)} cases)")
        return 0

    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    for name, data in expected.items():
        (FIXTURE_DIR / name).write_bytes(data)
    print(f"Wrote {len(expected)} files to {FIXTURE_DIR.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
