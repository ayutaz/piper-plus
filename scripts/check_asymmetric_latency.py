#!/usr/bin/env python3
# Wave 5-6 — Asymmetric latency gate (short vs medium text).
#
# Why: 既存 RTF regression gate (rtf-regression.yml) は短/中/長 text の
#   それぞれに symmetric な ±10% 閾値を当てているが、 Duration Predictor の
#   instability は「短い text で長い text より latency が大きく出る」 という
#   directional regression の signal となる。 short / medium の P50 ratio を
#   別途 track し、 ratio > 2.0 で Duration Predictor / 推論 path に異常が
#   入った可能性を warn する。
#
# How to apply: tests/fixtures/multi-runtime-rtf-baseline.json の各 runtime
#   について short / medium の latency_p50_ms ratio を計算。 ratio > 2.0 で
#   warn (Duration Predictor instability の hint)、 ratio > 3.0 で fail。
#   wasm のような short / medium がともに null (baseline 未確立) の runtime は
#   skip。 片方だけ null、 数値でない、 (0, 1_000_000] ms の外 (負・0 を含む)
#   の値は fail。 baseline が無い・読めない、 runtimes が空、 比べられる
#   runtime が 0 件のときも fail (以前はどれも exit 0 で、 何も比べずに通って
#   いた。 #1060)。

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from platform_utils import force_utf8_output


force_utf8_output()

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "tests" / "fixtures" / "multi-runtime-rtf-baseline.json"

WARN_RATIO = 2.0
FAIL_RATIO = 3.0

# Same bounds as latency_pNN_ms in the benchmark JSON sanity gate: a measured
# P50 is a positive number of milliseconds below 1000 s.
LATENCY_MIN_MS = 0.0  # exclusive
LATENCY_MAX_MS = 1_000_000.0


def _latency(runtime_data: object, text: str) -> object:
    if not isinstance(runtime_data, dict):
        return None
    entry = runtime_data.get(text)
    if not isinstance(entry, dict):
        return None
    return entry.get("latency_p50_ms")


def _invalid_latency(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return True
    if math.isnan(value) or math.isinf(value):
        return True
    return not LATENCY_MIN_MS < value <= LATENCY_MAX_MS


def _fail(message: str) -> int:
    print(f"::error::Asymmetric latency gate failed: {message}")
    return 1


def main() -> int:
    if not BASELINE.exists():
        return _fail(f"baseline JSON missing: {BASELINE}")

    try:
        data = json.loads(BASELINE.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return _fail(f"cannot read {BASELINE}: {exc}")
    runtimes = data.get("runtimes") if isinstance(data, dict) else None
    if not isinstance(runtimes, dict) or not runtimes:
        return _fail(f"no runtimes in {BASELINE}")

    warnings: list[str] = []
    errors: list[str] = []
    invalid: list[str] = []
    ok_count = 0
    compared = 0

    for runtime_name, runtime_data in sorted(runtimes.items()):
        short_p50 = _latency(runtime_data, "short")
        medium_p50 = _latency(runtime_data, "medium")

        if short_p50 is None and medium_p50 is None:
            # baseline 未確立 (wasm 等) — skip
            continue

        bad = [
            f"{text}={value!r}"
            for text, value in (("short", short_p50), ("medium", medium_p50))
            if _invalid_latency(value)
        ]
        if bad:
            invalid.append(
                f"  - {runtime_name}: invalid latency_p50_ms {', '.join(bad)} "
                f"(expected ({LATENCY_MIN_MS}, {LATENCY_MAX_MS}] ms; both null "
                "for a runtime without a baseline)"
            )
            continue

        compared += 1
        ratio = short_p50 / medium_p50

        if ratio >= FAIL_RATIO:
            errors.append(
                f"  - {runtime_name}: short/medium P50 ratio={ratio:.2f} "
                f"(short={short_p50}ms, medium={medium_p50}ms) ≥ fail {FAIL_RATIO}"
            )
        elif ratio >= WARN_RATIO:
            warnings.append(
                f"  - {runtime_name}: short/medium P50 ratio={ratio:.2f} "
                f"(short={short_p50}ms, medium={medium_p50}ms) ≥ warn {WARN_RATIO}"
            )
        else:
            ok_count += 1

    for w in warnings:
        print(f"::warning::Asymmetric latency:{w[4:]}")

    if invalid:
        print("::error::Asymmetric latency gate failed: invalid baseline values:")
        for line in invalid:
            print(line)
        return 1

    if compared == 0:
        return _fail(
            f"no runtime in {BASELINE} has short and medium latency_p50_ms; "
            "there is nothing to compare"
        )

    if errors:
        print("::error::Asymmetric latency gate failed:")
        for e in errors:
            print(e)
        print()
        print(
            "short_p50 が medium_p50 の 3 倍以上 = Duration Predictor の "
            "instability や warmup 不足の signal の可能性。 推論 path /"
            " noise_scale / model export config を確認してください。"
        )
        return 1

    print(
        f"[check_asymmetric_latency] OK — {ok_count} runtime(s) within ratio "
        f"< {WARN_RATIO}, {len(warnings)} warning(s), 0 errors."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
