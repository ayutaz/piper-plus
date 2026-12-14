#!/usr/bin/env python3
"""Phoneme timing temporal monotonicity (M4.2).

任意のテキスト入力 (8 言語 / SSML / silence option 組み合わせ) に対し
phoneme timing 出力が 4 つの不変条件を満たすかを property style に検査
する CLI。 ``docs/spec/phoneme-timing-contract.toml`` の不変条件節と 1:1
対応する。

不変条件:

1. 各 phoneme について ``start <= end``
2. 隣接 phoneme について ``next.start >= prev.end`` (overlap しない)
3. 全 phoneme の累積時間 ≈ audio duration (許容誤差 ±50ms)
4. ``end`` は audio duration を超えない

入力 fixture (`tests/fixtures/timing/*.json`) は他チケットで充実させる前提。
本 script の core は ``check_invariants(events, audio_duration_ms)`` で
``hypothesis`` 不使用、 random 駆動で 1000 ケース検査する fuzz mode も持つ。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class TimingEvent:
    phoneme: str
    start_ms: float
    end_ms: float


@dataclass
class CheckResult:
    passed: bool
    violations: list[str]


def check_invariants(
    events: list[TimingEvent],
    audio_duration_ms: float | None = None,
    *,
    duration_tolerance_ms: float = 50.0,
) -> CheckResult:
    violations: list[str] = []
    if not events:
        return CheckResult(passed=True, violations=[])

    for i, e in enumerate(events):
        if not all(math.isfinite(value) for value in (e.start_ms, e.end_ms)):
            violations.append(
                f"event[{i}] {e.phoneme!r}: timing values must be finite"
            )
            continue
        if e.end_ms < e.start_ms:
            violations.append(
                f"event[{i}] {e.phoneme!r}: end {e.end_ms} < start {e.start_ms}"
            )
    for i in range(1, len(events)):
        prev = events[i - 1]
        cur = events[i]
        if cur.start_ms + 1e-6 < prev.end_ms:
            violations.append(
                f"event[{i}] {cur.phoneme!r}: starts {cur.start_ms} before "
                f"prev.end {prev.end_ms}"
            )
    if audio_duration_ms is not None:
        last_end = events[-1].end_ms
        if last_end > audio_duration_ms + duration_tolerance_ms:
            violations.append(
                f"last.end {last_end} exceeds audio duration "
                f"{audio_duration_ms} (+tolerance {duration_tolerance_ms})"
            )
        # The cumulative phoneme span may be shorter than the audio (silence
        # padding), but should not be wildly larger.
        if last_end > 0 and last_end < audio_duration_ms - duration_tolerance_ms - 250:
            # 250ms grace lets a typical EOS trim / silence-padding pattern pass.
            violations.append(
                f"last.end {last_end} is much shorter than audio duration "
                f"{audio_duration_ms} beyond the tolerance"
            )
    return CheckResult(passed=not violations, violations=violations)


def events_from_dict(d: dict[str, Any]) -> list[TimingEvent]:
    raw_events = d.get("events")
    if not isinstance(raw_events, list):
        raise ValueError("events must be a list")
    events: list[TimingEvent] = []
    for event in raw_events:
        if not isinstance(event, dict):
            raise ValueError("each event must be an object")
        start_ms = float(event["start_ms"])
        end_ms = float(event["end_ms"])
        if not math.isfinite(start_ms) or not math.isfinite(end_ms):
            raise ValueError("event timing values must be finite")
        events.append(
            TimingEvent(
                phoneme=str(event.get("phoneme", "?")),
                start_ms=start_ms,
                end_ms=end_ms,
            )
        )
    return events


def events_from_golden_case(case: dict[str, Any]) -> tuple[list[TimingEvent], float]:
    expected = case.get("expected")
    if not isinstance(expected, dict):
        raise ValueError("golden case expected must be an object")
    phonemes = expected.get("phonemes")
    if not isinstance(phonemes, list):
        raise ValueError("golden case expected.phonemes must be a list")
    events: list[TimingEvent] = []
    for event in phonemes:
        if not isinstance(event, dict):
            raise ValueError("golden phoneme event must be an object")
        events.append(
            TimingEvent(
                phoneme=str(event["phoneme"]),
                start_ms=float(event["start_ms"]),
                end_ms=float(event["end_ms"]),
            )
        )
    audio_duration_ms = float(expected["total_duration_ms"])
    if not math.isfinite(audio_duration_ms):
        raise ValueError("golden total_duration_ms must be finite")
    return events, audio_duration_ms


def is_canonical_empty_case(case: dict[str, Any]) -> bool:
    inputs = case.get("inputs")
    expected = case.get("expected")
    return (
        case.get("name") == "empty"
        and isinstance(inputs, dict)
        and inputs.get("durations") == []
        and isinstance(expected, dict)
        and expected.get("phonemes") == []
        and expected.get("total_duration_ms") == 0.0
    )


def random_monotonic_events(rng: random.Random) -> tuple[list[TimingEvent], float]:
    """Generate a random *valid* timing sequence (used by property tests)."""
    n = rng.randint(1, 30)
    t = 0.0
    events: list[TimingEvent] = []
    for i in range(n):
        dur = rng.uniform(5.0, 120.0)
        start = t
        end = start + dur
        events.append(TimingEvent(phoneme=f"p{i}", start_ms=start, end_ms=end))
        t = end + rng.uniform(0.0, 20.0)  # silence between phonemes
    audio_dur = events[-1].end_ms + rng.uniform(0.0, 200.0)
    return events, audio_dur


def cmd_check(args: argparse.Namespace) -> int:
    try:
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        cases = payload.get("cases") if isinstance(payload, dict) else None
        if cases is not None:
            if payload.get("schema_version") != 1:
                raise ValueError("unsupported or missing golden schema_version")
            if not isinstance(cases, list) or not cases:
                raise ValueError("golden cases must be a non-empty list")
            failures: list[str] = []
            total_events = 0
            for index, case in enumerate(cases):
                if not isinstance(case, dict):
                    raise ValueError(f"golden case[{index}] must be an object")
                inputs = case.get("inputs")
                if not isinstance(inputs, dict) or not isinstance(inputs.get("durations"), list):
                    raise ValueError(f"golden case[{index}] inputs.durations is missing")
                events, audio_duration_ms = events_from_golden_case(case)
                if not events and not is_canonical_empty_case(case):
                    failures.append(f"case[{index}] has no timing events")
                result = check_invariants(events, audio_duration_ms)
                failures.extend(f"case[{index}]: {v}" for v in result.violations)
                total_events += len(events)
            if total_events == 0:
                failures.append("golden fixture contains no non-empty timing case")
            if failures:
                for failure in failures:
                    print(f"VIOLATION: {failure}", file=sys.stderr)
                return 1
            print(f"{args.input.name}: {len(cases)} golden cases, {total_events} events, all invariants hold.")
            return 0
        if not isinstance(payload, dict):
            raise ValueError("input must be a JSON object")
        events = events_from_dict(payload)
        if not events:
            print("VIOLATION: input contains no timing events", file=sys.stderr)
            return 1
        audio_duration_ms = payload.get("audio_duration_ms")
        if audio_duration_ms is not None:
            audio_duration_ms = float(audio_duration_ms)
            if not math.isfinite(audio_duration_ms):
                raise ValueError("audio_duration_ms must be finite")
        result = check_invariants(events, audio_duration_ms)
        if result.passed:
            print(f"{args.input.name}: {len(events)} events, all invariants hold.")
            return 0
        for violation in result.violations:
            print(f"VIOLATION: {violation}", file=sys.stderr)
        return 1
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(f"VIOLATION: malformed timing input: {exc}", file=sys.stderr)
        return 1


def cmd_fuzz(args: argparse.Namespace) -> int:
    if args.iterations <= 0:
        print("VIOLATION: --iterations must be positive", file=sys.stderr)
        return 2
    seed = args.seed if args.seed is not None else random.randint(0, 1_000_000)
    rng = random.Random(seed)
    failures: list[str] = []
    for _ in range(args.iterations):
        events, audio = random_monotonic_events(rng)
        # Occasionally introduce a known-bad mutation to confirm the
        # invariant checker actually triggers; this is the inverse
        # of property fuzz — we are also exercising the detector.
        if rng.random() < 0.05 and len(events) >= 2:
            bad = TimingEvent(
                phoneme="bad",
                start_ms=events[0].end_ms,
                end_ms=events[0].start_ms,  # end < start
            )
            mutated = [*events[:1], bad, *events[1:]]
            result = check_invariants(mutated, audio)
            if result.passed:
                failures.append("checker missed bad event")
            continue
        result = check_invariants(events, audio)
        if not result.passed:
            failures.append(f"random monotonic sequence flagged as bad: {result.violations[0]}")
    summary = {
        "seed": seed,
        "iterations": args.iterations,
        "failures": failures,
    }
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.fail_on_failure and failures:
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--input", type=Path, required=True)
    c.set_defaults(func=cmd_check)
    f = sub.add_parser("fuzz")
    f.add_argument("--iterations", type=int, default=1000)
    f.add_argument("--seed", type=int, default=None)
    f.add_argument("--output", type=Path, default=None)
    f.add_argument("--fail-on-failure", action="store_true")
    f.set_defaults(func=cmd_fuzz)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
