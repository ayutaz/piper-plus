#!/usr/bin/env python3
"""Randomized AB listening test: trial assignment and response aggregation.

The AB preference result is reported apart from the objective metrics
(``compute_metrics.py`` / ``scripts/audio_quality_metrics.py``): it is a
human judgement and its JSON (``kind: ab_summary``) is never merged into a
metrics file.

``assign`` pairs the samples two systems produced for the same item
(``{samples_dir}/{system}/{lang}/{text_id}.wav``, item ID ``{lang}/{text_id}``)
and writes a plan. Each rater hears every paired item once, in a
rater-specific random order, and the side (left / right) each system is
played on is randomized with an equal split per rater and language. The plan
depends only on the inputs and ``--seed``, so the same command reproduces the
same plan byte for byte.

``aggregate`` maps each ``left`` / ``right`` / ``tie`` answer back to the
system and counts, per language and overall, wins, ties, missing answers and
invalid answers. A missing answer is never scored as a tie or a loss, and a
preference or p-value that cannot be computed is ``null``, not ``0``.

Usage:
    python tools/benchmark/ab_test.py assign \\
        --samples-dir /tmp/mos_samples --system-a base --system-b candidate \\
        --raters 10 --seed 1441 --output ab_plan.json \\
        --response-template ab_responses.csv

    python tools/benchmark/ab_test.py aggregate \\
        --plan ab_plan.json --responses ab_responses.csv \\
        --output ab_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
VALID_CHOICES = ("left", "right", "tie")
TEMPLATE_FIELDS = ("rater_id", "trial_id", "left_path", "right_path", "choice")


# ---------------------------------------------------------------------------
# Assignment
# ---------------------------------------------------------------------------


def _rater_ids(raters: list[str] | int) -> list[str]:
    if isinstance(raters, bool):
        raise ValueError("raters must be a positive integer or a list of IDs")
    if isinstance(raters, int):
        if raters < 1:
            raise ValueError("at least one rater is required")
        width = max(2, len(str(raters)))
        return [f"rater-{index:0{width}d}" for index in range(1, raters + 1)]
    ids = [str(rater) for rater in raters]
    if not ids:
        raise ValueError("at least one rater is required")
    if len(set(ids)) != len(ids) or any(not rater for rater in ids):
        raise ValueError("rater IDs must be unique non-empty strings")
    return ids


def assign_trials(
    systems: dict[str, dict[str, dict]],
    system_a: str,
    system_b: str,
    raters: list[str] | int,
    seed: int,
) -> dict[str, Any]:
    """Build a reproducible randomized AB plan.

    Only items both systems produced become trials; an item one system lacks
    is listed in ``unpaired_items`` instead of being dropped silently.
    """
    if system_a == system_b:
        raise ValueError("system_a and system_b must differ")
    for name in (system_a, system_b):
        if name not in systems:
            raise ValueError(f"unknown system: {name}")
    rater_ids = _rater_ids(raters)
    items_a = systems[system_a]
    items_b = systems[system_b]
    paired = sorted(set(items_a) & set(items_b))
    unpaired = [
        {
            "item_id": item_id,
            "present_in": [system_a] if item_id in items_a else [system_b],
        }
        for item_id in sorted(set(items_a) ^ set(items_b))
    ]
    if not paired:
        raise ValueError("the two systems share no item to compare")
    languages: dict[str, str] = {}
    for item_id in paired:
        lang_a = str(items_a[item_id].get("language", ""))
        lang_b = str(items_b[item_id].get("language", ""))
        if lang_a != lang_b:
            raise ValueError(
                f"language disagrees for {item_id}: {system_a}={lang_a!r}, "
                f"{system_b}={lang_b!r}"
            )
        languages[item_id] = lang_a

    trials: list[dict[str, Any]] = []
    for rater_id in rater_ids:
        # A string seed is hashed deterministically (random seed version 2),
        # so each rater's stream is reproducible and independent.
        rng = random.Random(f"ab-plan:{seed}:{rater_id}")
        # Equal left/right split per language: half the items play system A
        # on the left. An odd count gives the extra item to a random side.
        a_on_left: dict[str, bool] = {}
        for language in sorted(set(languages.values())):
            items = [item for item in paired if languages[item] == language]
            n_left = len(items) // 2
            if len(items) % 2:
                n_left += rng.randrange(2)
            sides = [True] * n_left + [False] * (len(items) - n_left)
            rng.shuffle(sides)
            a_on_left.update(zip(items, sides, strict=True))
        order = list(paired)
        rng.shuffle(order)
        for order_index, item_id in enumerate(order):
            left, right = (
                (system_a, system_b) if a_on_left[item_id] else (system_b, system_a)
            )
            trials.append(
                {
                    "trial_id": f"{rater_id}-{order_index:04d}",
                    "rater_id": rater_id,
                    "item_id": item_id,
                    "language": languages[item_id],
                    "order_index": order_index,
                    "left": left,
                    "right": right,
                    "left_path": str(systems[left][item_id].get("path", "")),
                    "right_path": str(systems[right][item_id].get("path", "")),
                }
            )
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "ab_plan",
        "seed": seed,
        "system_a": system_a,
        "system_b": system_b,
        "raters": rater_ids,
        "unpaired_items": unpaired,
        "trials": trials,
    }


def scan_samples_dir(samples_dir: Path) -> dict[str, dict[str, dict]]:
    """Map ``{samples_dir}/{system}/{lang}/{text_id}.wav`` to systems/items."""
    systems: dict[str, dict[str, dict]] = {}
    for wav in sorted(samples_dir.glob("*/*/*.wav")):
        system = wav.parent.parent.name
        language = wav.parent.name
        systems.setdefault(system, {})[f"{language}/{wav.stem}"] = {
            "path": str(wav),
            "language": language,
        }
    return systems


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def sign_test_p_value(wins_a: int, wins_b: int) -> float | None:
    """Exact two-sided sign test (binomial, p=0.5), ties excluded.

    Returns ``None`` when there is no decisive answer.
    """
    n = wins_a + wins_b
    if n == 0:
        return None
    k = min(wins_a, wins_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def _empty_block() -> dict[str, Any]:
    return {
        "n_trials": 0,
        "n_answered": 0,
        "wins_a": 0,
        "wins_b": 0,
        "ties": 0,
        "missing": 0,
        "invalid": 0,
    }


def _finish(block: dict[str, Any]) -> dict[str, Any]:
    decisive = block["wins_a"] + block["wins_b"]
    block["preference_a"] = None if decisive == 0 else block["wins_a"] / decisive
    block["p_value"] = sign_test_p_value(block["wins_a"], block["wins_b"])
    return block


def aggregate_responses(
    plan: dict[str, Any], responses: list[dict[str, Any]]
) -> dict[str, Any]:
    """Count AB answers per language and overall.

    * ``missing``: trials with no valid answer. Not a tie and not a loss.
    * ``invalid``: an unknown choice, a trial ID not in the plan, a rater
      other than the one the trial was assigned to, or more than one answer
      for the same trial (every duplicate is invalid and the trial is then
      missing, since the intended answer is unknown).
    """
    if plan.get("kind") != "ab_plan":
        raise ValueError("plan is not an ab_plan")
    system_a = plan["system_a"]
    system_b = plan["system_b"]
    trials = {trial["trial_id"]: trial for trial in plan["trials"]}

    invalid: list[dict[str, Any]] = []
    by_trial: dict[str, list[tuple[int, dict[str, Any], str]]] = {}
    for index, response in enumerate(responses):
        trial_id = str(response.get("trial_id", ""))
        trial = trials.get(trial_id)
        if trial is None:
            invalid.append(
                {"index": index, "trial_id": trial_id, "reason": "unknown_trial"}
            )
            continue
        if str(response.get("rater_id", "")) != trial["rater_id"]:
            invalid.append(
                {"index": index, "trial_id": trial_id, "reason": "rater_mismatch"}
            )
            continue
        choice = str(response.get("choice", "")).strip().lower()
        if choice not in VALID_CHOICES:
            invalid.append(
                {"index": index, "trial_id": trial_id, "reason": "unknown_choice"}
            )
            continue
        by_trial.setdefault(trial_id, []).append((index, response, choice))

    answers: dict[str, str] = {}
    for trial_id, entries in by_trial.items():
        if len(entries) > 1:
            invalid.extend(
                {"index": index, "trial_id": trial_id, "reason": "duplicate_response"}
                for index, _, _ in entries
            )
            continue
        answers[trial_id] = entries[0][2]

    overall = _empty_block()
    by_language: dict[str, dict[str, Any]] = {}
    for trial_id, trial in trials.items():
        block = by_language.setdefault(trial["language"], _empty_block())
        for target in (block, overall):
            target["n_trials"] += 1
        choice = answers.get(trial_id)
        if choice is None:
            key = "missing"
        elif choice == "tie":
            key = "ties"
        else:
            winner = trial[choice]
            key = "wins_a" if winner == system_a else "wins_b"
        for target in (block, overall):
            target[key] += 1
            if choice is not None:
                target["n_answered"] += 1
    unknown_trial = 0
    for entry in invalid:
        overall["invalid"] += 1
        trial = trials.get(entry["trial_id"])
        if trial is None:
            unknown_trial += 1
        else:
            by_language[trial["language"]]["invalid"] += 1

    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "ab_summary",
        "seed": plan.get("seed"),
        "system_a": system_a,
        "system_b": system_b,
        "raters": plan.get("raters", []),
        "unpaired_items": plan.get("unpaired_items", []),
        "test": "exact two-sided sign test, ties excluded",
        "overall": _finish(overall),
        "by_language": {
            language: _finish(block) for language, block in sorted(by_language.items())
        },
        "unknown_trial_responses": unknown_trial,
        "invalid_responses": sorted(invalid, key=lambda entry: entry["index"]),
    }


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------


def _normalize_response(raw: dict[str, Any]) -> dict[str, str] | None:
    choice = str(raw.get("choice") or "").strip()
    if not choice:
        # A blank template row is an unanswered trial, not a response.
        return None
    return {
        "rater_id": str(raw.get("rater_id") or "").strip(),
        "trial_id": str(raw.get("trial_id") or "").strip(),
        "choice": choice,
    }


def load_responses(paths: list[Path]) -> list[dict[str, str]]:
    """Read responses from CSV (``rater_id,trial_id,choice``) or JSON files."""
    rows: list[dict[str, str]] = []
    for path in paths:
        if path.suffix.lower() == ".csv":
            with path.open(encoding="utf-8", newline="") as stream:
                raw_rows = list(csv.DictReader(stream))
        else:
            data = json.loads(path.read_text(encoding="utf-8"))
            raw_rows = data.get("responses", []) if isinstance(data, dict) else data
            if not isinstance(raw_rows, list):
                raise ValueError(f"{path}: responses must be a list")
        for raw in raw_rows:
            if not isinstance(raw, dict):
                raise ValueError(f"{path}: each response must be an object")
            normalized = _normalize_response(raw)
            if normalized is not None:
                rows.append(normalized)
    return rows


def write_response_template(plan: dict[str, Any], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(TEMPLATE_FIELDS))
        writer.writeheader()
        for trial in plan["trials"]:
            writer.writerow(
                {
                    "rater_id": trial["rater_id"],
                    "trial_id": trial["trial_id"],
                    "left_path": trial["left_path"],
                    "right_path": trial["right_path"],
                    "choice": "",
                }
            )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def cmd_assign(args: argparse.Namespace) -> int:
    systems = scan_samples_dir(args.samples_dir)
    plan = assign_trials(
        systems, args.system_a, args.system_b, raters=args.raters, seed=args.seed
    )
    _write_json(args.output, plan)
    if args.response_template:
        write_response_template(plan, args.response_template)
    print(
        f"Assigned {len(plan['trials'])} trials for {len(plan['raters'])} raters "
        f"({len(plan['unpaired_items'])} unpaired items) to {args.output}"
    )
    return 0


def cmd_aggregate(args: argparse.Namespace) -> int:
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    summary = aggregate_responses(plan, load_responses(args.responses))
    _write_json(args.output, summary)
    overall = summary["overall"]
    print(
        f"AB summary: answered {overall['n_answered']}/{overall['n_trials']}, "
        f"missing {overall['missing']}, invalid {overall['invalid']} -> {args.output}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    assign = sub.add_parser("assign", help="write a randomized AB plan")
    assign.add_argument("--samples-dir", type=Path, required=True)
    assign.add_argument("--system-a", required=True)
    assign.add_argument("--system-b", required=True)
    assign.add_argument("--raters", type=int, required=True)
    assign.add_argument("--seed", type=int, required=True)
    assign.add_argument("--output", type=Path, required=True)
    assign.add_argument("--response-template", type=Path, default=None)
    assign.set_defaults(func=cmd_assign)

    aggregate = sub.add_parser("aggregate", help="aggregate AB responses")
    aggregate.add_argument("--plan", type=Path, required=True)
    aggregate.add_argument("--responses", type=Path, nargs="+", required=True)
    aggregate.add_argument("--output", type=Path, required=True)
    aggregate.set_defaults(func=cmd_aggregate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
