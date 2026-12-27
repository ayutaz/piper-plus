"""Tests for tools/benchmark/ab_test.py (randomized AB listening test).

No TTS model is needed: the samples are short synthetic WAVs.

Run:
    uv run python -m pytest tools/benchmark/test_ab_test.py -v
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import subprocess
import sys
import wave
from pathlib import Path

import pytest


BENCHMARK_DIR = Path(__file__).resolve().parent
SCRIPT_PATH = BENCHMARK_DIR / "ab_test.py"


def _load():
    spec = importlib.util.spec_from_file_location("ab_test", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def ab():
    return _load()


def _write_wav(path: Path, n_frames: int = 220) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(22050)
        wav.writeframes(b"\x00\x01" * n_frames)


def _systems(languages=("ja", "en"), n_items=10):
    systems = {}
    for name in ("base", "cand"):
        systems[name] = {
            f"{lang}/{i:03d}": {"path": f"{name}/{lang}/{i:03d}.wav", "language": lang}
            for lang in languages
            for i in range(n_items)
        }
    return systems


# ---------------------------------------------------------------------------
# assign_trials
# ---------------------------------------------------------------------------


def test_assign_is_reproducible_with_same_seed(ab):
    first = ab.assign_trials(_systems(), "base", "cand", raters=3, seed=7)
    second = ab.assign_trials(_systems(), "base", "cand", raters=3, seed=7)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_assign_changes_order_with_different_seed(ab):
    first = ab.assign_trials(_systems(), "base", "cand", raters=2, seed=1)
    second = ab.assign_trials(_systems(), "base", "cand", raters=2, seed=2)
    order = [(t["rater_id"], t["item_id"], t["left"]) for t in first["trials"]]
    other = [(t["rater_id"], t["item_id"], t["left"]) for t in second["trials"]]
    assert order != other


def test_assign_plan_shape(ab):
    plan = ab.assign_trials(_systems(), "base", "cand", raters=["r1", "r2"], seed=3)
    assert plan["kind"] == "ab_plan"
    assert plan["schema_version"] == 1
    assert plan["seed"] == 3
    assert plan["system_a"] == "base"
    assert plan["system_b"] == "cand"
    assert plan["raters"] == ["r1", "r2"]
    assert plan["unpaired_items"] == []
    assert len(plan["trials"]) == 2 * 20
    trial_ids = [t["trial_id"] for t in plan["trials"]]
    assert len(set(trial_ids)) == len(trial_ids)
    for trial in plan["trials"]:
        assert {trial["left"], trial["right"]} == {"base", "cand"}
        assert trial["left_path"].startswith(trial["left"] + "/")
        assert trial["right_path"].startswith(trial["right"] + "/")
        assert trial["language"] == trial["item_id"].split("/")[0]
    # Every rater hears every item once, in a rater-specific order.
    for rater in ("r1", "r2"):
        rows = [t for t in plan["trials"] if t["rater_id"] == rater]
        assert sorted(t["item_id"] for t in rows) == sorted(_systems()["base"])
        assert [t["order_index"] for t in rows] == list(range(20))
    r1 = [t["item_id"] for t in plan["trials"] if t["rater_id"] == "r1"]
    r2 = [t["item_id"] for t in plan["trials"] if t["rater_id"] == "r2"]
    assert r1 != r2


def test_assign_integer_raters_get_generated_ids(ab):
    plan = ab.assign_trials(_systems(), "base", "cand", raters=2, seed=0)
    assert plan["raters"] == ["rater-01", "rater-02"]


def test_assign_balances_left_right_per_language_and_rater(ab):
    plan = ab.assign_trials(
        _systems(languages=("ja", "en", "zh"), n_items=20),
        "base",
        "cand",
        raters=4,
        seed=11,
    )
    for rater in plan["raters"]:
        for lang in ("ja", "en", "zh"):
            rows = [
                t
                for t in plan["trials"]
                if t["rater_id"] == rater and t["language"] == lang
            ]
            a_left = sum(t["left"] == "base" for t in rows)
            # Balanced assignment: exactly half (20 items) on each side.
            assert a_left == len(rows) // 2


def test_assign_records_unpaired_items_instead_of_dropping(ab):
    systems = _systems(n_items=3)
    del systems["cand"]["ja/001"]
    systems["cand"]["en/999"] = {"path": "cand/en/999.wav", "language": "en"}
    plan = ab.assign_trials(systems, "base", "cand", raters=1, seed=0)
    assert plan["unpaired_items"] == [
        {"item_id": "en/999", "present_in": ["cand"]},
        {"item_id": "ja/001", "present_in": ["base"]},
    ]
    assert {t["item_id"] for t in plan["trials"]} == set(systems["base"]) - {"ja/001"}


def test_assign_rejects_unknown_or_identical_systems(ab):
    with pytest.raises(ValueError):
        ab.assign_trials(_systems(), "base", "missing", raters=1, seed=0)
    with pytest.raises(ValueError):
        ab.assign_trials(_systems(), "base", "base", raters=1, seed=0)
    with pytest.raises(ValueError):
        ab.assign_trials(_systems(), "base", "cand", raters=0, seed=0)


def test_assign_rejects_language_disagreement(ab):
    systems = _systems(n_items=1)
    systems["cand"]["ja/000"]["language"] = "en"
    with pytest.raises(ValueError, match="language"):
        ab.assign_trials(systems, "base", "cand", raters=1, seed=0)


# ---------------------------------------------------------------------------
# aggregate_responses
# ---------------------------------------------------------------------------


def _plan(ab):
    return ab.assign_trials(
        _systems(languages=("ja", "en"), n_items=4), "base", "cand", raters=1, seed=5
    )


def _choose(trial, system):
    return "left" if trial["left"] == system else "right"


def test_aggregate_maps_left_right_back_to_systems(ab):
    plan = _plan(ab)
    responses = [
        {
            "rater_id": t["rater_id"],
            "trial_id": t["trial_id"],
            "choice": _choose(t, "cand"),
        }
        for t in plan["trials"]
    ]
    summary = ab.aggregate_responses(plan, responses)
    assert summary["kind"] == "ab_summary"
    overall = summary["overall"]
    assert overall["n_trials"] == 8
    assert overall["n_answered"] == 8
    assert overall["wins_a"] == 0
    assert overall["wins_b"] == 8
    assert overall["ties"] == 0
    assert overall["missing"] == 0
    assert overall["invalid"] == 0
    assert overall["preference_a"] == 0.0
    # Two-sided sign test, 8 of 8: p = 2 * 0.5**8.
    assert math.isclose(overall["p_value"], 2 * 0.5**8)
    assert set(summary["by_language"]) == {"ja", "en"}
    assert summary["by_language"]["ja"]["wins_b"] == 4


def test_aggregate_detects_single_language_preference(ab):
    plan = _plan(ab)
    responses = [
        {
            "rater_id": t["rater_id"],
            "trial_id": t["trial_id"],
            "choice": _choose(t, "base" if t["language"] == "ja" else "cand"),
        }
        for t in plan["trials"]
    ]
    summary = ab.aggregate_responses(plan, responses)
    assert summary["by_language"]["ja"]["preference_a"] == 1.0
    assert summary["by_language"]["en"]["preference_a"] == 0.0
    assert summary["overall"]["preference_a"] == 0.5


def test_aggregate_missing_is_counted_not_scored(ab):
    plan = _plan(ab)
    answered = plan["trials"][:3]
    responses = [
        {"rater_id": t["rater_id"], "trial_id": t["trial_id"], "choice": "tie"}
        for t in answered
    ]
    summary = ab.aggregate_responses(plan, responses)
    overall = summary["overall"]
    assert overall["n_trials"] == 8
    assert overall["n_answered"] == 3
    assert overall["ties"] == 3
    assert overall["missing"] == 5
    assert overall["wins_a"] == 0 and overall["wins_b"] == 0
    # Only ties: no preference can be computed, so null instead of 0 or 0.5.
    assert overall["preference_a"] is None
    assert overall["p_value"] is None


def test_aggregate_without_any_response_is_all_missing(ab):
    plan = _plan(ab)
    summary = ab.aggregate_responses(plan, [])
    for block in (summary["overall"], *summary["by_language"].values()):
        assert block["n_answered"] == 0
        assert block["missing"] == block["n_trials"]
        assert block["preference_a"] is None
        assert block["p_value"] is None


def test_aggregate_invalid_responses_are_counted_separately(ab):
    plan = _plan(ab)
    t0, t1, t2, t3 = plan["trials"][:4]
    responses = [
        {"rater_id": t0["rater_id"], "trial_id": t0["trial_id"], "choice": "maybe"},
        {"rater_id": "someone-else", "trial_id": t1["trial_id"], "choice": "left"},
        {"rater_id": t2["rater_id"], "trial_id": "no-such-trial", "choice": "left"},
        {"rater_id": t3["rater_id"], "trial_id": t3["trial_id"], "choice": "left"},
        {"rater_id": t3["rater_id"], "trial_id": t3["trial_id"], "choice": "right"},
    ]
    summary = ab.aggregate_responses(plan, responses)
    overall = summary["overall"]
    # Unknown choice, rater mismatch, unknown trial and both duplicate answers
    # are invalid. The unknown trial belongs to no language, so it is counted
    # only in the overall block (and in unknown_trial_responses).
    assert overall["invalid"] == 5
    assert sum(b["invalid"] for b in summary["by_language"].values()) == 4
    assert overall["n_answered"] == 0
    assert overall["missing"] == 8
    assert summary["unknown_trial_responses"] == 1
    reasons = sorted(item["reason"] for item in summary["invalid_responses"])
    assert reasons == [
        "duplicate_response",
        "duplicate_response",
        "rater_mismatch",
        "unknown_choice",
        "unknown_trial",
    ]


def test_aggregate_choice_is_case_insensitive(ab):
    plan = _plan(ab)
    t0, t1 = plan["trials"][:2]
    responses = [
        {"rater_id": t0["rater_id"], "trial_id": t0["trial_id"], "choice": " LEFT "},
        {"rater_id": t1["rater_id"], "trial_id": t1["trial_id"], "choice": "Tie"},
    ]
    summary = ab.aggregate_responses(plan, responses)
    assert summary["overall"]["n_answered"] == 2
    assert summary["overall"]["invalid"] == 0


def test_sign_test_p_value(ab):
    assert ab.sign_test_p_value(0, 0) is None
    assert ab.sign_test_p_value(5, 5) == 1.0
    assert math.isclose(ab.sign_test_p_value(9, 1), 22 / 1024)
    assert math.isclose(ab.sign_test_p_value(1, 9), 22 / 1024)
    assert math.isclose(ab.sign_test_p_value(10, 0), 2 / 1024)


# ---------------------------------------------------------------------------
# Response loading and CLI
# ---------------------------------------------------------------------------


def test_load_responses_csv_and_json(ab, tmp_path):
    csv_path = tmp_path / "r.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["rater_id", "trial_id", "choice"])
        writer.writeheader()
        writer.writerow({"rater_id": "r1", "trial_id": "t1", "choice": "left"})
        writer.writerow({"rater_id": "r1", "trial_id": "t2", "choice": ""})
    list_path = tmp_path / "r.json"
    list_path.write_text(
        json.dumps([{"rater_id": "r2", "trial_id": "t1", "choice": "tie"}]),
        encoding="utf-8",
    )
    obj_path = tmp_path / "r2.json"
    obj_path.write_text(
        json.dumps(
            {"responses": [{"rater_id": "r3", "trial_id": "t1", "choice": "right"}]}
        ),
        encoding="utf-8",
    )
    rows = ab.load_responses([csv_path, list_path, obj_path])
    # A blank choice in the template is an unanswered trial, not a response.
    assert rows == [
        {"rater_id": "r1", "trial_id": "t1", "choice": "left"},
        {"rater_id": "r2", "trial_id": "t1", "choice": "tie"},
        {"rater_id": "r3", "trial_id": "t1", "choice": "right"},
    ]


def test_scan_samples_dir_builds_item_ids(ab, tmp_path):
    _write_wav(tmp_path / "base" / "ja" / "001.wav")
    _write_wav(tmp_path / "base" / "en" / "002.wav")
    _write_wav(tmp_path / "cand" / "ja" / "001.wav")
    systems = ab.scan_samples_dir(tmp_path)
    assert set(systems) == {"base", "cand"}
    assert systems["base"]["ja/001"]["language"] == "ja"
    assert systems["base"]["en/002"]["path"] == str(
        tmp_path / "base" / "en" / "002.wav"
    )


def test_cli_assign_then_aggregate(tmp_path):
    samples = tmp_path / "samples"
    for system in ("base", "cand"):
        for lang in ("ja", "en"):
            for i in range(2):
                _write_wav(samples / system / lang / f"{i:03d}.wav")
    plan_path = tmp_path / "plan.json"
    template = tmp_path / "responses.csv"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "assign",
            "--samples-dir",
            str(samples),
            "--system-a",
            "base",
            "--system-b",
            "cand",
            "--raters",
            "2",
            "--seed",
            "42",
            "--output",
            str(plan_path),
            "--response-template",
            str(template),
        ],
        check=True,
    )
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert len(plan["trials"]) == 2 * 4
    with template.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert list(rows[0]) == [
        "rater_id",
        "trial_id",
        "left_path",
        "right_path",
        "choice",
    ]
    assert len(rows) == 8
    assert all(row["choice"] == "" for row in rows)
    # Answer half of the trials; the rest stay blank (missing).
    for row in rows[:4]:
        row["choice"] = "right"
    with template.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary_path = tmp_path / "summary.json"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "aggregate",
            "--plan",
            str(plan_path),
            "--responses",
            str(template),
            "--output",
            str(summary_path),
        ],
        check=True,
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["kind"] == "ab_summary"
    assert summary["overall"]["n_answered"] == 4
    assert summary["overall"]["missing"] == 4
    assert summary["overall"]["wins_a"] + summary["overall"]["wins_b"] == 4
