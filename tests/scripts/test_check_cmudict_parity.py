"""Unit tests for scripts/check_cmudict_parity.py (Issue #1076).

The gate compares the CMU dictionary JSON every non-Python runtime reads
(``src/rust/piper-plus-g2p/data/cmudict_data.json``) with the first
pronunciation of each word in NLTK's cmudict, which the Python English G2P
uses (``cmudict.dict()[word][0]``). These tests feed small dicts; they touch
neither the network nor the real NLTK data.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_cmudict_parity.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_cmudict_parity", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_cmudict_parity"] = module
    spec.loader.exec_module(module)
    return module


gate = _load()


# --- first_pronunciations -----------------------------------------------------


def test_first_pronunciation_is_joined_with_single_spaces() -> None:
    nltk_dict = {
        "tomato": [
            ["T", "AH0", "M", "EY1", "T", "OW2"],
            ["T", "AH0", "M", "AA1", "T", "OW2"],
        ],
        "a.": [["EY1"]],
    }
    assert gate.first_pronunciations(nltk_dict) == {
        "tomato": "T AH0 M EY1 T OW2",
        "a.": "EY1",
    }


def test_word_without_pronunciation_is_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        gate.first_pronunciations({"ghost": []})


# --- compare ----------------------------------------------------------------


def test_identical_dicts_match() -> None:
    report = gate.compare({"a": "AH0", "b.": "B IY1"}, {"a": "AH0", "b.": "B IY1"})
    assert report.ok
    assert report.words == 2
    assert report.only_canonical == []
    assert report.only_reference == []
    assert report.mismatched == []


def test_word_only_in_canonical_fails() -> None:
    report = gate.compare({"a": "AH0", "zzz": "Z IY1"}, {"a": "AH0"})
    assert not report.ok
    assert report.only_canonical == ["zzz"]


def test_word_only_in_reference_fails() -> None:
    report = gate.compare({"a": "AH0"}, {"a": "AH0", "zzz": "Z IY1"})
    assert not report.ok
    assert report.only_reference == ["zzz"]


def test_different_pronunciation_fails() -> None:
    report = gate.compare({"a": "EY1"}, {"a": "AH0"})
    assert not report.ok
    assert report.mismatched == [("a", "EY1", "AH0")]


def test_matching_only_the_second_pronunciation_fails() -> None:
    """The JSON must hold the FIRST pronunciation, the one Python reads."""
    reference = gate.first_pronunciations({"a": [["AH0"], ["EY1"]]})
    report = gate.compare({"a": "EY1"}, reference)
    assert not report.ok
    assert report.mismatched == [("a", "EY1", "AH0")]


def test_whitespace_is_not_normalised() -> None:
    """A double space or a trailing space is a different string for a runtime
    that splits on a single space, so the gate compares exactly."""
    report = gate.compare({"a": "AH0  B"}, {"a": "AH0 B"})
    assert not report.ok


def test_key_case_is_not_folded() -> None:
    """NLTK lowercases the key; an uppercase JSON key is a different word."""
    report = gate.compare({"A": "AH0"}, {"a": "AH0"})
    assert not report.ok
    assert report.only_canonical == ["A"]
    assert report.only_reference == ["a"]


def test_empty_dicts_are_not_a_pass() -> None:
    """Anti-vacuity: comparing nothing must not print OK."""
    report = gate.compare({}, {})
    assert not report.ok


# --- load_canonical -----------------------------------------------------------


def test_load_canonical_rejects_non_string_values(tmp_path: Path) -> None:
    path = tmp_path / "cmudict_data.json"
    path.write_text(json.dumps({"a": ["AH0"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="string"):
        gate.load_canonical(path)


def test_load_canonical_reads_word_to_string(tmp_path: Path) -> None:
    path = tmp_path / "cmudict_data.json"
    path.write_text(json.dumps({"a": "AH0"}), encoding="utf-8")
    assert gate.load_canonical(path) == {"a": "AH0"}


# --- main ---------------------------------------------------------------------


def _write_canonical(tmp_path: Path, data: dict[str, str]) -> Path:
    path = tmp_path / "cmudict_data.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_main_ok_prints_word_count(tmp_path, monkeypatch, capsys) -> None:
    canonical = _write_canonical(tmp_path, {"a": "AH0", "b": "B IY1"})
    monkeypatch.setattr(
        gate,
        "load_nltk_cmudict",
        lambda: {"a": [["AH0"], ["EY1"]], "b": [["B", "IY1"]]},
    )
    assert gate.main(["--canonical", str(canonical)]) == 0
    out = capsys.readouterr().out
    assert "2 words" in out


def test_main_mismatch_reports_error_and_exits_1(tmp_path, monkeypatch, capsys) -> None:
    canonical = _write_canonical(tmp_path, {"a": "EY1", "only": "OW1 N L IY0"})
    monkeypatch.setattr(
        gate, "load_nltk_cmudict", lambda: {"a": [["AH0"], ["EY1"]], "extra": [["EH1"]]}
    )
    assert gate.main(["--canonical", str(canonical)]) == 1
    out = capsys.readouterr().out
    assert "::error" in out
    assert "only" in out and "extra" in out
    assert "EY1" in out and "AH0" in out


def test_main_limits_listed_examples(tmp_path, monkeypatch, capsys) -> None:
    words = {f"w{i}": "AH0" for i in range(50)}
    canonical = _write_canonical(tmp_path, words)
    monkeypatch.setattr(
        gate, "load_nltk_cmudict", lambda: {w: [["EH1"]] for w in words}
    )
    assert gate.main(["--canonical", str(canonical), "--max-examples", "3"]) == 1
    out = capsys.readouterr().out
    assert "50" in out
    assert out.count("w") < 50


def test_main_missing_nltk_data_points_at_fetch_script(
    tmp_path, monkeypatch, capsys
) -> None:
    canonical = _write_canonical(tmp_path, {"a": "AH0"})

    def missing():
        raise LookupError("Resource cmudict not found.")

    monkeypatch.setattr(gate, "load_nltk_cmudict", missing)
    assert gate.main(["--canonical", str(canonical)]) == 1
    out = capsys.readouterr().out
    assert "::error" in out
    assert "scripts/fetch_nltk_data.py" in out
    assert "NLTK_DATA" in out


def test_gate_never_downloads() -> None:
    """The gate reads NLTK data; fetching it is fetch_nltk_data.py's job."""
    source = SCRIPT_PATH.read_text(encoding="utf-8")
    assert "nltk.download" not in source
    assert "download(" not in source


def test_reads_a_fake_nltk_data_dir(tmp_path) -> None:
    """End to end against the real NLTK reader, fed a three-word corpus."""
    pytest.importorskip("nltk")
    corpus = tmp_path / "nltk_data" / "corpora" / "cmudict"
    corpus.mkdir(parents=True)
    (corpus / "cmudict").write_text(
        "A 1 AH0\nA. 1 EY1\nA 2 EY1\nTOMATO 1 T AH0 M EY1 T OW2\n"
        "TOMATO 2 T AH0 M AA1 T OW2\n",
        encoding="latin-1",
    )
    canonical = _write_canonical(
        tmp_path, {"a": "AH0", "a.": "EY1", "tomato": "T AH0 M EY1 T OW2"}
    )
    env = {"NLTK_DATA": str(tmp_path / "nltk_data"), "PATH": "", "HOME": str(tmp_path)}
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--canonical", str(canonical)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "3 words" in proc.stdout

    canonical.write_text(
        json.dumps({"a": "EY1", "a.": "EY1", "tomato": "T AH0 M EY1 T OW2"})
    )
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--canonical", str(canonical)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 1
    assert "::error" in proc.stdout
