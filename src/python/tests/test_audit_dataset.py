"""Tests for ``piper_train.tools.audit_dataset`` (issue #1450).

The audit reads a dataset manifest and its audio, never writes to them, and
writes one record per utterance (decision candidate, reasons, measurements,
missing measurements, tool revision) plus a summary. These tests build small
synthetic fixtures with numpy (normal / band-limited / silent / clipped /
noisy / duplicate / broken / missing / too short) and check the decisions and
that the same input gives byte-identical output.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from piper_train.tools import audit_dataset as audit


pytestmark = pytest.mark.unit

SR = 22050


# ---------------------------------------------------------------------------
# Synthetic audio
# ---------------------------------------------------------------------------


def _speech_like(seed: int = 0, seconds: float = 1.6, f0: float = 150.0) -> np.ndarray:
    """Harmonic "vowels" with pauses and a faint noise floor.

    Harmonics fall off as 1/k up to Nyquist, so the 5.5-9 kHz band carries
    about 0.7 % of the energy (above the v9 gate's 0.05 %) and 99.9 % of the
    energy lies well above 6 kHz.
    """
    rng = np.random.default_rng(seed)
    n = int(SR * seconds)
    t = np.arange(n) / SR
    pitch = f0 * (1.0 + 0.03 * np.sin(2 * np.pi * 3.0 * t))
    phase = 2 * np.pi * np.cumsum(pitch) / SR
    voiced = np.zeros(n)
    for k in range(1, int((SR / 2) / (f0 * 1.05))):
        voiced += np.sin(k * phase) / k
    # Three "syllables" separated by pauses, with silence at both ends.
    env = np.zeros(n)
    for start, end in ((0.15, 0.55), (0.65, 1.05), (1.15, 1.45)):
        a, b = int(start * SR), int(end * SR)
        env[a:b] = np.hanning(b - a)
    signal = voiced * env
    signal = 0.5 * signal / np.max(np.abs(signal))
    signal += rng.normal(0.0, 1e-4, n)
    return signal.astype(np.float32)


def _lowpass(x: np.ndarray, cutoff_hz: float) -> np.ndarray:
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1.0 / SR)
    spec[freqs > cutoff_hz] = 0.0
    return np.fft.irfft(spec, n=len(x)).astype(np.float32)


def _write(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, SR, subtype="PCM_16")


def _row(utt_id: str, text: str, speaker: str, language: str, corpus: str) -> dict:
    return {
        "id": utt_id,
        "audio_path": f"wav/{utt_id}.wav",
        "text": text,
        "speaker": speaker,
        "language": language,
        "corpus": corpus,
    }


@pytest.fixture
def dataset(tmp_path: Path) -> dict:
    """A train manifest and an eval manifest over the same wav/ directory."""
    root = tmp_path / "data"
    wav = root / "wav"
    normal = _speech_like(seed=1)
    rng = np.random.default_rng(7)

    _write(wav / "normal.wav", normal)
    _write(wav / "normal_b.wav", _speech_like(seed=2, f0=210.0))
    _write(wav / "lowpass.wav", _lowpass(_speech_like(seed=3), 4000.0))
    _write(wav / "silent.wav", np.zeros(int(SR * 1.2), dtype=np.float32))
    _write(wav / "clipped.wav", np.clip(normal * 4.0, -1.0, 1.0))
    noisy = normal + rng.normal(0.0, 0.08, len(normal)).astype(np.float32)
    _write(wav / "noisy.wav", noisy.astype(np.float32))
    _write(wav / "dup_same_split.wav", normal)
    _write(wav / "short.wav", _speech_like(seed=4)[:500])
    (wav / "broken.wav").write_bytes(b"this is not a wav file")
    _write(wav / "eval_dup.wav", normal)
    _write(wav / "eval_new.wav", _speech_like(seed=5, f0=180.0))

    train_rows = [
        _row("normal", "Hello, world.", "spk_a", "en", "corpus_x"),
        _row("normal_b", "こんにちは。", "spk_b", "ja", "corpus_y"),
        _row("lowpass", "Band limited.", "spk_a", "en", "corpus_x"),
        _row("silent", "Nothing here.", "spk_a", "en", "corpus_x"),
        _row("clipped", "Too loud.", "spk_b", "ja", "corpus_y"),
        _row("noisy", "Noisy room.", "spk_b", "ja", "corpus_y"),
        _row("dup_same_split", "A copy.", "spk_a", "en", "corpus_x"),
        _row("short", "Hi.", "spk_a", "en", "corpus_x"),
        _row("broken", "Broken file.", "spk_b", "ja", "corpus_y"),
        _row("missing", "No file.", "spk_b", "ja", "corpus_y"),
    ]
    eval_rows = [
        _row("eval_dup", "Leaked audio.", "spk_c", "en", "corpus_x"),
        # Same sentence as "normal" after normalisation (case, punctuation).
        _row("eval_new", "hello world", "spk_a", "en", "corpus_x"),
    ]
    train = root / "train.jsonl"
    train.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows),
        encoding="utf-8",
    )
    evaluation = root / "eval.jsonl"
    evaluation.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in eval_rows),
        encoding="utf-8",
    )
    return {"root": root, "train": train, "eval": evaluation}


@pytest.fixture(autouse=True)
def _no_pyworld(monkeypatch):
    """Make the F0 extractor deterministic: absent unless a test installs one."""
    monkeypatch.setattr(
        audit, "_load_f0_extractor", lambda: (None, "pyworld_unavailable: test")
    )


def _run(dataset: dict, out_dir: Path, *extra: str) -> tuple[list[dict], dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / "audit.jsonl"
    summary = out_dir / "summary.json"
    code = audit.main(
        [
            "--manifest",
            f"train={dataset['train']}",
            "--manifest",
            f"eval={dataset['eval']}",
            "--output",
            str(output),
            "--summary",
            str(summary),
            *extra,
        ]
    )
    assert code == 0
    records = [json.loads(line) for line in output.read_text("utf-8").splitlines()]
    return records, json.loads(summary.read_text("utf-8"))


def _by_id(records: list[dict]) -> dict[str, dict]:
    return {r["id"]: r for r in records}


def _tree_digest(root: Path) -> dict[str, tuple[str, int]]:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root))] = (
                hashlib.sha256(p.read_bytes()).hexdigest(),
                p.stat().st_mtime_ns,
            )
    return out


# ---------------------------------------------------------------------------
# Measurements (pure functions)
# ---------------------------------------------------------------------------


def test_band_metrics_full_band_vs_lowpass():
    full = audit.band_metrics(_speech_like(seed=1), SR)
    low = audit.band_metrics(_lowpass(_speech_like(seed=1), 4000.0), SR)
    assert full["hi_ratio"] >= 0.0005
    assert full["fmax999_hz"] >= 6000.0
    assert low["hi_ratio"] < 0.0005
    assert low["fmax999_hz"] < 4100.0
    # fmax99 <= fmax999 by construction (cumulative energy).
    assert full["fmax99_hz"] <= full["fmax999_hz"]


def test_band_metrics_is_gain_invariant():
    x = _speech_like(seed=1)
    a = audit.band_metrics(x, SR)
    b = audit.band_metrics(x * 0.1, SR)
    assert a["hi_ratio"] == pytest.approx(b["hi_ratio"], rel=1e-6)
    assert a["fmax999_hz"] == pytest.approx(b["fmax999_hz"], abs=SR / 2048 + 1e-9)


def test_band_metrics_of_digital_silence_is_missing():
    assert audit.band_metrics(np.zeros(SR, dtype=np.float32), SR) is None


def test_clip_fraction_counts_runs_not_single_peaks():
    x = _speech_like(seed=1)
    peak_normalised = x / np.max(np.abs(x))  # one sample touches full scale
    assert audit.clip_fraction(peak_normalised, level=0.999, min_run=3) == 0.0
    clipped = np.clip(x * 4.0, -1.0, 1.0)
    assert audit.clip_fraction(clipped, level=0.999, min_run=3) > 0.01


def test_normalize_text_drops_case_punctuation_and_space():
    assert audit.normalize_text("Hello, world.") == audit.normalize_text("hello world")
    assert audit.normalize_text("ＡＢＣ！") == audit.normalize_text("abc")
    assert audit.normalize_text("。、 ") == ""


# ---------------------------------------------------------------------------
# End-to-end decisions
# ---------------------------------------------------------------------------


def test_decisions_and_reasons(dataset, tmp_path):
    records, _summary = _run(dataset, tmp_path / "out")
    r = _by_id(records)

    # "normal" is also a duplicate (see test_duplicates_by_purpose); these two
    # are unique and clean.
    assert r["normal_b"]["decision"] == "keep", r["normal_b"]["reasons"]
    assert r["normal_b"]["reasons"] == []
    assert r["eval_new"]["decision"] == "keep", r["eval_new"]["reasons"]

    assert r["lowpass"]["decision"] == "reject"
    assert "band_hi_ratio_low" in r["lowpass"]["reasons"]
    assert "band_fmax999_low" in r["lowpass"]["reasons"]

    assert r["silent"]["decision"] == "reject"
    assert r["silent"]["reasons"] == ["silent"]

    assert r["clipped"]["decision"] == "review"
    assert "clipping" in r["clipped"]["reasons"]

    assert r["noisy"]["decision"] == "review"
    assert "low_snr" in r["noisy"]["reasons"]

    assert r["short"]["decision"] == "reject"
    assert r["short"]["reasons"] == ["too_short"]
    assert r["short"]["missing"]["band"] == "too_short"

    assert r["broken"]["decision"] == "reject"
    assert r["broken"]["reasons"] == ["audio_unreadable"]
    assert r["broken"]["missing"]["audio"].startswith("audio_unreadable")
    assert r["broken"]["metrics"]["hi_ratio"] is None

    assert r["missing"]["decision"] == "reject"
    assert r["missing"]["reasons"] == ["audio_missing"]


def test_duplicates_by_purpose(dataset, tmp_path):
    records, summary = _run(dataset, tmp_path / "out")
    r = _by_id(records)

    # Same audio twice in train: the first id in sorted order
    # ("dup_same_split" < "normal") is kept and the later one is rejected.
    assert "duplicate_audio" not in r["dup_same_split"]["reasons"]
    assert "duplicate_audio" in r["normal"]["reasons"]
    assert r["normal"]["decision"] == "reject"

    # The same audio also appears in eval: every member is flagged for review.
    for utt in ("normal", "dup_same_split", "eval_dup"):
        assert "audio_shared_across_splits" in r[utt]["reasons"], utt
        assert r[utt]["duplicates"]["audio_group_size"] == 3
    assert r["eval_dup"]["decision"] == "review"
    assert r["eval_dup"]["duplicates"]["audio_other_splits"] == ["train"]

    # Normalised text shared across splits: reported, decision unchanged.
    assert r["eval_new"]["duplicates"]["text_other_splits"] == ["train"]
    assert r["eval_new"]["decision"] == "keep"

    # Speaker in more than one split: reported per utterance and in summary.
    assert r["eval_new"]["duplicates"]["speaker_other_splits"] == ["train"]
    assert r["eval_dup"]["duplicates"]["speaker_other_splits"] == []

    dups = summary["duplicates"]
    assert dups["audio_within_split"]["groups"] == 1
    assert dups["audio_across_splits"]["groups"] == 1
    assert dups["text_across_splits"]["texts"] == 1
    assert dups["speaker_across_splits"]["speakers"] == ["spk_a"]
    for key in dups:
        assert dups[key]["purpose"]


def test_records_carry_metrics_missing_not_run_and_revision(dataset, tmp_path):
    records, summary = _run(dataset, tmp_path / "out")
    r = _by_id(records)["normal_b"]
    for key in (
        "duration_sec",
        "sample_rate",
        "peak",
        "clip_fraction",
        "active_fraction",
        "leading_silence_sec",
        "trailing_silence_sec",
        "snr_db",
        "noise_floor_dbfs",
        "hi_ratio",
        "fmax99_hz",
        "fmax999_hz",
        "audio_sha256",
    ):
        assert r["metrics"][key] is not None, key
    assert r["split"] == "train"
    assert r["language"] == "ja"
    assert r["speaker"] == "spk_b"
    assert r["corpus"] == "corpus_y"
    # F0 could not be measured: recorded as missing, not as a reason.
    assert r["missing"]["f0"].startswith("pyworld_unavailable")
    assert r["metrics"]["f0_median_hz"] is None
    # ASR / phoneme recognition / forced alignment are not run here.
    assert r["not_run"] == {
        "asr": "not_implemented",
        "phoneme_recognition": "not_implemented",
        "forced_alignment": "not_implemented",
    }
    tool = r["tool"]
    assert tool["name"] == "piper_train.tools.audit_dataset"
    assert tool["thresholds_version"] == audit.THRESHOLDS_VERSION
    assert len(tool["thresholds_sha256"]) == 64
    assert tool["git_commit"]
    assert summary["tool"] == tool
    assert summary["thresholds"]["hi_ratio_min"] == 0.0005
    assert summary["thresholds"]["fmax999_min_hz"] == 6000.0


def test_summary_retention_by_language_speaker_corpus(dataset, tmp_path):
    records, summary = _run(dataset, tmp_path / "out")
    total = summary["totals"]
    assert total["utterances"] == len(records) == 12
    assert total["keep"] + total["review"] + total["reject"] == 12
    assert total["retention_rate"] == pytest.approx(total["keep"] / 12, abs=1e-6)

    for group in ("by_language", "by_speaker", "by_corpus", "by_split"):
        table = summary[group]
        assert sum(v["utterances"] for v in table.values()) == 12, group

    ja = summary["by_language"]["ja"]
    ja_records = [x for x in records if x["language"] == "ja"]
    assert ja["utterances"] == len(ja_records)
    assert ja["keep"] == sum(x["decision"] == "keep" for x in ja_records)
    assert ja["reasons"]["audio_missing"] == 1
    assert summary["by_corpus"]["corpus_x"]["utterances"] == 7
    assert summary["not_run"]["asr"] == 12
    assert summary["reason_examples"]["band_hi_ratio_low"] == ["train:lowpass"]
    assert summary["reason_examples"]["audio_missing"] == ["train:missing"]
    assert summary["missing"]["f0"]


def test_thresholds_are_cli_arguments(dataset, tmp_path):
    records, summary = _run(
        dataset, tmp_path / "out", "--hi-ratio-min", "0", "--fmax999-min", "3000"
    )
    assert _by_id(records)["lowpass"]["decision"] == "keep"
    assert summary["thresholds"]["fmax999_min_hz"] == 3000.0
    default_records, _ = _run(dataset, tmp_path / "default")
    assert (
        _by_id(records)["lowpass"]["tool"]["thresholds_sha256"]
        != _by_id(default_records)["lowpass"]["tool"]["thresholds_sha256"]
    )


# ---------------------------------------------------------------------------
# F0
# ---------------------------------------------------------------------------


def _fake_extractor(f0_values):
    def extract(audio, sample_rate):
        f0 = np.asarray(f0_values, dtype=np.float64)
        return f0, (f0 > 0).astype(np.float32)

    return extract


def test_f0_metrics_and_anomalies(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(
        audit,
        "_load_f0_extractor",
        lambda: (_fake_extractor([0.0] * 10 + [200.0] * 80 + [0.0] * 10), None),
    )
    records, _ = _run(dataset, tmp_path / "steady")
    r = _by_id(records)["normal_b"]
    assert r["missing"].get("f0") is None
    assert r["metrics"]["f0_median_hz"] == pytest.approx(200.0)
    assert r["metrics"]["f0_voiced_fraction"] == pytest.approx(0.8)
    assert r["metrics"]["f0_octave_jump_fraction"] == 0.0
    assert r["decision"] == "keep"

    monkeypatch.setattr(
        audit, "_load_f0_extractor", lambda: (_fake_extractor([0.0] * 100), None)
    )
    records, _ = _run(dataset, tmp_path / "unvoiced")
    assert "f0_unvoiced" in _by_id(records)["normal_b"]["reasons"]
    assert _by_id(records)["normal_b"]["decision"] == "review"

    monkeypatch.setattr(
        audit,
        "_load_f0_extractor",
        lambda: (_fake_extractor([100.0, 220.0] * 50), None),
    )
    records, _ = _run(dataset, tmp_path / "jumps")
    assert "f0_octave_jumps" in _by_id(records)["normal_b"]["reasons"]


def test_no_f0_flag_records_disabled(dataset, tmp_path):
    records, _ = _run(dataset, tmp_path / "out", "--no-f0")
    assert _by_id(records)["normal_b"]["missing"]["f0"] == "disabled"


# ---------------------------------------------------------------------------
# Read-only, reproducible, input handling
# ---------------------------------------------------------------------------


def test_inputs_are_not_modified(dataset, tmp_path):
    before = _tree_digest(dataset["root"])
    _run(dataset, tmp_path / "out")
    assert _tree_digest(dataset["root"]) == before


def test_output_is_reproducible(dataset, tmp_path):
    _run(dataset, tmp_path / "a")
    _run(dataset, tmp_path / "b")
    for name in ("audit.jsonl", "summary.json"):
        assert (tmp_path / "a" / name).read_bytes() == (
            tmp_path / "b" / name
        ).read_bytes(), name


def test_parallel_jobs_give_the_same_output(dataset, tmp_path):
    _run(dataset, tmp_path / "serial", "--no-f0")
    _run(dataset, tmp_path / "parallel", "--no-f0", "--jobs", "2")
    for name in ("audit.jsonl", "summary.json"):
        assert (tmp_path / "serial" / name).read_bytes() == (
            tmp_path / "parallel" / name
        ).read_bytes(), name


def test_refuses_to_write_over_an_input(dataset, tmp_path):
    before = dataset["train"].read_bytes()
    code = audit.main(
        [
            "--manifest",
            f"train={dataset['train']}",
            "--output",
            str(dataset["train"]),
        ]
    )
    assert code == 2
    assert dataset["train"].read_bytes() == before


def test_dataset_dir_reads_dataset_jsonl_and_config_language_map(tmp_path):
    root = tmp_path / "ds"
    _write(root / "wav" / "a.wav", _speech_like(seed=1))
    (root / "config.json").write_text(
        json.dumps({"language_id_map": {"ja": 0, "en": 1}}), encoding="utf-8"
    )
    (root / "dataset.jsonl").write_text(
        json.dumps(
            {
                "text": "テスト",
                "audio_path": str(root / "wav" / "a.wav"),
                "speaker": "s1",
                "speaker_id": 3,
                "language_id": 1,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "out" / "audit.jsonl"
    assert audit.main(["--dataset-dir", str(root), "--output", str(out)]) == 0
    (record,) = [json.loads(x) for x in out.read_text("utf-8").splitlines()]
    assert record["language"] == "en"
    assert record["split"] == "train"
    assert record["speaker"] == "s1"
    assert record["corpus"] == "unknown"
    assert record["id"] == str(root / "wav" / "a.wav")
    # Default summary path sits next to the output.
    assert (tmp_path / "out" / "audit.summary.json").is_file()


def test_dataset_dir_reads_ljspeech_metadata(tmp_path):
    root = tmp_path / "lj"
    _write(root / "wavs" / "u1.wav", _speech_like(seed=1))
    (root / "metadata.csv").write_text("u1|spk|Hello there.\n", encoding="utf-8")
    out = tmp_path / "audit.jsonl"
    assert (
        audit.main(
            [
                "--dataset-dir",
                str(root),
                "--default-language",
                "en",
                "--default-corpus",
                "lj",
                "--output",
                str(out),
            ]
        )
        == 0
    )
    (record,) = [json.loads(x) for x in out.read_text("utf-8").splitlines()]
    assert record["id"] == "u1"
    assert record["speaker"] == "spk"
    assert record["language"] == "en"
    assert record["corpus"] == "lj"
    assert record["decision"] == "keep", record["reasons"]


def test_ljspeech_metadata_quotes_are_literal_text(tmp_path):
    """``"`` is part of the text: no row is merged into another, none loses it."""
    texts = [
        '"Hello," she said.',
        'He said "hi" to me.',
        '"Never closed, this must not swallow the next lines.',
        "A plain line after it.",
    ]
    root = tmp_path / "lj"
    lines = []
    for i, text in enumerate(texts):
        _write(root / "wavs" / f"u{i}.wav", _speech_like(seed=i + 1))
        lines.append(f"u{i}|spk|{text}\n")
    (root / "metadata.csv").write_text("".join(lines), encoding="utf-8")
    out = tmp_path / "audit.jsonl"
    assert audit.main(["--dataset-dir", str(root), "--output", str(out)]) == 0
    records = [json.loads(x) for x in out.read_text("utf-8").splitlines()]
    assert {r["id"]: r["text"] for r in records} == {
        f"u{i}": text for i, text in enumerate(texts)
    }


def test_no_input_is_an_error(tmp_path):
    assert audit.main(["--output", str(tmp_path / "x.jsonl")]) == 2
