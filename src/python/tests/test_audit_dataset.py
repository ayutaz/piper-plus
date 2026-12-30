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


def _voice(
    f0: float,
    seconds: float,
    slope: float,
    shape: str,
    breath: float = 0.0,
    seed: int = 0,
    floor: float = 1e-4,
) -> np.ndarray:
    """Voiced sound whose harmonics fall off as ``1/k**slope``.

    ``breath`` adds broadband noise inside the voiced parts (air through the
    glottis), as in a real recording made with a full-band microphone.
    ``shape``: ``"syllables"`` (three syllables with pauses), ``"short"`` (one
    0.3 s syllable) or ``"continuous"`` (voiced from start to end, no pause).
    """
    rng = np.random.default_rng(seed)
    n = int(SR * seconds)
    t = np.arange(n) / SR
    pitch = f0 * (1.0 + 0.03 * np.sin(2 * np.pi * 3.0 * t))
    phase = 2 * np.pi * np.cumsum(pitch) / SR
    voiced = np.zeros(n)
    for k in range(1, int((SR / 2) / (f0 * 1.05))):
        voiced += np.sin(k * phase) / k**slope
    voiced /= np.max(np.abs(voiced))
    env = np.zeros(n)
    if shape == "syllables":
        spans = ((0.15, 0.55), (0.65, 1.05), (1.15, 1.45))
    elif shape == "short":
        spans = ((0.1, 0.4),)
    else:
        spans = ()
        env = np.hanning(n) ** 0.3
    for start, end in spans:
        a, b = int(start * SR), int(end * SR)
        env[a:b] = np.hanning(b - a)
    signal = (voiced + breath * rng.normal(0.0, 1.0, n)) * env
    signal = 0.5 * signal / np.max(np.abs(signal))
    signal += rng.normal(0.0, floor, n)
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
    assert r["lowpass"]["reasons"] == ["band_cutoff60_low"]
    # The per-utterance energy measurements decide nothing by default.
    assert r["lowpass"]["metrics"]["hi_ratio"] < 0.0005
    assert r["lowpass"]["metrics"]["fmax999_hz"] < 6000.0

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
        "noise_flatness",
        "cutoff60_hz",
        "hi_ratio",
        "fmax99_hz",
        "fmax999_hz",
        "audio_sha256",
    ):
        assert r["metrics"][key] is not None, key
    # Three measured rows of spk_b: too few to compare the speaking rate.
    assert r["not_applicable"] == {"text_rate": "few_utterances"}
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
    assert summary["thresholds"]["cutoff60_min_hz"] == 8000.0
    assert summary["thresholds"]["hi_ratio_min"] is None
    assert summary["thresholds"]["fmax999_min_hz"] is None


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
    assert summary["reason_examples"]["band_cutoff60_low"] == ["train:lowpass"]
    assert summary["reason_examples"]["audio_missing"] == ["train:missing"]
    assert summary["missing"]["f0"]


def test_thresholds_are_cli_arguments(dataset, tmp_path):
    records, summary = _run(dataset, tmp_path / "out", "--cutoff60-min", "3000")
    assert _by_id(records)["lowpass"]["decision"] == "keep"
    assert summary["thresholds"]["cutoff60_min_hz"] == 3000.0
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


# ---------------------------------------------------------------------------
# Decisions that must not depend on the voice, the level or a missing pause
# ---------------------------------------------------------------------------


@pytest.fixture
def content(tmp_path: Path) -> Path:
    """Recordings whose content, not their recording, is unusual.

    The audit of the real corpora (#1450) found band, silence and SNR rejects
    that were normal speech: short utterances, humming, low or breathy voices
    (little energy above 5.5 kHz, but a full-band recording), quiet recordings
    (AISHELL-3 peaks of 0.03-0.08), utterances without a pause and pauses of
    digital silence. Next to them: real band-limited recordings, near-silence
    and transcripts made only of punctuation.
    """
    root = tmp_path / "content"
    wav = root / "wav"
    audio = {
        "full": _speech_like(seed=11),
        # Full-band recordings of voices with steep harmonic roll-off: the
        # 5.5-9 kHz energy share and the 99.9 % energy edge are low, the
        # spectrum still reaches Nyquist within 60 dB (breath noise).
        "hum": _voice(110.0, 1.6, 2.0, "continuous", breath=0.02, seed=12),
        "low_voice": _voice(85.0, 1.6, 1.8, "syllables", breath=0.02, seed=13),
        "short_utt": _voice(150.0, 0.5, 1.6, "short", breath=0.02, seed=14),
        # Speech from start to end: the quietest frames are voice, not noise.
        "no_pause": _voice(150.0, 1.6, 1.0, "continuous", seed=15),
        # Pauses of exact digital silence: no noise to measure.
        "digital_pauses": _voice(170.0, 1.6, 1.0, "syllables", seed=16, floor=0.0),
        # Normal speech recorded at a low level (peak 0.03).
        "quiet": _speech_like(seed=17) * (0.03 / 0.5),
        # Recordings that really lack the top of the band.
        "lowpass_7k": _lowpass(_speech_like(seed=18), 7000.0),
        "lowpass_4k": _lowpass(_speech_like(seed=19), 4000.0),
        # A segment with nothing in it but a faint hiss (peak 0.003).
        "faint": (np.random.default_rng(20).normal(0.0, 1e-3, SR) * 1.0).clip(
            -0.003, 0.003
        ),
        "symbols": _speech_like(seed=21),
        "dashes": _speech_like(seed=22),
        "one_char": _speech_like(seed=23),
        "no_text": _speech_like(seed=24),
    }
    for name, x in audio.items():
        _write(wav / f"{name}.wav", np.asarray(x, dtype=np.float32))
    texts = {name: "A normal sentence here." for name in audio}
    texts.update({"symbols": "—", "dashes": " - . ", "one_char": "a"})
    rows = []
    for name in audio:
        row = _row(name, texts[name], "spk", "en", "c")
        if name == "no_text":
            del row["text"]
        rows.append(row)
    manifest = root / "train.jsonl"
    manifest.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    return manifest


def _run_content(manifest: Path, out_dir: Path, *extra: str) -> dict[str, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / "audit.jsonl"
    code = audit.main(
        ["--manifest", f"train={manifest}", "--output", str(output), *extra]
    )
    assert code == 0
    return _by_id([json.loads(x) for x in output.read_text("utf-8").splitlines()])


def test_band_judges_the_recording_not_the_voice(content, tmp_path):
    r = _run_content(content, tmp_path / "out")
    for utt in ("full", "hum", "low_voice", "short_utt"):
        reasons = r[utt]["reasons"]
        assert not [x for x in reasons if x.startswith("band_")], (utt, reasons)
        assert r[utt]["metrics"]["cutoff60_hz"] >= 8000.0, utt
        # The old per-utterance measurements are still recorded.
        assert r[utt]["metrics"]["hi_ratio"] is not None, utt
        assert r[utt]["metrics"]["fmax999_hz"] is not None, utt
    # These voices are what the old gate rejected.
    assert r["hum"]["metrics"]["fmax999_hz"] < 6000.0
    assert r["low_voice"]["metrics"]["hi_ratio"] < 0.0005
    for utt in ("lowpass_7k", "lowpass_4k"):
        assert r[utt]["decision"] == "reject", utt
        assert "band_cutoff60_low" in r[utt]["reasons"], utt
        assert r[utt]["metrics"]["cutoff60_hz"] < 8000.0, utt
    # A 7 kHz low-pass passes both old measurements: only the shape finds it.
    assert r["lowpass_7k"]["metrics"]["fmax999_hz"] >= 6000.0
    assert r["lowpass_7k"]["metrics"]["hi_ratio"] >= 0.0005


def test_old_band_measurements_are_opt_in_review(content, tmp_path):
    r = _run_content(
        content, tmp_path / "out", "--hi-ratio-min", "0.0005", "--fmax999-min", "6000"
    )
    assert "band_fmax999_low" in r["hum"]["reasons"]
    assert "band_hi_ratio_low" in r["low_voice"]["reasons"]
    for utt in ("hum", "low_voice", "short_utt"):
        assert r[utt]["decision"] == "review", (utt, r[utt]["reasons"])


def test_silence_does_not_depend_on_the_recording_level(content, tmp_path):
    r = _run_content(content, tmp_path / "out")
    quiet = r["quiet"]
    assert quiet["metrics"]["peak"] < 0.05
    assert "silent" not in quiet["reasons"], quiet["reasons"]
    assert quiet["decision"] == "keep", quiet["reasons"]
    assert quiet["metrics"]["active_fraction"] > 0.2
    assert quiet["metrics"]["cutoff60_hz"] >= 8000.0
    # A gain change does not move the activity measurement.
    full = r["full"]["metrics"]["active_fraction"]
    assert quiet["metrics"]["active_fraction"] == pytest.approx(full, abs=0.05)

    assert r["faint"]["decision"] == "reject"
    assert r["faint"]["reasons"] == ["silent"]


def test_snr_is_not_judged_when_noise_cannot_be_measured(content, tmp_path):
    r = _run_content(content, tmp_path / "out")
    for utt, why in (
        ("no_pause", "no_pauses"),
        ("hum", "no_pauses"),
        ("digital_pauses", "digital_silence"),
    ):
        rec = r[utt]
        assert "low_snr" not in rec["reasons"], (utt, rec["reasons"])
        assert rec["not_applicable"]["snr"].startswith(why), (utt, rec)
        assert rec["metrics"]["snr_db"] is None, utt
        # Not measurable is not a missing measurement and not a failure.
        assert "snr" not in rec["missing"], utt
        assert rec["decision"] == "keep", (utt, rec["reasons"])
    assert "snr" not in r["full"]["not_applicable"]
    assert r["full"]["metrics"]["snr_db"] > 40.0


def test_snr_still_finds_noise_that_fills_the_pauses(dataset, tmp_path):
    records, summary = _run(dataset, tmp_path / "out")
    noisy = _by_id(records)["noisy"]
    # Loud noise makes the pauses "active"; their spectrum is still noise.
    assert noisy["metrics"]["active_fraction"] > 0.9
    assert "low_snr" in noisy["reasons"]
    assert noisy["not_applicable"] == {"text_rate": "few_utterances"}
    # No SNR is skipped; only the speaking rate of these small speakers.
    assert summary["not_applicable"] == {
        "text_rate": {"few_utterances": 8, "silent": 1}
    }


def test_snr_of_coloured_noise_that_fills_the_pauses_is_not_judged(tmp_path):
    """A known limit: brown (1/f^2) noise filling the pauses looks like voice.

    The whole-band flatness mostly measures the spectral tilt, and both voice
    and brown noise fall off with frequency. Such a file is not judged
    (``no_pauses``) rather than judged wrongly; with pauses it is judged.
    """
    rng = np.random.default_rng(31)
    speech = _speech_like(seed=31)
    brown = np.cumsum(rng.normal(0.0, 1.0, len(speech)))
    brown = _lowpass(brown - np.linspace(brown[0], brown[-1], len(brown)), 8000.0)
    brown = brown - brown.mean()
    noisy = speech + 0.1 * brown / np.std(brown)
    _write(tmp_path / "data" / "wav" / "brown.wav", noisy / np.max(np.abs(noisy)) * 0.9)
    manifest = tmp_path / "data" / "train.jsonl"
    manifest.write_text(
        json.dumps(_row("brown", "Noisy room.", "s", "en", "c")) + "\n",
        encoding="utf-8",
    )
    rec = _run_content(manifest, tmp_path / "out")["brown"]
    assert rec["metrics"]["active_fraction"] > 0.9
    assert rec["metrics"]["noise_flatness"] < 0.3
    assert rec["not_applicable"] == {
        "snr": "no_pauses",
        "text_rate": "few_utterances",
    }
    assert "low_snr" not in rec["reasons"]
    assert rec["decision"] == "keep"


def test_transcript_checks(content, tmp_path):
    out = tmp_path / "out"
    r = _run_content(content, out)
    for utt in ("symbols", "dashes"):
        assert r[utt]["decision"] == "reject", utt
        assert r[utt]["reasons"] == ["text_empty"], (utt, r[utt]["reasons"])
    assert r["one_char"]["decision"] == "review"
    assert r["one_char"]["reasons"] == ["text_too_short"]
    # No text field (for example a phoneme-only manifest): not judged.
    assert r["no_text"]["missing"]["text"] == "no_text_field"
    assert r["no_text"]["decision"] == "keep", r["no_text"]["reasons"]
    assert r["full"]["reasons"] == []
    summary = json.loads((out / "audit.summary.json").read_text("utf-8"))
    assert summary["totals"]["reasons"]["text_empty"] == 2
    assert summary["not_applicable"]["snr"]


def _audit_ljspeech(tmp_path, lines, *extra):
    root = tmp_path / "lj"
    for i in range(len(lines)):
        _write(root / "wavs" / f"u{i}.wav", _speech_like(seed=i + 1))
    (root / "metadata.csv").write_text("".join(f"{x}\n" for x in lines), "utf-8")
    out = tmp_path / "audit.jsonl"
    assert audit.main(["--dataset-dir", str(root), "--output", str(out), *extra]) == 0
    records = [json.loads(x) for x in out.read_text("utf-8").splitlines()]
    summary = json.loads(out.with_name("audit.summary.json").read_text("utf-8"))
    return records, summary


def test_ljspeech_rows_preprocess_rejects_are_invalid(tmp_path):
    """The rows piper_train.preprocess stops on are not audited as utterances.

    A row of 4 or more columns (the text cannot contain ``|``), and an empty
    id, text or (3 columns) speaker.
    """
    records, summary = _audit_ljspeech(
        tmp_path,
        [
            "u0|spk|Hello there.",
            "u1|spk|first half|second half.",
            "|spk|No id.",
            "u3|spk|",
            "u4||No speaker.",
            "u5|  ",
        ],
    )
    assert [r["id"] for r in records] == ["u0"]
    (source,) = summary["inputs"]
    assert source["invalid"] == 5, source


def test_ljspeech_single_speaker_third_column_is_not_a_speaker(tmp_path):
    """``--single-speaker``: ``id|text|normalized_text``, as preprocess reads it."""
    records, _ = _audit_ljspeech(
        tmp_path,
        ["u0|raw text|Hello there.", "u1||Normalized only."],
        "--single-speaker",
    )
    assert {r["id"]: (r["speaker"], r["text"]) for r in records} == {
        "u0": ("unknown", "Hello there."),
        "u1": ("unknown", "Normalized only."),
    }


# ---------------------------------------------------------------------------
# Reading mismatches without ASR: speaking rate and external scores
# ---------------------------------------------------------------------------

# Twenty English sentences of 25-29 letters: the same audio (three syllables,
# about 1.0 s of speech) read at about the same rate.
_EN_TEXTS = [
    "The quick brown fox jumps over it.",
    "She sells sea shells by the shore.",
    "A long walk in the park is so fine.",
    "We met at noon near the old bridge.",
    "Rain fell all night on the red roof.",
    "He kept the old map in a blue box.",
    "They sang a song about the far sea.",
    "My cat sleeps all day in the sun.",
    "The train left the station at six.",
    "Bright stars filled the night sky.",
    "Our team won the game last Sunday.",
    "Please close the door behind you.",
    "The baker sold fresh bread today.",
    "Snow covered the hills by morning.",
    "A small boat drifted down the river.",
    "The children laughed at the clown.",
    "Fresh coffee smells good at dawn.",
    "The garden needs water every day.",
    "His letter arrived late on Friday.",
    "The museum opens again in spring.",
]

# Twenty Japanese sentences of 17-22 kana: kanji make the character count
# differ from the reading, so the kana of the reading are counted.
_JA_TEXTS = [
    "今日は良い天気ですね、散歩に行こう。",
    "駅の前で友達と待ち合わせをした。",
    "昨日の夜は雨がたくさん降りました。",
    "新しい本を図書館で借りてきました。",
    "朝ご飯にパンと牛乳をいただいた。",
    "公園の桜がとてもきれいに咲いた。",
    "週末は家族で海へ出かける予定だ。",
    "先生の話をしっかりと聞いてください。",
    "電車が遅れて会社に遅刻しそうだ。",
    "夏休みには山の上でキャンプをする。",
    "妹は毎日ピアノの練習をしている。",
    "台所から美味しい匂いがしてきた。",
    "冬になると空気がとても乾燥する。",
    "あの店のケーキはいつも売り切れだ。",
    "窓を開けると涼しい風が入ってきた。",
    "兄は車の運転がとても上手です。",
    "子供たちが元気に校庭で遊んでいる。",
    "明日の会議は午後三時から始まる。",
    "古いお寺を見に京都まで旅行した。",
    "夜空にきれいな月が浮かんでいる。",
]


def _rate_manifest(
    root: Path,
    texts: dict[str, list[str]],
    *,
    language: dict[str, str],
    extra: dict[str, dict] | None = None,
) -> Path:
    """One row per text, every row with the same kind of audio.

    ``texts`` maps a speaker to its transcripts; ``language`` a speaker to its
    language. ``extra`` adds fields to (or, with ``None`` values, removes
    fields from) the row of an id. The ids are ``<speaker>_<index>``.
    """
    rows = []
    seed = 100
    for speaker, lines in texts.items():
        for index, text in enumerate(lines):
            utt = f"{speaker}_{index:02d}"
            seed += 1
            _write(root / "wav" / f"{utt}.wav", _speech_like(seed=seed))
            row = _row(utt, text, speaker, language[speaker], "c")
            for key, value in (extra or {}).get(utt, {}).items():
                if value is None:
                    row.pop(key, None)
                else:
                    row[key] = value
            rows.append(row)
    manifest = root / "train.jsonl"
    manifest.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    return manifest


def _truncate(text: str) -> str:
    """The first fifth of a transcript: the rest of the audio is not written."""
    return text[: max(2, len(text) // 5)]


def test_truncated_transcript_is_review(tmp_path):
    """A transcript of the first sentence only reads far too fast (#1450).

    Two of twenty utterances of a speaker have a fifth of their text: their
    rate relative to the speaker's median is about 0.2, below 0.4.
    """
    en = list(_EN_TEXTS)
    ja = list(_JA_TEXTS)
    for i in (3, 11):
        en[i] = _truncate(en[i])
        ja[i] = _truncate(ja[i])
    manifest = _rate_manifest(
        tmp_path / "data",
        {"en_spk": en, "ja_spk": ja},
        language={"en_spk": "en", "ja_spk": "ja"},
    )
    out = tmp_path / "out"
    r = _run_content(manifest, out)
    for speaker in ("en_spk", "ja_spk"):
        for i in range(20):
            rec = r[f"{speaker}_{i:02d}"]
            m = rec["metrics"]
            assert m["text_units"] > 0, rec
            assert m["speech_sec"] > 0.0, rec
            assert m["text_rate"] == pytest.approx(
                m["text_units"] / m["speech_sec"], rel=1e-4
            )
            assert "text_rate" not in rec["not_applicable"], rec
            assert "text_rate" not in rec["missing"], rec
            if i in (3, 11):
                assert m["text_rate_rel"] < 0.4, (speaker, i, m)
                assert rec["reasons"] == ["text_rate_low"], (speaker, i, rec)
                assert rec["decision"] == "review"
            else:
                assert 0.75 < m["text_rate_rel"] < 1.35, (speaker, i, m)
                assert rec["reasons"] == [], (speaker, i, rec)
                assert rec["decision"] == "keep"
    # Japanese counts the kana of the reading (pyopenjtalk), English letters.
    assert r["ja_spk_00"]["metrics"]["text_unit"] == "kana"
    assert r["en_spk_00"]["metrics"]["text_unit"] == "char"
    assert r["en_spk_00"]["metrics"]["text_units"] == len(
        audit.normalize_text(_EN_TEXTS[0])
    )
    assert audit.count_text_units("東京", "ja") == (4, "kana")  # トーキョー
    assert audit.count_text_units("こんにちは。", "ja") == (5, "kana")
    summary = json.loads((out / "audit.summary.json").read_text("utf-8"))
    assert summary["totals"]["reasons"]["text_rate_low"] == 4
    assert summary["thresholds"]["min_text_rate_rel"] == 0.4
    assert summary["thresholds"]["min_rate_utterances"] == 20
    assert "text_rate_low" in audit.REVIEW_REASONS


def test_rate_check_needs_enough_utterances_per_speaker(tmp_path):
    """A median of a few utterances says nothing about the speaker's rate."""
    en = list(_EN_TEXTS[:19])
    en[3] = _truncate(en[3])
    manifest = _rate_manifest(tmp_path / "data", {"few": en}, language={"few": "en"})
    r = _run_content(manifest, tmp_path / "default")
    for i in range(19):
        rec = r[f"few_{i:02d}"]
        assert rec["not_applicable"]["text_rate"] == "few_utterances", rec
        assert rec["metrics"]["text_rate_rel"] is None
        # The rate itself is still measured.
        assert rec["metrics"]["text_rate"] > 0.0
        assert rec["decision"] == "keep", rec["reasons"]
    # With a lower minimum the speaker is judged.
    r = _run_content(manifest, tmp_path / "ten", "--min-rate-utterances", "10")
    assert r["few_03"]["reasons"] == ["text_rate_low"]
    assert r["few_04"]["reasons"] == []
    # The threshold is a CLI argument; 0 turns the reason off.
    r = _run_content(
        manifest,
        tmp_path / "off",
        "--min-rate-utterances",
        "10",
        "--min-text-rate-rel",
        "0",
    )
    assert r["few_03"]["reasons"] == []
    assert r["few_03"]["metrics"]["text_rate_rel"] < 0.4


def test_rate_check_not_applicable_without_text_or_counter(tmp_path, monkeypatch):
    """No transcript, no way to count it, or no counter installed: not judged."""
    en = list(_EN_TEXTS)
    xx = list(_EN_TEXTS)
    ja = list(_JA_TEXTS)
    ja[3] = _truncate(ja[3])
    en[5] = " - . "  # nothing left after removing punctuation
    manifest = _rate_manifest(
        tmp_path / "data",
        {"en_spk": en, "xx_spk": xx, "ja_spk": ja},
        language={"en_spk": "en", "xx_spk": "xx", "ja_spk": "ja"},
        extra={"en_spk_06": {"text": None}},
    )
    r = _run_content(manifest, tmp_path / "out")
    assert r["en_spk_05"]["not_applicable"]["text_rate"] == "no_text"
    assert r["en_spk_05"]["reasons"] == ["text_empty"]
    assert r["en_spk_06"]["not_applicable"]["text_rate"] == "no_text"
    assert r["en_spk_06"]["decision"] == "keep"
    # The speaker keeps 18 rows with a transcript, fewer than the default 20.
    assert r["en_spk_00"]["not_applicable"]["text_rate"] == "few_utterances"
    for i in range(20):
        rec = r[f"xx_spk_{i:02d}"]
        assert rec["not_applicable"]["text_rate"] == "no_counter", rec
        assert rec["metrics"]["text_units"] is None
        assert rec["decision"] == "keep"
    assert r["ja_spk_03"]["reasons"] == ["text_rate_low"]

    # Without pyopenjtalk the Japanese rate is a missing measurement, never a
    # reason.
    monkeypatch.setattr(
        audit,
        "_load_kana_counter",
        lambda: (None, "pyopenjtalk_unavailable: test"),
    )
    r = _run_content(manifest, tmp_path / "no_pyopenjtalk")
    for i in range(20):
        rec = r[f"ja_spk_{i:02d}"]
        assert rec["missing"]["text_rate"].startswith("pyopenjtalk_unavailable")
        assert "text_rate" not in rec["not_applicable"], rec
        assert rec["metrics"]["text_units"] is None
        assert rec["decision"] == "keep", rec["reasons"]
    assert r["xx_spk_00"]["not_applicable"]["text_rate"] == "no_counter"


def test_external_transcript_score_threshold(tmp_path):
    """A score column of the manifest (CML-TTS ``levenshtein``, an ASR CER)."""
    texts = {"s": [f"Sentence number {i} here." for i in range(6)]}
    manifest = _rate_manifest(
        tmp_path / "data",
        texts,
        language={"s": "en"},
        extra={
            "s_00": {"levenshtein": 0.95},
            "s_01": {"levenshtein": 0.42},
            "s_02": {"levenshtein": 0.7},  # at the threshold: kept
            "s_03": {},  # no column
            "s_04": {"levenshtein": "not a number"},
            "s_05": {"levenshtein": "0.5"},  # numbers written as strings
        },
    )
    r = _run_content(
        manifest,
        tmp_path / "min",
        "--transcript-score-field",
        "levenshtein",
        "--min-transcript-score",
        "0.7",
    )
    assert r["s_00"]["metrics"]["transcript_score"] == pytest.approx(0.95)
    assert r["s_00"]["decision"] == "keep"
    assert r["s_01"]["reasons"] == ["transcript_score_low"]
    assert r["s_01"]["decision"] == "review"
    assert r["s_02"]["reasons"] == []
    assert r["s_05"]["reasons"] == ["transcript_score_low"]
    assert r["s_05"]["metrics"]["transcript_score"] == pytest.approx(0.5)
    # A row without the column is a missing measurement, not a reason.
    assert r["s_03"]["missing"]["transcript_score"] == "no_field"
    assert r["s_03"]["metrics"]["transcript_score"] is None
    assert r["s_03"]["decision"] == "keep"
    assert r["s_04"]["missing"]["transcript_score"] == "invalid_value"
    assert r["s_04"]["decision"] == "keep"
    assert "transcript_score_low" in audit.REVIEW_REASONS

    # Larger is worse (a CER): the upper bound.
    r = _run_content(
        manifest,
        tmp_path / "max",
        "--transcript-score-field",
        "levenshtein",
        "--max-transcript-score",
        "0.6",
    )
    assert r["s_00"]["reasons"] == ["transcript_score_high"]
    assert r["s_02"]["reasons"] == ["transcript_score_high"]
    assert r["s_01"]["reasons"] == []
    assert r["s_03"]["missing"]["transcript_score"] == "no_field"
    assert "transcript_score_high" in audit.REVIEW_REASONS

    # Without --transcript-score-field the column is not read.
    r = _run_content(manifest, tmp_path / "none")
    assert r["s_01"]["metrics"]["transcript_score"] is None
    assert "transcript_score" not in r["s_01"]["missing"]
    assert r["s_01"]["reasons"] == []

    # A threshold without a column is an input error.
    code = audit.main(
        [
            "--manifest",
            f"train={manifest}",
            "--output",
            str(tmp_path / "err" / "audit.jsonl"),
            "--min-transcript-score",
            "0.7",
        ]
    )
    assert code == 2


def test_transcript_checks_are_reproducible(tmp_path):
    en = list(_EN_TEXTS)
    en[3] = _truncate(en[3])
    manifest = _rate_manifest(
        tmp_path / "data",
        {"en_spk": en},
        language={"en_spk": "en"},
        extra={"en_spk_01": {"levenshtein": 0.3}},
    )
    flags = ("--transcript-score-field", "levenshtein", "--min-transcript-score", "0.7")
    outputs = []
    for name, jobs in (("a", "1"), ("b", "1"), ("c", "2")):
        out = tmp_path / name
        _run_content(manifest, out, "--no-f0", "--jobs", jobs, *flags)
        outputs.append(
            tuple((out / f).read_bytes() for f in ("audit.jsonl", "audit.summary.json"))
        )
    assert outputs[0] == outputs[1] == outputs[2]
    records = _run_content(manifest, tmp_path / "d", "--no-f0", *flags)
    assert records["en_spk_03"]["reasons"] == ["text_rate_low"]
    assert records["en_spk_01"]["reasons"] == ["transcript_score_low"]
    tool = records["en_spk_00"]["tool"]
    assert tool["thresholds_version"] == audit.THRESHOLDS_VERSION == "3"
    # The new thresholds are part of the hash.
    other = _run_content(
        manifest, tmp_path / "e", "--no-f0", *flags, "--min-text-rate-rel", "0.3"
    )
    assert other["en_spk_00"]["tool"]["thresholds_sha256"] != tool["thresholds_sha256"]
    plain = _run_content(manifest, tmp_path / "f", "--no-f0")
    assert plain["en_spk_00"]["tool"]["thresholds_sha256"] != tool["thresholds_sha256"]
