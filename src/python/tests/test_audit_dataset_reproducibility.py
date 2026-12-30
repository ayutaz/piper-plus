"""Reproducibility and known limits of ``piper_train.tools.audit_dataset`` (#1450).

The audit must give the same bytes for the same input, the same decision per
utterance whatever the order of the manifest rows, and the same band / silence
decisions at the sample rates of the corpora (22.05, 24 and 44.1 kHz). Some
limits are fixed here so that a change to them is a visible decision: edge
silence is judged only on request, and a duplicate is only an exact copy of
the decoded samples.

The synthetic audio helpers are copies of the ones in ``test_audit_dataset.py``
(that file is not imported, so each file can change on its own), extended with
a sample-rate argument.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from piper_train.tools import audit_dataset as audit


pytestmark = pytest.mark.unit

SR = 22050


# ---------------------------------------------------------------------------
# Synthetic audio (as in test_audit_dataset.py, with a sample rate)
# ---------------------------------------------------------------------------


def _speech_like(
    seed: int = 0, seconds: float = 1.6, f0: float = 150.0, sr: int = SR
) -> np.ndarray:
    """Harmonic "vowels" with pauses and a faint noise floor, up to Nyquist."""
    rng = np.random.default_rng(seed)
    n = int(sr * seconds)
    t = np.arange(n) / sr
    pitch = f0 * (1.0 + 0.03 * np.sin(2 * np.pi * 3.0 * t))
    phase = 2 * np.pi * np.cumsum(pitch) / sr
    voiced = np.zeros(n)
    for k in range(1, int((sr / 2) / (f0 * 1.05))):
        voiced += np.sin(k * phase) / k
    # Three "syllables" separated by pauses, with silence at both ends.
    env = np.zeros(n)
    for start, end in ((0.15, 0.55), (0.65, 1.05), (1.15, 1.45)):
        a, b = int(start * sr), int(end * sr)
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
    """Voiced sound whose harmonics fall off as ``1/k**slope`` (see the
    helper of the same name in ``test_audit_dataset.py``)."""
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


def _lowpass(x: np.ndarray, cutoff_hz: float, sr: int = SR) -> np.ndarray:
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    spec[freqs > cutoff_hz] = 0.0
    return np.fft.irfft(spec, n=len(x)).astype(np.float32)


def _write(
    path: Path, audio: np.ndarray, sr: int = SR, subtype: str = "PCM_16"
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(audio, dtype=np.float32), sr, subtype=subtype)


def _row(utt_id: str, text: str, speaker: str = "spk", language: str = "en") -> dict:
    return {
        "id": utt_id,
        "audio_path": f"wav/{utt_id}.wav",
        "text": text,
        "speaker": speaker,
        "language": language,
        "corpus": "c",
    }


def _write_manifest(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    return path


def _audit(
    manifests: list[tuple[str, Path]], out_dir: Path, *extra: str
) -> tuple[list[dict], dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / "audit.jsonl"
    summary = out_dir / "audit.summary.json"
    argv: list[str] = []
    for split, path in manifests:
        argv += ["--manifest", f"{split}={path}"]
    assert audit.main([*argv, "--output", str(output), *extra]) == 0
    records = [json.loads(x) for x in output.read_text("utf-8").splitlines()]
    return records, json.loads(summary.read_text("utf-8"))


def _by_id(records: list[dict]) -> dict[str, dict]:
    return {r["id"]: r for r in records}


@pytest.fixture
def no_pyworld(monkeypatch):
    """F0 absent, so the other measurements are compared on their own."""
    monkeypatch.setattr(
        audit, "_load_f0_extractor", lambda: (None, "pyworld_unavailable: test")
    )


# ---------------------------------------------------------------------------
# The content fixture of test_audit_dataset.py
# ---------------------------------------------------------------------------


def _content_audio() -> dict[str, np.ndarray]:
    """The recordings of the ``content`` fixture of test_audit_dataset.py."""
    return {
        "full": _speech_like(seed=11),
        "hum": _voice(110.0, 1.6, 2.0, "continuous", breath=0.02, seed=12),
        "low_voice": _voice(85.0, 1.6, 1.8, "syllables", breath=0.02, seed=13),
        "short_utt": _voice(150.0, 0.5, 1.6, "short", breath=0.02, seed=14),
        "no_pause": _voice(150.0, 1.6, 1.0, "continuous", seed=15),
        "digital_pauses": _voice(170.0, 1.6, 1.0, "syllables", seed=16, floor=0.0),
        "quiet": _speech_like(seed=17) * (0.03 / 0.5),
        "lowpass_7k": _lowpass(_speech_like(seed=18), 7000.0),
        "lowpass_4k": _lowpass(_speech_like(seed=19), 4000.0),
        "faint": (np.random.default_rng(20).normal(0.0, 1e-3, SR) * 1.0).clip(
            -0.003, 0.003
        ),
        "symbols": _speech_like(seed=21),
        "dashes": _speech_like(seed=22),
        "one_char": _speech_like(seed=23),
        "no_text": _speech_like(seed=24),
    }


@pytest.fixture
def content(tmp_path: Path) -> Path:
    root = tmp_path / "content"
    audio = _content_audio()
    for name, x in audio.items():
        _write(root / "wav" / f"{name}.wav", x)
    texts = dict.fromkeys(audio, "A normal sentence here.")
    texts.update({"symbols": "—", "dashes": " - . ", "one_char": "a"})
    rows = []
    for name in audio:
        row = _row(name, texts[name])
        if name == "no_text":
            del row["text"]
        rows.append(row)
    return _write_manifest(root / "train.jsonl", rows)


def _assert_same_bytes(a: Path, b: Path) -> None:
    for name in ("audit.jsonl", "audit.summary.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name


def test_content_fixture_is_reproducible(content, tmp_path, no_pyworld):
    """Two audits of the content fixture write the same bytes.

    Neither file holds a time, a host name or an output path: the only
    environment-dependent fields are ``tool.git_commit`` (``git rev-parse
    HEAD``, fixed within one checkout) and the manifest paths in
    ``summary.inputs`` (the same input here), so nothing has to be masked.
    """
    _audit([("train", content)], tmp_path / "a")
    _audit([("train", content)], tmp_path / "b")
    _assert_same_bytes(tmp_path / "a", tmp_path / "b")

    records, summary = _audit([("train", content)], tmp_path / "c")
    for key in ("generated_at", "timestamp", "time", "host", "hostname", "output"):
        assert key not in summary, key
        assert key not in summary["tool"], key
        assert key not in records[0], key
    assert set(summary["tool"]) == {
        "name",
        "git_commit",
        "thresholds_version",
        "thresholds_sha256",
    }


# ---------------------------------------------------------------------------
# Row order
# ---------------------------------------------------------------------------


@pytest.fixture
def ordered(tmp_path: Path) -> dict:
    """Train and eval manifests with duplicates inside and across splits.

    ``m_copy`` / ``a_copy`` / ``z_copy`` are the same audio in train (sorted,
    ``a_copy`` is kept), ``ev_copy`` is that audio again in eval, and
    ``p_pair`` / ``b_pair`` are a second duplicate pair in train. The
    duplicates are written so that the kept id is never the first row.
    """
    root = tmp_path / "ordered"
    wav = root / "wav"
    shared = _speech_like(seed=41)
    pair = _speech_like(seed=42, f0=200.0)
    audio = {
        "m_copy": shared,
        "z_copy": shared,
        "a_copy": shared,
        "p_pair": pair,
        "b_pair": pair,
        "clean_1": _speech_like(seed=43, f0=120.0),
        "clean_2": _speech_like(seed=44, f0=230.0),
        "lowpass": _lowpass(_speech_like(seed=45), 4000.0),
        "silent": np.zeros(int(SR * 1.2), dtype=np.float32),
        "ev_copy": shared,
        "ev_new": _speech_like(seed=46, f0=170.0),
    }
    for name, x in audio.items():
        _write(wav / f"{name}.wav", x)
    train = [
        _row("m_copy", "One.", "s1"),
        _row("z_copy", "Two.", "s1"),
        _row("a_copy", "Three.", "s2"),
        _row("p_pair", "Four.", "s2"),
        _row("b_pair", "Five.", "s3"),
        _row("clean_1", "Six.", "s3"),
        _row("clean_2", "Shared sentence.", "s1"),
        _row("lowpass", "Seven.", "s2"),
        _row("silent", "Eight.", "s3"),
        _row("missing", "Nine.", "s1"),
        _row("one_char", "x", "s2"),
    ]
    _write(wav / "one_char.wav", _speech_like(seed=47))
    evaluation = [
        _row("ev_copy", "Ten.", "s4"),
        _row("ev_new", "shared sentence", "s1"),
    ]
    return {"root": root, "train": train, "eval": evaluation}


def _per_id(records: list[dict]) -> dict[tuple[str, str], dict]:
    keys = ("decision", "reasons", "metrics", "missing", "not_applicable")
    out = {}
    for r in records:
        out[(r["split"], r["id"])] = {k: r[k] for k in (*keys, "duplicates")}
    assert len(out) == len(records)  # ids are unique per split here
    return out


def _order_free_summary(summary: dict) -> dict:
    """The summary without the parts that list rows in input order.

    ``reason_examples`` keeps the first rows per reason in input order (a
    documented choice, to listen to them in manifest order) and ``inputs``
    follows the order of ``--manifest``: they are compared as sets.
    """
    rest = {k: v for k, v in summary.items() if k not in ("reason_examples", "inputs")}
    rest["reason_examples"] = {
        k: sorted(v) for k, v in summary["reason_examples"].items()
    }
    rest["inputs"] = sorted(
        (i["split"], i["rows"], i["invalid"]) for i in summary["inputs"]
    )
    return rest


def test_decisions_do_not_depend_on_row_order(ordered, tmp_path, no_pyworld):
    root: Path = ordered["root"]
    base_train = _write_manifest(root / "train.jsonl", ordered["train"])
    base_eval = _write_manifest(root / "eval.jsonl", ordered["eval"])
    base_records, base_summary = _audit(
        [("train", base_train), ("eval", base_eval)], tmp_path / "base"
    )
    base = _per_id(base_records)

    # Within one split the first id in sorted order is kept, wherever its row is.
    assert "duplicate_audio" not in base[("train", "a_copy")]["reasons"]
    for utt in ("m_copy", "z_copy"):
        assert "duplicate_audio" in base[("train", utt)]["reasons"], utt
        assert base[("train", utt)]["decision"] == "reject", utt
    assert "duplicate_audio" not in base[("train", "b_pair")]["reasons"]
    assert base[("train", "b_pair")]["decision"] == "keep"
    assert base[("train", "p_pair")]["reasons"] == ["duplicate_audio"]
    assert base[("eval", "ev_copy")]["decision"] == "review"

    rng = random.Random(1450)
    orders = [list(reversed(range(len(ordered["train"]))))]
    for _ in range(3):
        perm = list(range(len(ordered["train"])))
        rng.shuffle(perm)
        orders.append(perm)
    for n, perm in enumerate(orders):
        train = _write_manifest(
            root / f"train_{n}.jsonl", [ordered["train"][i] for i in perm]
        )
        evaluation = _write_manifest(
            root / f"eval_{n}.jsonl", list(reversed(ordered["eval"]))
        )
        # The order of the splits on the command line does not matter either.
        manifests = [("train", train), ("eval", evaluation)]
        if n % 2:
            manifests.reverse()
        records, summary = _audit(manifests, tmp_path / f"perm_{n}")
        assert _per_id(records) == base, perm
        assert _order_free_summary(summary) == _order_free_summary(base_summary), perm


# ---------------------------------------------------------------------------
# F0 with the real extractor
# ---------------------------------------------------------------------------


def test_f0_with_pyworld_is_reproducible(content, tmp_path):
    """With pyworld, F0 is measured and two audits still write the same bytes."""
    extractor, why = audit._load_f0_extractor()
    if extractor is None:
        pytest.skip("pyworld unavailable: F0 extraction needs the train extra")
    assert why is None
    _audit([("train", content)], tmp_path / "a")
    records, _ = _audit([("train", content)], tmp_path / "b")
    _assert_same_bytes(tmp_path / "a", tmp_path / "b")

    r = _by_id(records)
    full = r["full"]
    assert "f0" not in full["missing"], full["missing"]
    assert full["metrics"]["f0_voiced_fraction"] > 0.1
    # The synthetic pitch is 150 Hz +/- 3 %.
    assert full["metrics"]["f0_median_hz"] == pytest.approx(150.0, rel=0.1)
    assert full["decision"] == "keep", full["reasons"]
    # A silent file is not measured: F0 of silence means nothing.
    assert r["faint"]["missing"]["f0"] == "silent"


# ---------------------------------------------------------------------------
# Sample rates other than 22.05 kHz
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sr", [24000, 44100])
def test_sample_rates_24k_and_44k(sr, tmp_path, no_pyworld):
    root = tmp_path / f"sr{sr}"
    audio = {
        "full": _speech_like(seed=51, sr=sr),
        "lowpass_7k": _lowpass(_speech_like(seed=52, sr=sr), 7000.0, sr),
        "lowpass_4k": _lowpass(_speech_like(seed=53, sr=sr), 4000.0, sr),
        "silent": np.zeros(int(sr * 1.2), dtype=np.float32),
        "faint": np.random.default_rng(54).normal(0.0, 1e-3, sr).clip(-0.003, 0.003),
    }
    for name, x in audio.items():
        _write(root / "wav" / f"{name}.wav", x, sr)
    manifest = _write_manifest(
        root / "train.jsonl", [_row(name, "A normal sentence.") for name in audio]
    )
    r = _by_id(_audit([("train", manifest)], tmp_path / "out")[0])

    for rec in r.values():
        assert rec["metrics"]["sample_rate"] == sr

    full = r["full"]
    assert full["decision"] == "keep", full["reasons"]
    assert full["reasons"] == []
    # The full band reaches past 8 kHz and never past Nyquist.
    assert 8000.0 <= full["metrics"]["cutoff60_hz"] <= sr / 2
    assert full["metrics"]["cutoff60_hz"] > 0.9 * sr / 2
    assert full["metrics"]["active_fraction"] > 0.2

    for utt, cutoff in (("lowpass_7k", 7000.0), ("lowpass_4k", 4000.0)):
        rec = r[utt]
        assert rec["decision"] == "reject", (utt, rec["reasons"])
        assert rec["reasons"] == ["band_cutoff60_low"], (utt, rec["reasons"])
        # The measured cutoff is the low-pass, give or take the leakage of
        # the Hann window (a few FFT bins above the edge stay within 60 dB).
        bin_hz = sr / 2048
        assert (
            cutoff - bin_hz <= rec["metrics"]["cutoff60_hz"] <= cutoff + 3 * bin_hz
        ), (utt, rec["metrics"]["cutoff60_hz"])

    for utt in ("silent", "faint"):
        assert r[utt]["decision"] == "reject", utt
        assert r[utt]["reasons"] == ["silent"], (utt, r[utt]["reasons"])


# ---------------------------------------------------------------------------
# Edge silence
# ---------------------------------------------------------------------------


def test_edge_silence_is_opt_in(tmp_path, no_pyworld):
    """``long_leading_silence`` / ``long_trailing_silence`` need --max-edge-silence.

    Preprocessing trims the edges, so the audit only measures them by default.
    """
    root = tmp_path / "edges"
    both = _speech_like(seed=61)  # about 0.15 s of silence at each end
    leading_only = both[: int(1.35 * SR)]  # ends inside the last syllable
    _write(root / "wav" / "both.wav", both)
    _write(root / "wav" / "leading_only.wav", leading_only)
    manifest = _write_manifest(
        root / "train.jsonl",
        [_row("both", "A normal sentence."), _row("leading_only", "Another one.")],
    )

    default = _by_id(_audit([("train", manifest)], tmp_path / "default")[0])
    for utt in ("both", "leading_only"):
        rec = default[utt]
        assert rec["decision"] == "keep", (utt, rec["reasons"])
        assert rec["reasons"] == []
        assert rec["metrics"]["leading_silence_sec"] > 0.1
    assert default["both"]["metrics"]["trailing_silence_sec"] > 0.1
    assert default["leading_only"]["metrics"]["trailing_silence_sec"] < 0.05

    strict = _by_id(
        _audit([("train", manifest)], tmp_path / "strict", "--max-edge-silence", "0.1")[
            0
        ]
    )
    assert strict["both"]["reasons"] == [
        "long_leading_silence",
        "long_trailing_silence",
    ]
    assert strict["both"]["decision"] == "review"
    assert strict["leading_only"]["reasons"] == ["long_leading_silence"]
    assert strict["leading_only"]["decision"] == "review"

    loose = _by_id(
        _audit([("train", manifest)], tmp_path / "loose", "--max-edge-silence", "1.0")[
            0
        ]
    )
    for utt in ("both", "leading_only"):
        assert loose[utt]["reasons"] == [], utt


# ---------------------------------------------------------------------------
# Near duplicates (a known limit)
# ---------------------------------------------------------------------------


def test_near_duplicate_is_not_detected(tmp_path, no_pyworld):
    """Only exact copies of the decoded samples are ``duplicate_audio``.

    This fixes a known limit, not a wanted behaviour: the same recording at
    half the level, or stored as float instead of PCM16, hashes differently
    and is neither rejected nor reported as a duplicate. Finding near
    duplicates needs an acoustic fingerprint, which this version does not
    compute. A change here should update the docs of ``audit_dataset`` too.
    """
    root = tmp_path / "near"
    x = _speech_like(seed=71)
    _write(root / "wav" / "a_orig.wav", x)
    _write(root / "wav" / "b_exact.wav", x)  # the control: an exact copy
    _write(root / "wav" / "c_half.wav", x * 0.5)
    _write(root / "wav" / "d_float.wav", x, subtype="FLOAT")
    manifest = _write_manifest(
        root / "train.jsonl",
        [
            _row(u, "The same sentence.")
            for u in ("a_orig", "b_exact", "c_half", "d_float")
        ],
    )
    records, summary = _audit([("train", manifest)], tmp_path / "out")
    r = _by_id(records)

    assert r["b_exact"]["reasons"] == ["duplicate_audio"]
    assert r["a_orig"]["duplicates"]["audio_group_size"] == 2
    for utt in ("c_half", "d_float"):
        rec = r[utt]
        assert "duplicate_audio" not in rec["reasons"], utt
        assert rec["duplicates"]["audio_group_size"] == 1, utt
        assert rec["metrics"]["audio_sha256"] != r["a_orig"]["metrics"]["audio_sha256"]
        assert rec["decision"] == "keep", (utt, rec["reasons"])
    assert summary["duplicates"]["audio_within_split"]["groups"] == 1
    assert summary["duplicates"]["audio_within_split"]["examples"] == [
        ["train:a_orig", "train:b_exact"]
    ]
