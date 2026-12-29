"""Two small bugs in the dataset preparation tools.

* ``filter_utterances`` leaves punctuation out of the speaking rate (characters
  per second of speech).  ``_PUNCTUATION`` was the literal sequence
  ``".。,，?¿？؟!！;；:：-—"`` instead of a character class, so it almost never
  matched and every ``,`` / ``.`` / ``?`` counted as a spoken character.
* ``prepare_bilingual_dataset.process_en_dataset`` counted the speakers of an
  LJSpeech ``metadata.csv`` after skipping its first line as a header, but the
  format has no header row (``docs/guides/training/training-guide.md``) and
  the reader that builds the utterances does not skip it.  The speaker of the
  first line was undercounted, which could drop it from ``max_speakers`` /
  ``min_utterances_per_speaker`` and drop the first line itself.

Every test goes through the tool's entry point (``main`` / public function).
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest


# filter_utterances and prepare_bilingual_dataset import norm_audio, which
# needs torch; the Windows CI job does not install the train extra.
pytest.importorskip("torch", reason="torch required to import preprocess")


def _write(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# python -m piper_train.filter_utterances
# ---------------------------------------------------------------------------

# Every text has the same 4 letters; only the punctuation differs.  Each
# character of _PUNCTUATION appears at least once, "-" included.
RATE_TEXTS = [
    "abcd",
    "ab,cd.",
    "¿abcd?",
    "a-b—c!d",
    "ab;cd:",
    "ab。cd，",
    "ab？cd！",
    "ab؟cd；",
    "ab：cd",
]


@pytest.mark.unit
def test_filter_utterances_rate_leaves_out_punctuation(monkeypatch, tmp_path):
    from piper_train import filter_utterances as fu  # noqa: PLC0415

    ids = [f"utt{i:02d}" for i in range(len(RATE_TEXTS))]
    for utt_id in ids:
        wav = tmp_path / "wavs" / f"{utt_id}.wav"
        wav.parent.mkdir(parents=True, exist_ok=True)
        wav.write_bytes(b"\0")

    # 1 second of speech each: the rate is the character count.
    monkeypatch.setattr(fu.ProcessUtterance, "get_duration", lambda _self, _p: 1.0)
    monkeypatch.setattr(fu.shutil, "which", lambda _name: "/usr/bin/ffprobe")

    json_path = tmp_path / "excluded.json"
    stdout = io.StringIO()
    stdin_text = "".join(f"{i}|{t}\n" for i, t in zip(ids, RATE_TEXTS, strict=True))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "filter_utterances",
            "--dataset-dir",
            str(tmp_path),
            "--write-json",
            str(json_path),
        ],
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin_text))
    monkeypatch.setattr(sys, "stdout", stdout)
    fu.main()

    details = json.loads(json_path.read_text("utf-8"))["default"]
    # Every rate is 4 letters / 1 s; with punctuation counted they spread to 7.
    assert details["details"]["min"] == 4.0
    assert details["details"]["max"] == 4.0
    assert details["num_excluded"] == 0
    assert stdout.getvalue().splitlines() == [
        f"{i}|{t}" for i, t in zip(ids, RATE_TEXTS, strict=True)
    ]


# ---------------------------------------------------------------------------
# piper_train.tools.prepare_bilingual_dataset.process_en_dataset
# ---------------------------------------------------------------------------


class _FakePhonemizer:
    def __init__(self, *_args, **_kwargs):
        pass

    def phonemize_with_prosody(self, text):
        return ["a"], [None]


def _run_process_en(monkeypatch, tmp_path, lines: list[str], **kwargs):
    from piper_train.tools import prepare_bilingual_dataset as pbd  # noqa: PLC0415

    en_dir = tmp_path / "lj"
    _write(en_dir / "metadata.csv", lines)
    for line in lines:
        _write(en_dir / "wavs" / f"{line.split('|')[0]}.wav", [])

    def _fake_cache(wav_path, cache_dir, _detector, _sr):
        stem = Path(wav_path).stem
        return Path(cache_dir) / f"{stem}.pt", Path(cache_dir) / f"{stem}.spec.pt"

    monkeypatch.setattr(pbd, "MultilingualPhonemizer", _FakePhonemizer)
    monkeypatch.setattr(pbd, "make_silence_detector", lambda: None)
    monkeypatch.setattr(pbd, "cache_norm_audio", _fake_cache)

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    return pbd.process_en_dataset(
        en_dir,
        {"a": [10], "_": [0]},
        22050,
        cache_dir,
        en_speaker_id_offset=7,
        workers=1,
        multi_speaker=True,
        **kwargs,
    )


def _stems(utts: list[dict]) -> list[str]:
    return sorted(Path(u["audio_path"]).stem for u in utts)


@pytest.mark.unit
def test_prepare_bilingual_en_counts_the_first_line_speaker(monkeypatch, tmp_path):
    # Speaker 100 has 3 lines (the first line is one), speaker 200 has 2.
    # Skipping line 1 makes it 2 vs 2, and 200 (seen first) wins the tie.
    lines = [
        "100_a|first line.|first line.",
        "200_a|b.|b.",
        "200_b|c.|c.",
        "100_b|d.|d.",
        "100_c|e.|e.",
    ]
    utts, speaker_id_map = _run_process_en(monkeypatch, tmp_path, lines, max_speakers=1)
    assert speaker_id_map == {"100": 7}
    assert _stems(utts) == ["100_a", "100_b", "100_c"]
    assert {u["speaker_id"] for u in utts} == {7}


@pytest.mark.unit
def test_prepare_bilingual_en_min_utterances_keeps_the_first_line(
    monkeypatch, tmp_path
):
    # Each speaker has 2 lines; skipping line 1 left speaker 100 with 1.
    lines = [
        "100_a|first line.|first line.",
        "200_a|b.|b.",
        "100_b|c.|c.",
        "200_b|d.|d.",
    ]
    utts, speaker_id_map = _run_process_en(
        monkeypatch, tmp_path, lines, min_utterances_per_speaker=2
    )
    assert set(speaker_id_map) == {"100", "200"}
    assert _stems(utts) == ["100_a", "100_b", "200_a", "200_b"]


@pytest.mark.unit
def test_prepare_bilingual_en_no_speaker_left_is_a_clear_error(monkeypatch, tmp_path):
    # min_utterances_per_speaker removes every speaker.  The log line after the
    # filter indexed the empty list and stopped with a bare IndexError.
    lines = ["100_a|a.|a.", "200_a|b.|b."]
    with pytest.raises(ValueError, match="at least 5 utterances"):
        _run_process_en(monkeypatch, tmp_path, lines, min_utterances_per_speaker=5)


# ---------------------------------------------------------------------------
# filter_utterances.ProcessUtterance.get_duration: peak normalisation
# ---------------------------------------------------------------------------


def _duration_with_samples(monkeypatch, tmp_path, samples):
    import numpy as np  # noqa: PLC0415

    from piper_train import filter_utterances as fu  # noqa: PLC0415

    seen = {}

    def _fake_trim(audio, *_args, **_kwargs):
        seen["audio"] = np.array(audio, copy=True)
        return 0.0, None

    monkeypatch.setattr(
        fu.subprocess,
        "check_output",
        lambda *_a, **_k: np.asarray(samples, dtype=np.int16).tobytes(),
    )
    monkeypatch.setattr(fu, "make_silence_detector", object)
    monkeypatch.setattr(fu, "trim_silence", _fake_trim)
    duration = fu.ProcessUtterance().get_duration(tmp_path / "x.wav")
    return duration, seen["audio"]


@pytest.mark.unit
def test_filter_utterances_duration_normalises_by_absolute_peak(monkeypatch, tmp_path):
    import numpy as np  # noqa: PLC0415

    # Only negative samples: dividing by abs(max) flipped the sign and scaled
    # by the smallest magnitude instead of the peak.
    duration, audio = _duration_with_samples(
        monkeypatch, tmp_path, [-1000, -2000, -4000, -100] * 400
    )
    assert np.isfinite(audio).all()
    assert float(np.max(np.abs(audio))) == pytest.approx(1.0)
    assert float(audio.min()) == pytest.approx(-1.0)
    assert duration == pytest.approx(1600 / 16000.0)


@pytest.mark.unit
def test_filter_utterances_duration_of_silence_has_no_nan(monkeypatch, tmp_path):
    import numpy as np  # noqa: PLC0415

    duration, audio = _duration_with_samples(monkeypatch, tmp_path, [0] * 1600)
    assert np.isfinite(audio).all()
    assert duration == pytest.approx(0.1)
