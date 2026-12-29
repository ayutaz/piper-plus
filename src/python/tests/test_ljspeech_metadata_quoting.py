"""``"`` in the text of a ``|``-separated metadata file is a literal character.

LJSpeech (``id|text`` / ``id|speaker|text``) and Mycroft (``id|text|length``)
metadata are split on ``|`` only.  The readers used :func:`csv.reader` with its
default quoting, so a text that began with ``"`` lost its quotes, and one whose
``"`` was never closed swallowed the following lines into one utterance:
822 LibriTTS-R lines became 765 utterances without a warning.  The writers of
``select_speaker`` / ``filter_utterances`` wrapped such texts in quotes and
doubled the inner ones, so a row did not come back as it went in.

Every test goes through the tool's entry point (``preprocess`` CLI, public
function or ``main``).
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import pytest


# preprocess, prepare_bilingual_dataset and filter_utterances import
# norm_audio, which needs torch; the Windows CI job does not install the
# train extra.
pytest.importorskip("torch", reason="torch required to import preprocess")

# One row per kind of ``"``.  The unclosed one must not swallow the rows
# after it, so it is not the last row.
TEXTS = [
    '"Hello," she said.',
    'He said "hi" to me.',
    '"Never closed, this must not swallow the next lines.',
    "A plain line after it.",
    'An open quote in the middle " of a line.',
    '"Fully quoted line."',
    'Doubled "" quotes stay doubled.',
    "The last line.",
]


def _ids() -> list[str]:
    return [f"utt{i:02d}" for i in range(len(TEXTS))]


def _write(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def _run_preprocess(in_dir: Path, out_dir: Path, *extra: str) -> list[dict]:
    cmd = [
        sys.executable,
        "-m",
        "piper_train.preprocess",
        "--input-dir",
        str(in_dir),
        "--output-dir",
        str(out_dir),
        "--language",
        "en",
        "--sample-rate",
        "22050",
        "--max-workers",
        "1",
        "--skip-audio",
        *extra,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr[-4000:]}"
    lines = (out_dir / "dataset.jsonl").read_text("utf-8").splitlines()
    return [json.loads(line) for line in lines]


def _text_by_id(rows: list[dict]) -> dict[str, str]:
    return {Path(row["audio_path"]).stem: row["text"] for row in rows}


# ---------------------------------------------------------------------------
# python -m piper_train.preprocess
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_preprocess_ljspeech_single_speaker_keeps_every_row(tmp_path):
    in_dir = tmp_path / "in"
    _write(
        in_dir / "metadata.csv",
        [f"{i}|{t}" for i, t in zip(_ids(), TEXTS, strict=True)],
    )
    rows = _run_preprocess(
        in_dir, tmp_path / "out", "--dataset-format", "ljspeech", "--single-speaker"
    )
    assert len(rows) == len(TEXTS)
    assert _text_by_id(rows) == dict(zip(_ids(), TEXTS, strict=True))


@pytest.mark.integration
def test_preprocess_ljspeech_multi_speaker_keeps_every_row(tmp_path):
    in_dir = tmp_path / "in"
    speakers = [f"spk{i % 2}" for i in range(len(TEXTS))]
    _write(
        in_dir / "metadata.csv",
        [f"{i}|{s}|{t}" for i, s, t in zip(_ids(), speakers, TEXTS, strict=True)],
    )
    rows = _run_preprocess(in_dir, tmp_path / "out", "--dataset-format", "ljspeech")
    assert len(rows) == len(TEXTS)
    assert _text_by_id(rows) == dict(zip(_ids(), TEXTS, strict=True))
    assert {Path(r["audio_path"]).stem: r["speaker"] for r in rows} == dict(
        zip(_ids(), speakers, strict=True)
    )


@pytest.mark.integration
def test_preprocess_mycroft_keeps_every_row(tmp_path):
    in_dir = tmp_path / "in"
    _write(
        in_dir / "voice" / "voice-metadata.txt",
        [f"{i}.wav|{t}|1.0" for i, t in zip(_ids(), TEXTS, strict=True)],
    )
    rows = _run_preprocess(
        in_dir, tmp_path / "out", "--dataset-format", "mycroft", "--single-speaker"
    )
    assert len(rows) == len(TEXTS)
    assert _text_by_id(rows) == dict(zip(_ids(), TEXTS, strict=True))


# ---------------------------------------------------------------------------
# piper_train.tools.prepare_bilingual_dataset.process_en_dataset
# ---------------------------------------------------------------------------


class _FakePhonemizer:
    def __init__(self, *_args, **_kwargs):
        pass

    def phonemize_with_prosody(self, text):
        return ["a"], [None]


@pytest.mark.unit
def test_prepare_bilingual_en_dataset_keeps_every_row(tmp_path, monkeypatch):
    from piper_train.tools import prepare_bilingual_dataset as pbd  # noqa: PLC0415

    en_dir = tmp_path / "lj"
    _write(
        en_dir / "metadata.csv",
        [f"{i}|{t}|{t}" for i, t in zip(_ids(), TEXTS, strict=True)],
    )
    for utt_id in _ids():
        _write(en_dir / "wavs" / f"{utt_id}.wav", [])

    def _fake_cache(wav_path, cache_dir, _detector, _sr):
        stem = Path(wav_path).stem
        return Path(cache_dir) / f"{stem}.pt", Path(cache_dir) / f"{stem}.spec.pt"

    monkeypatch.setattr(pbd, "MultilingualPhonemizer", _FakePhonemizer)
    monkeypatch.setattr(pbd, "make_silence_detector", lambda: None)
    monkeypatch.setattr(pbd, "cache_norm_audio", _fake_cache)

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    utts, _ = pbd.process_en_dataset(
        en_dir,
        {"a": [10], "_": [0]},
        22050,
        cache_dir,
        en_speaker_id_offset=0,
        workers=1,
        multi_speaker=False,
    )
    assert len(utts) == len(TEXTS)
    assert _text_by_id(utts) == dict(zip(_ids(), TEXTS, strict=True))


# ---------------------------------------------------------------------------
# select_speaker / filter_utterances (stdin -> stdout)
# ---------------------------------------------------------------------------


def _run_main(monkeypatch, module, argv: list[str], stdin_text: str) -> str:
    stdout = io.StringIO()
    monkeypatch.setattr(sys, "argv", [module.__name__, *argv])
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin_text))
    monkeypatch.setattr(sys, "stdout", stdout)
    module.main()
    return stdout.getvalue()


@pytest.mark.unit
def test_select_speaker_passes_quotes_through(monkeypatch):
    from piper_train import select_speaker  # noqa: PLC0415

    stdin_text = "".join(f"{i}|spk|{t}\n" for i, t in zip(_ids(), TEXTS, strict=True))
    out = _run_main(monkeypatch, select_speaker, ["--speaker-name", "spk"], stdin_text)
    assert out.splitlines() == [f"{i}|{t}" for i, t in zip(_ids(), TEXTS, strict=True)]


@pytest.mark.unit
def test_filter_utterances_passes_quotes_through(monkeypatch, tmp_path):
    from piper_train import filter_utterances as fu  # noqa: PLC0415

    class _FixedRate:
        """Every utterance has the same rate, so none is filtered out."""

        def __call__(self, utt_id, text, _wav_path, speaker):
            duration = float(len(fu._PUNCTUATION.sub("", text)))
            return fu.Utterance(utt_id, text, duration, speaker)

    monkeypatch.setattr(fu.shutil, "which", lambda _name: "/usr/bin/ffprobe")
    monkeypatch.setattr(fu, "ProcessUtterance", _FixedRate)

    stdin_text = "".join(f"{i}|{t}\n" for i, t in zip(_ids(), TEXTS, strict=True))
    out = _run_main(monkeypatch, fu, ["--dataset-dir", str(tmp_path)], stdin_text)
    assert out.splitlines() == [f"{i}|{t}" for i, t in zip(_ids(), TEXTS, strict=True)]
