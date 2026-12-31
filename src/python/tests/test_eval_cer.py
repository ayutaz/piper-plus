"""Tests for ``piper_train.tools.eval_cer`` (issue #1443).

CER as on the research branch ``feat/zero-shot-speaker-identity``: NFKC, then
every character of the Unicode categories P (punctuation), Z (separators)
and S (symbols) is removed from both texts; the character Levenshtein
distance is divided by the length of the normalized reference and is not
capped at 1. The recognizer is a function from a wav path to a transcript, so
it can be swapped.
"""

from __future__ import annotations

import json
import pathlib
import sys
import types

import pytest

from piper_train.tools import eval_cer


pytestmark = pytest.mark.unit


# --- normalization ---------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("こんにちは、世界。", "こんにちは世界"),  # P: 、。
        ("今日は いい 天気", "今日はいい天気"),  # Z: ideographic + ASCII space
        ("Ｈｅｌｌｏ！", "Hello"),  # full-width letters -> ASCII, ! removed
        ("ｶﾞｷﾞ", "ガギ"),  # half-width katakana and its voicing mark
        ("１２３", "123"),  # full-width digits are kept as digits
        ("♪ラララ〜+", "ラララ"),  # S: ♪ +, Pd: 〜 (wave dash)
        ("「はい」…", "はい"),  # brackets and the ellipsis
    ],
)
def test_normalize_removes_punctuation_separators_and_symbols(raw, expected):
    assert eval_cer.normalize_text(raw) == expected


# --- CER (hand computed) -------------------------------------------------------


def test_identical_texts_after_normalization_have_zero_error():
    assert eval_cer.cer("こんにちは、世界。", "こんにちは 世界") == 0.0


def test_one_substitution_over_the_reference_length():
    assert eval_cer.cer("あいう", "あいえ") == pytest.approx(1 / 3)


def test_insertions_and_deletions_count_one_each():
    assert eval_cer.cer("あいう", "あう") == pytest.approx(1 / 3)
    assert eval_cer.cer("あいう", "ああいう") == pytest.approx(1 / 3)


def test_error_above_one_is_not_capped():
    assert eval_cer.cer("あ", "いうえ") == pytest.approx(3.0)


def test_an_empty_reference_after_normalization_is_an_error():
    with pytest.raises(ValueError, match="empty"):
        eval_cer.cer("、。！", "あ")


# --- evaluating clips with an injected recognizer -------------------------------


def test_evaluate_clips_reports_every_clip_and_the_median(tmp_path):
    hyps = {"a": "あいう", "b": "あいえ", "c": "かきくけこ"}
    pairs = [(tmp_path / f"{k}.wav", "あいう") for k in ("a", "b", "c")]
    out = eval_cer.evaluate_clips(pairs, lambda p: hyps[pathlib.Path(p).stem])
    assert out["per_file"]["a"]["cer"] == 0.0
    assert out["per_file"]["b"]["cer"] == pytest.approx(1 / 3)
    assert out["per_file"]["c"]["cer"] == pytest.approx(5 / 3)
    assert out["per_file"]["c"]["transcript"] == "かきくけこ"
    assert out["cer_median"] == pytest.approx(1 / 3)
    assert out["n_clips"] == 3


def test_evaluate_clips_with_no_clip_is_an_error():
    with pytest.raises(ValueError, match="no clip"):
        eval_cer.evaluate_clips([], lambda p: "")


def test_a_recognizer_that_does_not_return_text_is_an_error(tmp_path):
    with pytest.raises(TypeError, match="string"):
        eval_cer.evaluate_clips([(tmp_path / "a.wav", "あ")], lambda p: None)


# --- CLI with precomputed transcripts (no ASR model) ------------------------------


def _clips(root: pathlib.Path, ids):
    root.mkdir(parents=True, exist_ok=True)
    for i in ids:
        (root / f"{i}.wav").write_bytes(b"")  # only the stem is read
    return root


def test_cli_scores_precomputed_transcripts(tmp_path):
    clips = _clips(tmp_path / "clips", ["t0", "t1"])
    texts = tmp_path / "texts.tsv"
    texts.write_text("t0\tあいう\nt1\tかきく\nt9\tunused\n", encoding="utf-8")
    hyps = tmp_path / "hyp.tsv"
    hyps.write_text("t0\tあいう\nt1\tかきこ\n", encoding="utf-8")
    out = tmp_path / "cer.json"
    code = eval_cer.main(
        [
            "--clips-dir", str(clips),
            "--texts", str(texts),
            "--transcripts", str(hyps),
            "--json-out", str(out),
        ]
    )  # fmt: skip
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["schema"] == eval_cer.SCHEMA
    assert report["asr"] == {"backend": "transcripts", "path": str(hyps)}
    assert report["cer_median"] == pytest.approx(1 / 6)
    assert report["normalization"].startswith("NFKC")


def test_cli_a_clip_without_a_reference_text_is_an_error(tmp_path):
    clips = _clips(tmp_path / "clips", ["t0", "t1"])
    texts = tmp_path / "texts.tsv"
    texts.write_text("t0\tあいう\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="t1"):
        eval_cer.main(
            [
                "--clips-dir",
                str(clips),
                "--texts",
                str(texts),
                "--transcripts",
                str(texts),
            ]
        )


def test_cli_an_empty_clip_directory_is_an_error(tmp_path):
    clips = _clips(tmp_path / "clips", [])
    texts = tmp_path / "texts.tsv"
    texts.write_text("t0\tあ\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no wav"):
        eval_cer.main(
            [
                "--clips-dir",
                str(clips),
                "--texts",
                str(texts),
                "--transcripts",
                str(texts),
            ]
        )


def test_cli_duplicate_text_ids_are_an_error(tmp_path):
    clips = _clips(tmp_path / "clips", ["t0"])
    texts = tmp_path / "texts.tsv"
    texts.write_text("t0\tあ\nt0\tい\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="duplicate"):
        eval_cer.main(
            [
                "--clips-dir",
                str(clips),
                "--texts",
                str(texts),
                "--transcripts",
                str(texts),
            ]
        )


def test_the_whisper_backend_is_loaded_lazily_with_the_research_defaults(monkeypatch):
    calls = {}

    def fake_pipeline(task, model, device, **kwargs):
        calls.update(task=task, model=model, device=device, **kwargs)

        def run(path, generate_kwargs):
            calls["generate_kwargs"] = generate_kwargs
            return {"text": "あ"}

        return run

    # A stand-in module: the real transformers would download whisper-small.
    monkeypatch.setitem(
        sys.modules, "transformers", types.SimpleNamespace(pipeline=fake_pipeline)
    )
    transcribe = eval_cer.build_whisper_transcribe_fn()
    assert transcribe(pathlib.Path("x.wav")) == "あ"
    assert calls["model"] == "openai/whisper-small"
    assert calls["device"] == "cpu"
    assert calls["generate_kwargs"] == {"language": "ja", "task": "transcribe"}
