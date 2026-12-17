"""Tests for ``--max-spec-length`` filtering in ``PiperDataset.load_dataset``.

Issue #1035: the filter estimated the frame count from the spec cache file
size assuming float32 (4 bytes per element), but the caches are written as
float16 (``.half()`` in ``norm_audio`` and ``prepare_multilingual_dataset``).
The estimate came out at about half the real length, so utterances up to
about twice ``max_spec_length`` slipped through.

These tests write real spec caches in every format the loader accepts and
check that the frame count used by the filter equals the real one, and that
an utterance exactly at the limit is kept while one frame over is dropped.
"""

import json

import numpy as np
import pytest


torch = pytest.importorskip("torch")

pytestmark = pytest.mark.unit

from piper_train.vits import dataset as dataset_mod  # noqa: E402
from piper_train.vits.dataset import PiperDataset  # noqa: E402


FILTER_LENGTH = 1024
SPEC_CHANNELS = FILTER_LENGTH // 2 + 1  # 513


def _write_spec(path, num_frames, fmt, dtype):
    """Write a [SPEC_CHANNELS, num_frames] spectrogram cache in ``fmt``."""
    spec = torch.rand(SPEC_CHANNELS, num_frames).to(dtype)
    if fmt == "pt":
        torch.save(spec, path)
    elif fmt == "pt_legacy":
        torch.save(spec, path, _use_new_zipfile_serialization=False)
    elif fmt == "npy":
        # np.save appends ".npy" when missing, so write through a handle.
        with open(path, "wb") as f:
            np.save(f, spec.numpy())
    else:
        raise AssertionError(fmt)


_SUFFIX = {"pt": ".spec.pt", "pt_legacy": ".spec.pt", "npy": ".spec.npy"}
_FORMATS = ["pt", "npy"]
_DTYPES = [torch.float16, torch.float32]


def _write_dataset(tmp_path, frames_by_stem, fmt, dtype, suffix=None):
    """Write spec caches plus a dataset.jsonl that references them."""
    suffix = suffix or _SUFFIX[fmt]
    lines = []
    for stem, num_frames in frames_by_stem.items():
        spec_path = tmp_path / f"{stem}{suffix}"
        _write_spec(spec_path, num_frames, fmt, dtype)
        lines.append(
            json.dumps(
                {
                    "phoneme_ids": [1, 2, 3],
                    "audio_norm_path": f"{stem}.pt",
                    "audio_spec_path": spec_path.name,
                    "text": stem,
                }
            )
        )
    dataset_path = tmp_path / "dataset.jsonl"
    dataset_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dataset_path


def _kept(dataset_path, max_spec_length):
    return [
        utt.text
        for utt in PiperDataset.load_dataset(
            dataset_path,
            max_spec_length=max_spec_length,
            filter_length=FILTER_LENGTH,
        )
    ]


# ---------------------------------------------------------------------------
# Frame count read from the cache file
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", [*_FORMATS, "pt_legacy"])
@pytest.mark.parametrize("dtype", _DTYPES, ids=["fp16", "fp32"])
@pytest.mark.parametrize("num_frames", [1, 37, 700, 1399])
def test_spec_num_frames_matches_actual(tmp_path, fmt, dtype, num_frames):
    spec_path = tmp_path / f"u{_SUFFIX[fmt]}"
    _write_spec(spec_path, num_frames, fmt, dtype)

    assert dataset_mod._spec_num_frames(spec_path) == num_frames


def test_spec_num_frames_npy_saved_with_pt_extension(tmp_path):
    """``_load_tensor`` falls back to numpy for a .pt that is really .npy."""
    spec_path = tmp_path / "u.spec.pt"
    _write_spec(spec_path, 321, "npy", torch.float16)

    assert dataset_mod._spec_num_frames(spec_path) == 321


def test_spec_num_frames_uses_shape_not_storage_size(tmp_path):
    """A saved view keeps its whole storage; the frame count is the view's."""
    full = torch.rand(SPEC_CHANNELS, 900).half()
    view = full[:, 100:400]
    spec_path = tmp_path / "u.spec.pt"
    torch.save(view, spec_path)

    assert dataset_mod._spec_num_frames(spec_path) == 300


# ---------------------------------------------------------------------------
# Filtering in load_dataset
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", _FORMATS)
@pytest.mark.parametrize("dtype", _DTYPES, ids=["fp16", "fp32"])
def test_max_spec_length_boundary(tmp_path, fmt, dtype):
    """At the limit is kept; one frame over the limit is dropped."""
    limit = 700
    dataset_path = _write_dataset(
        tmp_path,
        {"short": 10, "at_limit": limit, "over_by_one": limit + 1},
        fmt,
        dtype,
    )

    assert _kept(dataset_path, limit) == ["short", "at_limit"]


@pytest.mark.parametrize("fmt", _FORMATS)
def test_fp16_cache_up_to_twice_the_limit_is_dropped(tmp_path, fmt):
    """Regression for #1035: fp16 caches up to ~2x the limit used to pass."""
    limit = 700
    dataset_path = _write_dataset(
        tmp_path,
        {"ok": 600, "x1_5": 1050, "x1_99": 1399},
        fmt,
        torch.float16,
    )

    assert _kept(dataset_path, limit) == ["ok"]


def test_max_spec_length_none_keeps_everything_without_reading(tmp_path, monkeypatch):
    dataset_path = _write_dataset(tmp_path, {"a": 5, "b": 5000}, "pt", torch.float16)

    def _fail(_path):
        raise AssertionError("spec files must not be read when no limit is set")

    monkeypatch.setattr(dataset_mod, "_spec_num_frames", _fail)

    assert _kept(dataset_path, None) == ["a", "b"]


def test_clearly_short_specs_skip_header_read(tmp_path, monkeypatch):
    """Files whose size alone proves they fit must not be opened.

    Keeps dataset init close to the old stat-only cost: only utterances that
    could be near or over the limit pay for reading the cache header.
    """
    limit = 700
    dataset_path = _write_dataset(
        tmp_path,
        {"short": 100, "long": 1200},
        "pt",
        torch.float16,
    )
    real = dataset_mod._spec_num_frames
    read = []

    def _spy(path):
        read.append(path.name)
        return real(path)

    monkeypatch.setattr(dataset_mod, "_spec_num_frames", _spy)

    assert _kept(dataset_path, limit) == ["short"]
    assert read == ["long.spec.pt"]


def test_missing_spec_file_is_skipped_not_fatal(tmp_path):
    dataset_path = tmp_path / "dataset.jsonl"
    dataset_path.write_text(
        json.dumps(
            {
                "phoneme_ids": [1, 2, 3],
                "audio_norm_path": "missing.pt",
                "audio_spec_path": "missing.spec.pt",
                "text": "missing",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    assert _kept(dataset_path, 700) == []


# ---------------------------------------------------------------------------
# Header reader internals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32], ids=str
)
def test_torch_zip_shape_reads_header_only(tmp_path, monkeypatch, dtype):
    """The zip reader must give the shape itself, not fall back to torch.load."""
    spec_path = tmp_path / "u.spec.pt"
    torch.save(torch.rand(SPEC_CHANNELS, 123).to(dtype), spec_path)

    def _no_load(*_args, **_kwargs):
        raise AssertionError("torch.load must not be called for zip caches")

    monkeypatch.setattr(torch, "load", _no_load)

    assert dataset_mod._torch_zip_shape(spec_path) == (SPEC_CHANNELS, 123)
    assert dataset_mod._spec_num_frames(spec_path) == 123


def test_torch_zip_shape_rejects_unexpected_globals():
    import io
    import pickle

    class _Evil:
        def __reduce__(self):
            import os

            return (os.system, ("echo pwned",))

    payload = pickle.dumps(_Evil(), protocol=2)
    with pytest.raises(pickle.UnpicklingError):
        dataset_mod._TensorShapeUnpickler(io.BytesIO(payload)).load()


# ---------------------------------------------------------------------------
# Wiring: python -m piper_train --max-spec-length -> PiperDataset (#1040)
# ---------------------------------------------------------------------------


def _run_main_collect_texts(monkeypatch, tmp_path, frames_by_stem, extra_args):
    """Drive the real ``main()`` and the real ``VitsModel._load_datasets``.

    Only the model body and the Trainer are stand-ins, so the path from the
    CLI through ``VitsModel``'s hparams to ``PiperDataset`` is what is tested.
    Returns the texts of every utterance in the train/val/test splits.
    """
    import sys

    from pytorch_lightning.utilities.parsing import AttributeDict
    from torch import nn

    import piper_train.__main__ as train_main

    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    _write_dataset(dataset_dir, frames_by_stem, "pt", torch.float16)
    (dataset_dir / "config.json").write_text(
        json.dumps(
            {"num_symbols": 10, "num_speakers": 1, "audio": {"sample_rate": 22050}}
        ),
        encoding="utf-8",
    )

    loaded: dict = {}
    real_vits = train_main.VitsModel

    class DatasetOnlyVits(nn.Module):
        add_model_specific_args = staticmethod(real_vits.add_model_specific_args)

        def __init__(self, **kwargs):
            super().__init__()
            # The real VitsModel always has filter_length in its hparams.
            self.hparams = AttributeDict({"filter_length": 1024, **kwargs})
            self.model_g = nn.Linear(1, 1)
            self.model_d = nn.Linear(1, 1)
            real_vits._load_datasets(
                self,
                kwargs["validation_split"],
                kwargs["num_test_examples"],
                kwargs.get("max_phoneme_ids"),
            )
            # random_split subsets; read the utterance list, not __getitem__
            # (that would load audio this test does not write).
            loaded["texts"] = sorted(
                split.dataset.utterances[i].text
                for split in (
                    self._train_dataset,
                    self._val_dataset,
                    self._test_dataset,
                )
                for i in split.indices
            )

    class NoopTrainer:
        def fit(self, model, ckpt_path=None):
            pass

    monkeypatch.setattr(train_main, "VitsModel", DatasetOnlyVits)
    monkeypatch.setattr(train_main, "WANDB_AVAILABLE", False)
    monkeypatch.setattr(train_main, "_build_trainer", lambda *a, **k: NoopTrainer())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "piper_train",
            "--dataset-dir",
            str(dataset_dir),
            "--default_root_dir",
            str(tmp_path / "out"),
            "--accelerator",
            "cpu",
            "--devices",
            "1",
            "--no-wavlm",
            "--batch-size",
            "2",
            "--validation-split",
            "0",
            "--num-test-examples",
            "0",
            *extra_args,
        ],
    )
    train_main.main()
    return loaded["texts"]


_WIRING_FRAMES = {"short": 50, "at_limit": 100, "over_limit": 101, "long": 400}


def test_cli_max_spec_length_excludes_long_utterances(monkeypatch, tmp_path):
    texts = _run_main_collect_texts(
        monkeypatch, tmp_path, _WIRING_FRAMES, ["--max-spec-length", "100"]
    )

    assert texts == ["at_limit", "short"]


def test_cli_without_max_spec_length_keeps_every_utterance(monkeypatch, tmp_path):
    """No flag means no length filter, as before the option was wired."""
    texts = _run_main_collect_texts(monkeypatch, tmp_path, _WIRING_FRAMES, [])

    assert texts == ["at_limit", "long", "over_limit", "short"]


def test_load_datasets_logs_the_excluded_count(monkeypatch, tmp_path, caplog):
    import logging

    with caplog.at_level(logging.INFO):
        _run_main_collect_texts(
            monkeypatch, tmp_path, _WIRING_FRAMES, ["--max-spec-length", "100"]
        )

    messages = [r.getMessage() for r in caplog.records]
    assert any(
        "Excluded 2 utterance(s)" in m and "max_spec_length=100" in m
        for m in messages
    ), messages


def test_vits_model_default_max_spec_length_is_none():
    """Callers that build VitsModel directly must not start filtering either."""
    import inspect

    from piper_train.vits.lightning import VitsModel

    param = inspect.signature(VitsModel.__init__).parameters["max_spec_length"]
    assert param.default is None


def test_cli_max_spec_length_default_and_help():
    from piper_train.__main__ import create_parser

    parser = create_parser()
    (action,) = [a for a in parser._actions if "--max-spec-length" in a.option_strings]
    help_text = " ".join(action.help.split())

    assert action.default is None
    assert "NOT applied" not in help_text
    assert "exclude" in help_text.lower()


@pytest.mark.parametrize("value", ["0", "-5"])
def test_cli_max_spec_length_rejects_non_positive(value):
    from piper_train.__main__ import create_parser

    parser = create_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["--dataset-dir", "d", "--batch-size", "2", "--max-spec-length", value]
        )
