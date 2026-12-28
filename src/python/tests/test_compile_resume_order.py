"""``--compile`` must not stop a checkpoint's weights from loading (issue #1030).

``main()`` used to wrap ``model_g`` / ``model_d`` with ``torch.compile`` before
any checkpoint was read. The wrapper renames every state_dict key to
``model_g._orig_mod.*``, the checkpoint keys have no ``_orig_mod`` segment, and
the ``strict=False`` loads then matched nothing: fine-tuning silently started
from random weights and still exited 0.

These tests drive the real ``main()`` with a tiny stand-in for ``VitsModel``
and a fake Trainer, so the order of compile and load inside ``main()`` is what
is under test, not a copy of it.
"""

from __future__ import annotations

import json
import sys

import pytest


torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

import piper_train.__main__ as train_main  # noqa: E402


def _canonical(state_dict: dict) -> dict:
    return {
        ".".join(p for p in k.split(".") if p != "_orig_mod"): v
        for k, v in state_dict.items()
    }


class TinyVits(nn.Module):
    """Just enough of ``VitsModel`` for ``main()``'s load and compile code."""

    # create_parser() asks the model class for its CLI flags.
    add_model_specific_args = staticmethod(train_main.VitsModel.add_model_specific_args)

    def __init__(self, **_kwargs):
        super().__init__()
        self.model_g = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
        self.model_d = nn.Sequential(nn.Linear(2, 1))
        self.pqmf_lineage = {"switched_from": None, "source_global_step": None}
        self.pqmf_loaded_global_step = None

    # The loads also hand the checkpoint's PQMF bank record over (issue
    # #1444); this model has no PQMF, so there is nothing to switch.
    def restore_pqmf_record(self, checkpoint):
        pass

    def apply_pqmf_bank_option(self, *, source_global_step=None):
        return False


class FakeTrainer:
    """Records what ``fit()`` was handed instead of training."""

    def __init__(self, record: list, fail_on_ckpt_path: bool = False):
        self.record = record
        self.fail_on_ckpt_path = fail_on_ckpt_path

    def fit(self, model, ckpt_path=None):
        if ckpt_path is not None and self.fail_on_ckpt_path:
            # What Lightning raises when the state_dict keys do not line up.
            raise RuntimeError("Error(s) in loading state_dict (simulated)")
        self.record.append(
            {
                "keys": list(model.state_dict().keys()),
                "state": {k: v.detach().clone() for k, v in model.state_dict().items()},
                "ckpt_path": ckpt_path,
            }
        )


def _write_dataset(tmp_path, num_speakers: int):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "config.json").write_text(
        json.dumps(
            {
                "num_symbols": 10,
                "num_speakers": num_speakers,
                "audio": {"sample_rate": 22050},
            }
        ),
        encoding="utf-8",
    )
    (dataset_dir / "dataset.jsonl").write_text("", encoding="utf-8")
    return dataset_dir


def _source_checkpoint(tmp_path) -> tuple:
    torch.manual_seed(42)
    source = TinyVits()
    path = tmp_path / "source.ckpt"
    torch.save(
        {"state_dict": source.state_dict(), "hyper_parameters": {}},
        path,
    )
    return path, source.state_dict()


def _run_main(
    monkeypatch, tmp_path, extra_args, num_speakers, *, fail_on_ckpt_path=False
):
    dataset_dir = _write_dataset(tmp_path, num_speakers)
    record: list = []
    monkeypatch.setattr(train_main, "VitsModel", TinyVits)
    monkeypatch.setattr(train_main, "WANDB_AVAILABLE", False)
    monkeypatch.setattr(
        train_main,
        "_build_trainer",
        lambda *a, **k: FakeTrainer(record, fail_on_ckpt_path=fail_on_ckpt_path),
    )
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
            *extra_args,
        ],
    )
    train_main.main()
    assert record, "trainer.fit() was never reached"
    return record[-1]


def _assert_weights_equal(fitted: dict, expected: dict) -> None:
    got = _canonical(fitted["state"])
    for key, value in expected.items():
        assert key in got, f"{key} missing from the model handed to fit()"
        assert torch.equal(got[key], value), f"{key} was not loaded from the checkpoint"


@pytest.mark.unit
def test_compile_then_multispeaker_checkpoint_loads_weights(monkeypatch, tmp_path):
    ckpt, expected = _source_checkpoint(tmp_path)
    fitted = _run_main(
        monkeypatch,
        tmp_path,
        ["--compile", "--resume-from-multispeaker-checkpoint", str(ckpt)],
        num_speakers=1,
    )
    _assert_weights_equal(fitted, expected)


@pytest.mark.unit
def test_compile_then_single_speaker_checkpoint_loads_weights(monkeypatch, tmp_path):
    ckpt, expected = _source_checkpoint(tmp_path)
    loaded = TinyVits()
    loaded.load_state_dict(expected)
    monkeypatch.setattr(
        TinyVits,
        "load_from_checkpoint",
        classmethod(lambda cls, *a, **k: loaded),
        raising=False,
    )
    fitted = _run_main(
        monkeypatch,
        tmp_path,
        ["--compile", "--resume_from_single_speaker_checkpoint", str(ckpt)],
        num_speakers=2,
    )
    _assert_weights_equal(fitted, expected)


@pytest.mark.unit
def test_compile_then_resume_fallback_loads_weights(monkeypatch, tmp_path):
    ckpt, expected = _source_checkpoint(tmp_path)
    fitted = _run_main(
        monkeypatch,
        tmp_path,
        ["--compile", "--resume_from_checkpoint", str(ckpt)],
        num_speakers=1,
        fail_on_ckpt_path=True,
    )
    assert fitted["ckpt_path"] is None
    _assert_weights_equal(fitted, expected)


@pytest.mark.unit
def test_compile_keeps_state_dict_keys_canonical(monkeypatch, tmp_path):
    """Lightning's own ``ckpt_path`` restore loads strictly by key.

    If ``--compile`` renames the keys, ``trainer.fit(ckpt_path=...)`` can never
    restore a checkpoint, and every checkpoint the run saves is spelled
    differently from an uncompiled run's.
    """
    fitted = _run_main(monkeypatch, tmp_path, ["--compile"], num_speakers=1)
    assert not [k for k in fitted["keys"] if "_orig_mod" in k]


@pytest.mark.unit
def test_multispeaker_checkpoint_with_no_matching_key_is_an_error(tmp_path):
    path = tmp_path / "unrelated.ckpt"
    torch.save(
        {
            "state_dict": {"something.else.weight": torch.zeros(3)},
            "hyper_parameters": {},
        },
        path,
    )
    with pytest.raises(RuntimeError, match="no key"):
        train_main.load_multispeaker_checkpoint(str(path), TinyVits())


@pytest.mark.unit
def test_wrapped_model_still_loads_canonical_checkpoint(tmp_path):
    """A model compiled the old way (wrapper) still receives the weights."""
    ckpt, expected = _source_checkpoint(tmp_path)
    model = TinyVits()
    model.model_g = torch.compile(model.model_g)
    train_main.load_multispeaker_checkpoint(str(ckpt), model)
    _assert_weights_equal({"state": model.state_dict()}, expected)


@pytest.mark.unit
@pytest.mark.parametrize("saved_by_old_compile", [False, True])
def test_compiled_vits_model_restores_strictly(make_vits_model, saved_by_old_compile):
    """Lightning's ``ckpt_path`` restore path on the real ``VitsModel``.

    Lightning calls ``on_load_checkpoint`` and then ``load_state_dict`` with
    ``strict=True``. After ``compile_submodules`` that must still accept both
    an uncompiled run's checkpoint and one written by a run compiled the old
    way (``model_g._orig_mod.*`` keys).
    """
    torch.manual_seed(0)
    source = make_vits_model()
    saved = {k: v.detach().clone() for k, v in source.state_dict().items()}
    if saved_by_old_compile:
        saved = {
            k.replace("model_g.", "model_g._orig_mod.", 1).replace(
                "model_d.", "model_d._orig_mod.", 1
            ): v
            for k, v in saved.items()
        }

    torch.manual_seed(1)
    target = make_vits_model()
    train_main.compile_submodules(target)
    checkpoint = {"state_dict": saved}
    target.on_load_checkpoint(checkpoint)
    target.load_state_dict(checkpoint["state_dict"], strict=True)

    for key, value in source.state_dict().items():
        assert torch.equal(target.state_dict()[key], value), key
