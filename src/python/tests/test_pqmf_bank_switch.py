"""Explicit switch of a loaded checkpoint's PQMF bank (issue #1444).

Every published MB-iSTFT checkpoint carries the pre-2026-08 (legacy) PQMF
bank, and every load keeps it (``test_pqmf.py``). ``--pqmf-bank canonical``
(hparam ``pqmf_bank="canonical"``) replaces it with the canonical bank after
the load, so the decoder can be retrained against the fixed bank. The default
(``"checkpoint"``) keeps the loaded bank.

A switch is recorded: ``VitsModel.on_save_checkpoint`` writes
``checkpoint["pqmf_bank"]`` and ``export_onnx`` writes the ONNX metadata entry
``piper_plus.pqmf_bank``. ``detect_pqmf_variant`` reports the record next to the
coefficient verdict, so a model moved from the legacy bank is told apart from
one built on the canonical bank.
"""

from __future__ import annotations

import json
import sys

import pytest


torch = pytest.importorskip("torch", reason="torch required")

_FILTERS = ("analysis_filter", "synthesis_filter", "updown_filter")
_SOURCE_STEP = 216326


def _legacy_bank() -> dict:
    from piper_train.vits.mb_istft import legacy_pqmf_coefficients

    return dict(zip(_FILTERS, legacy_pqmf_coefficients(), strict=True))


def _canonical_bank() -> dict:
    from piper_train.vits.mb_istft import PQMF

    return {k: v.clone() for k, v in PQMF(subbands=4).state_dict().items()}


def _tiny_model(num_speakers=1, **overrides):
    from piper_train.vits.lightning import VitsModel

    params = {
        "num_symbols": 20,
        "num_speakers": num_speakers,
        "num_languages": 1,
        "dataset": None,
        "hidden_channels": 16,
        "inter_channels": 16,
        "filter_channels": 32,
        "n_layers": 1,
        "upsample_initial_channel": 32,
        "resblock": "2",
        "resblock_kernel_sizes": (3,),
        "resblock_dilation_sizes": ((1, 2),),
        "use_wavlm_discriminator": False,
        "use_sdp": False,
    }
    params.update(overrides)
    return VitsModel(**params)


def _assert_bank(model, variant: str) -> None:
    expected = _legacy_bank() if variant == "legacy" else _canonical_bank()
    assert model.model_g.dec.pqmf is model.pqmf, "decoder and loss PQMF diverged"
    state = model.state_dict()
    for prefix in ("model_g.dec.pqmf.", "pqmf."):
        for name in _FILTERS:
            assert torch.equal(state[prefix + name], expected[name]), (
                f"{prefix}{name} is not the {variant} bank"
            )


def _source_checkpoint(tmp_path, *, num_speakers=2, bank="legacy", record=None):
    """A Lightning checkpoint standing in for the published zs-v1 ckpts."""
    import pytorch_lightning as pl

    torch.manual_seed(0)
    source = _tiny_model(num_speakers=num_speakers)
    if bank == "legacy":
        source.pqmf.load_state_dict(_legacy_bank())
    ckpt = {
        "state_dict": source.state_dict(),
        "hyper_parameters": dict(source.hparams),
        "pytorch-lightning_version": pl.__version__,
        "global_step": _SOURCE_STEP,
        "epoch": 32,
    }
    if record is not None:
        ckpt["pqmf_bank"] = record
    path = tmp_path / f"{bank}-{num_speakers}.ckpt"
    torch.save(ckpt, path)
    return path


def _saved_record(model) -> dict:
    checkpoint: dict = {}
    model.on_save_checkpoint(checkpoint)
    return checkpoint["pqmf_bank"]


# ---------------------------------------------------------------------------
# Bank identification and the switch itself
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_identify_pqmf_bank():
    from piper_train.vits.mb_istft import PQMF, identify_pqmf_bank

    canonical = PQMF(subbands=4)
    assert identify_pqmf_bank(canonical) == "canonical"
    assert identify_pqmf_bank(canonical.state_dict()) == "canonical"

    legacy = PQMF(subbands=4)
    legacy.load_state_dict(_legacy_bank())
    assert identify_pqmf_bank(legacy) == "legacy"

    other = PQMF(subbands=4)
    with torch.no_grad():
        other.synthesis_filter[0, 0, 5] += 2e-3
    assert identify_pqmf_bank(other) == "unknown"


@pytest.mark.unit
def test_invalid_pqmf_bank_option_is_rejected():
    with pytest.raises(ValueError, match="pqmf_bank"):
        _tiny_model(pqmf_bank="legacy")


@pytest.mark.unit
def test_switch_replaces_the_shared_bank_in_place_and_records_it():
    model = _tiny_model(pqmf_bank="canonical")
    model.pqmf.load_state_dict(_legacy_bank())
    buffer = model.pqmf.synthesis_filter

    assert model.apply_pqmf_bank_option(source_global_step=7) is True
    _assert_bank(model, "canonical")
    assert model.pqmf.synthesis_filter is buffer, "buffers must be updated in place"
    assert _saved_record(model) == {
        "schema": 1,
        "bank": "canonical",
        "switched_from": "legacy",
        "source_global_step": 7,
    }

    # Idempotent: a second call keeps the first switch's record.
    assert model.apply_pqmf_bank_option(source_global_step=99) is False
    assert _saved_record(model)["source_global_step"] == 7


@pytest.mark.unit
def test_default_option_never_switches():
    model = _tiny_model()
    model.pqmf.load_state_dict(_legacy_bank())
    assert model.hparams.pqmf_bank == "checkpoint"
    assert model.apply_pqmf_bank_option(source_global_step=1) is False
    _assert_bank(model, "legacy")
    assert _saved_record(model) == {
        "schema": 1,
        "bank": "legacy",
        "switched_from": None,
        "source_global_step": None,
    }


# ---------------------------------------------------------------------------
# Every load path
# ---------------------------------------------------------------------------


def _load_by_multispeaker_finetune(path, bank_option):
    """``--resume-from-multispeaker-checkpoint`` (Template B fine-tune)."""
    from piper_train import __main__ as train_main

    model = _tiny_model(num_speakers=1, pqmf_bank=bank_option)
    train_main.load_multispeaker_checkpoint(str(path), model)
    return model


def _load_by_load_from_checkpoint(path, bank_option):
    """``VitsModel.load_from_checkpoint`` (export / infer / single-speaker)."""
    from piper_train.vits.lightning import VitsModel

    return VitsModel.load_from_checkpoint(
        str(path), dataset=None, strict=False, pqmf_bank=bank_option
    )


def _load_by_lightning_resume(path, bank_option):
    """``trainer.fit(ckpt_path=...)``: the hook runs, then a strict load."""
    from piper_train.checkpoint_io import load_checkpoint

    model = _tiny_model(num_speakers=2, pqmf_bank=bank_option)
    ckpt = load_checkpoint(path, mmap=False)
    model.on_load_checkpoint(ckpt)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model


def _load_by_single_speaker_transfer(path, bank_option):
    """``--resume_from_single_speaker_checkpoint``: only weights are copied."""
    from piper_train import __main__ as train_main

    model = _tiny_model(num_speakers=2, pqmf_bank=bank_option)
    train_main.transfer_single_speaker_checkpoint(str(path), model)
    return model


_LOADS = [
    _load_by_multispeaker_finetune,
    _load_by_load_from_checkpoint,
    _load_by_lightning_resume,
    _load_by_single_speaker_transfer,
]
_LOAD_IDS = ["multispeaker-finetune", "load_from_checkpoint", "resume", "single"]


@pytest.mark.unit
@pytest.mark.parametrize("load", _LOADS, ids=_LOAD_IDS)
def test_canonical_option_switches_after_every_load_path(tmp_path, load):
    num_speakers = 1 if load is _load_by_single_speaker_transfer else 2
    path = _source_checkpoint(tmp_path, num_speakers=num_speakers)
    model = load(path, "canonical")
    _assert_bank(model, "canonical")
    assert _saved_record(model) == {
        "schema": 1,
        "bank": "canonical",
        "switched_from": "legacy",
        "source_global_step": _SOURCE_STEP,
    }


@pytest.mark.unit
@pytest.mark.parametrize("load", _LOADS, ids=_LOAD_IDS)
def test_default_option_keeps_legacy_after_every_load_path(tmp_path, load):
    num_speakers = 1 if load is _load_by_single_speaker_transfer else 2
    path = _source_checkpoint(tmp_path, num_speakers=num_speakers)
    model = load(path, "checkpoint")
    _assert_bank(model, "legacy")
    assert _saved_record(model)["switched_from"] is None


@pytest.mark.unit
@pytest.mark.parametrize("load", _LOADS, ids=_LOAD_IDS)
def test_loads_keep_the_recorded_switch(tmp_path, load):
    """A model switched earlier keeps its lineage through later loads."""
    num_speakers = 1 if load is _load_by_single_speaker_transfer else 2
    record = {
        "schema": 1,
        "bank": "canonical",
        "switched_from": "legacy",
        "source_global_step": 5,
    }
    path = _source_checkpoint(
        tmp_path, num_speakers=num_speakers, bank="canonical", record=record
    )
    model = load(path, "checkpoint")
    _assert_bank(model, "canonical")
    assert _saved_record(model) == record


@pytest.mark.unit
def test_training_cli_flag(tmp_path):
    from piper_train.__main__ import create_parser

    base = ["--dataset-dir", str(tmp_path), "--batch-size", "2"]
    parser = create_parser()
    assert parser.parse_args(base).pqmf_bank == "checkpoint"
    assert parser.parse_args([*base, "--pqmf-bank", "canonical"]).pqmf_bank == (
        "canonical"
    )
    with pytest.raises(SystemExit):
        parser.parse_args([*base, "--pqmf-bank", "legacy"])


# ---------------------------------------------------------------------------
# The detection tool tells a switched model apart
# ---------------------------------------------------------------------------


def _save_like_lightning(model, path, global_step=0):
    import pytorch_lightning as pl

    ckpt = {
        "state_dict": {
            k: v for k, v in model.state_dict().items() if not k.startswith("model_d.")
        },
        "hyper_parameters": dict(model.hparams),
        "pytorch-lightning_version": pl.__version__,
        "global_step": global_step,
    }
    model.on_save_checkpoint(ckpt)
    torch.save(ckpt, path)
    return path


@pytest.mark.unit
def test_detect_reports_switched_native_and_legacy_checkpoints(tmp_path):
    from piper_train.tools import detect_pqmf_variant as det

    switched = _load_by_multispeaker_finetune(_source_checkpoint(tmp_path), "canonical")
    native = _tiny_model()
    legacy = _load_by_multispeaker_finetune(_source_checkpoint(tmp_path), "checkpoint")
    reports = {
        name: det.detect(_save_like_lightning(model, tmp_path / f"{name}.ckpt"))
        for name, model in (
            ("switched", switched),
            ("native", native),
            ("legacy", legacy),
        )
    }
    assert reports["switched"]["variant"] == "canonical"
    assert reports["switched"]["recorded"]["switched_from"] == "legacy"
    assert reports["native"]["variant"] == "canonical"
    assert reports["native"]["recorded"]["switched_from"] is None
    assert reports["legacy"]["variant"] == "legacy"
    assert reports["legacy"]["recorded"]["bank"] == "legacy"


@pytest.mark.unit
def test_detect_without_record_reports_none(tmp_path):
    from piper_train.tools import detect_pqmf_variant as det

    report = det.detect(_source_checkpoint(tmp_path))
    assert report["variant"] == "legacy"
    assert report["recorded"] is None


@pytest.mark.unit
def test_detect_record_contradicting_the_coefficients_is_unknown(tmp_path, capsys):
    from piper_train.tools import detect_pqmf_variant as det

    record = {
        "schema": 1,
        "bank": "canonical",
        "switched_from": "legacy",
        "source_global_step": 1,
    }
    path = _source_checkpoint(tmp_path, bank="legacy", record=record)
    report = det.detect(path)
    assert report["variant"] == "unknown"
    assert any("recorded" in r and "canonical" in r for r in report["reasons"])
    assert det.main([str(path)]) == 1
    capsys.readouterr()


@pytest.mark.integration
@pytest.mark.parametrize("bank_option", ["checkpoint", "canonical"])
def test_export_records_the_bank_in_onnx_metadata(tmp_path, monkeypatch, bank_option):
    import onnx

    from piper_train import export_onnx
    from piper_train.tools import detect_pqmf_variant as det
    from piper_train.vits.mb_istft import PQMF_BANK_ONNX_METADATA_KEY

    model = _load_by_multispeaker_finetune(_source_checkpoint(tmp_path), bank_option)
    ckpt_path = _save_like_lightning(model, tmp_path / "ft.ckpt", global_step=3)

    out = tmp_path / "model.onnx"
    monkeypatch.setattr(sys, "argv", ["export_onnx", str(ckpt_path), str(out)])
    export_onnx.main()

    props = {p.key: p.value for p in onnx.load(str(out)).metadata_props}
    recorded = json.loads(props[PQMF_BANK_ONNX_METADATA_KEY])
    report = det.detect(out)
    if bank_option == "canonical":
        assert report["variant"] == "canonical", report
        assert recorded["switched_from"] == "legacy"
        assert recorded["source_global_step"] == _SOURCE_STEP
    else:
        assert report["variant"] == "legacy", report
        assert recorded["switched_from"] is None
    assert recorded["bank"] == report["variant"]
    assert report["recorded"] == recorded


@pytest.mark.integration
def test_streaming_export_records_the_bank_on_the_decoder(tmp_path, monkeypatch):
    """export_onnx_streaming: decoder.onnx holds the PQMF, so it carries the record."""
    import onnx

    from piper_train import export_onnx_streaming
    from piper_train.tools import detect_pqmf_variant as det
    from piper_train.vits.mb_istft import PQMF_BANK_ONNX_METADATA_KEY

    model = _load_by_multispeaker_finetune(_source_checkpoint(tmp_path), "canonical")
    ckpt_path = _save_like_lightning(model, tmp_path / "ft.ckpt")

    out_dir = tmp_path / "streaming"
    monkeypatch.setattr(
        sys, "argv", ["export_onnx_streaming", str(ckpt_path), str(out_dir)]
    )
    export_onnx_streaming.main()

    decoder = out_dir / "decoder.onnx"
    props = {p.key: p.value for p in onnx.load(str(decoder)).metadata_props}
    recorded = json.loads(props[PQMF_BANK_ONNX_METADATA_KEY])
    assert recorded["bank"] == "canonical"
    assert recorded["switched_from"] == "legacy"
    report = det.detect(decoder)
    assert report["variant"] == "canonical", report
    assert report["recorded"] == recorded
