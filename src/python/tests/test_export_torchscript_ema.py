"""export_torchscript applies the checkpoint's EMA weights, as export_onnx does.

``python -m piper_train.export_torchscript`` used to trace the raw generator
weights and drop the checkpoint's EMA state, so the TorchScript file did not
hold the weights the ONNX export of the same checkpoint holds. It now applies
the EMA weights of the decoder and ``spk_proj`` (before
``remove_weight_norm()``) by default, and ``--no-ema`` keeps the raw weights,
as ``export_generator`` does.

The tests go through the CLI entry point (``main()``).
"""

import sys

import pytest


torch = pytest.importorskip("torch", reason="torch required")

pytestmark = [pytest.mark.unit]

_TINY_CONFIG = {
    "num_symbols": 40,
    "dataset": None,
    "upsample_rates": (4, 4),
    "upsample_initial_channel": 32,
    "upsample_kernel_sizes": (16, 16),
    "hidden_channels": 32,
    "inter_channels": 32,
    "filter_channels": 64,
    "n_layers": 1,
    "use_wavlm_discriminator": False,
}


@pytest.fixture
def ema_checkpoint(tmp_path):
    """A checkpoint whose decoder EMA state differs from its weights.

    Single-speaker: export_torchscript traces ``infer`` without a speaker
    embedding, which a multi-speaker generator requires, so only a
    single-speaker model (no ``spk_proj``) can be traced.
    """
    from piper_train.vits.lightning import VitsModel

    torch.manual_seed(1)
    model = VitsModel(**_TINY_CONFIG, num_speakers=1)
    dec_shadow = {
        name: (param.detach() + 0.5).clone()
        for name, param in model.model_g.dec.named_parameters()
    }
    path = tmp_path / "ema.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": "2.5.0",
            "ema_generator_state": {
                "decay": 0.9995,
                "num_updates": 10,
                "shadow_params": dec_shadow,
            },
        },
        path,
    )
    return path, dec_shadow


def _export(monkeypatch, ckpt, output, *flags):
    from piper_train import export_torchscript

    monkeypatch.setattr(
        sys, "argv", [export_torchscript.__name__, str(ckpt), str(output), *flags]
    )
    export_torchscript.main()
    return torch.jit.load(str(output), map_location="cpu")


def _expected_generator_state(ckpt, dec_shadow=None):
    from piper_train.vits.lightning import VitsModel

    # A fresh copy (a weight-normed module cannot be deep-copied).
    model_g = VitsModel.load_from_checkpoint(
        ckpt, dataset=None, map_location="cpu"
    ).model_g
    with torch.no_grad():
        if dec_shadow is not None:
            params = dict(model_g.dec.named_parameters())
            for name, value in dec_shadow.items():
                params[name].copy_(value)
        model_g.dec.remove_weight_norm()
    return model_g.state_dict()


def _assert_state_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        torch.testing.assert_close(value, expected[key], rtol=0, atol=0, msg=key)


def test_export_torchscript_applies_checkpoint_ema(
    ema_checkpoint, monkeypatch, tmp_path
):
    """As export_onnx: the decoder EMA weights, when present."""
    ckpt, dec_shadow = ema_checkpoint
    traced = _export(monkeypatch, ckpt, tmp_path / "model.ts")

    expected = _expected_generator_state(ckpt, dec_shadow)
    _assert_state_equal(traced.state_dict(), expected)
    # The EMA really changed the decoder: the raw weights differ.
    raw = _expected_generator_state(ckpt)
    changed = [k for k in expected if not torch.equal(expected[k], raw[k])]
    assert any(k.startswith("dec.") for k in changed)


def test_export_torchscript_no_ema_keeps_raw_weights(
    ema_checkpoint, monkeypatch, tmp_path
):
    ckpt, _dec_shadow = ema_checkpoint
    traced = _export(monkeypatch, ckpt, tmp_path / "model.ts", "--no-ema")

    _assert_state_equal(traced.state_dict(), _expected_generator_state(ckpt))


def test_export_torchscript_without_ema_state_exports_raw_weights(
    monkeypatch, tmp_path
):
    """A checkpoint saved with --no-ema (no EMA state) still exports."""
    from piper_train.vits.lightning import VitsModel

    torch.manual_seed(2)
    model = VitsModel(**_TINY_CONFIG, num_speakers=1)
    ckpt = tmp_path / "plain.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": "2.5.0",
        },
        ckpt,
    )
    traced = _export(monkeypatch, ckpt, tmp_path / "model.ts")

    _assert_state_equal(traced.state_dict(), _expected_generator_state(ckpt))


def test_export_torchscript_reads_ema_state_weights_only(
    ema_checkpoint, monkeypatch, tmp_path
):
    """The EMA state is read with torch.load(weights_only=True)."""
    calls = []
    original = torch.load

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "load", spy)
    ckpt, _dec_shadow = ema_checkpoint
    _export(monkeypatch, ckpt, tmp_path / "model.ts")

    assert any(
        kwargs.get("map_location") == "cpu" and kwargs.get("weights_only") is True
        for kwargs in calls
    ), calls


@pytest.mark.parametrize(
    ("bank_option", "expected"),
    [("checkpoint", "legacy"), ("canonical", "canonical")],
)
def test_export_torchscript_keeps_the_pqmf_bank_of_export_onnx(
    bank_option, expected, monkeypatch, tmp_path
):
    """The traced decoder has the PQMF bank export_onnx exports (#1444).

    A legacy-bank checkpoint stays legacy; one whose run asked for
    ``--pqmf-bank canonical`` is switched to the canonical bank on load.
    """
    from piper_train.vits.lightning import VitsModel
    from piper_train.vits.mb_istft import (
        identify_pqmf_bank,
        legacy_pqmf_coefficients,
    )

    torch.manual_seed(3)
    model = VitsModel(**_TINY_CONFIG, num_speakers=1, pqmf_bank=bank_option)
    model.pqmf.load_state_dict(
        dict(
            zip(
                ("analysis_filter", "synthesis_filter", "updown_filter"),
                legacy_pqmf_coefficients(),
                strict=True,
            )
        )
    )
    ckpt = tmp_path / "bank.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": "2.5.0",
        },
        ckpt,
    )
    traced = _export(monkeypatch, ckpt, tmp_path / "model.ts")

    state = traced.state_dict()
    prefix = "dec.pqmf."
    bank = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
    assert identify_pqmf_bank(bank) == expected
