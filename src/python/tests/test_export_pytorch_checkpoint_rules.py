"""export_torchscript and export_generator read a checkpoint as export_onnx does.

Both used to call ``load_from_checkpoint_weights_only`` with the default
``strict=True`` and none of the compatibility fixups of
``export_onnx.load_model_for_export``. A checkpoint that ``export_onnx``
exports stopped them: one saved under ``torch.compile`` (``_orig_mod.`` in
the keys) or one with keys the current model does not have (an extra
discriminator). They now load through ``load_model_for_export``: the
fixups, ``strict=False`` for keys the model does not have, a stop when a
generator weight has no value in the checkpoint, and the PQMF bank of a
``--pqmf-bank canonical`` run (issue #1444).

The tests go through the CLI entry points (``main()``).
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
    "num_speakers": 1,
}

_TOOLS = ["export_torchscript", "export_generator"]


def _save(state_dict, hparams, path):
    torch.save(
        {
            "state_dict": state_dict,
            "hyper_parameters": hparams,
            "pytorch-lightning_version": "2.5.0",
        },
        path,
    )
    return path


def _model(**kwargs):
    from piper_train.vits.lightning import VitsModel

    torch.manual_seed(0)
    return VitsModel(**{**_TINY_CONFIG, **kwargs})


def _export(monkeypatch, tool, ckpt, output):
    import importlib

    module = importlib.import_module(f"piper_train.{tool}")
    monkeypatch.setattr(sys, "argv", [module.__name__, str(ckpt), str(output)])
    module.main()
    return output


def _generator_state(tool, path):
    """The exported generator's state_dict, read back as each reader does."""
    if tool == "export_torchscript":
        return torch.jit.load(str(path), map_location="cpu").state_dict()
    from piper_train.generator_file import load_generator

    return load_generator(path).state_dict()


def _expected_state(model):
    from piper_train.vits.lightning import VitsModel

    reference = VitsModel(**dict(model.hparams))
    reference.load_state_dict(model.state_dict())
    with torch.no_grad():
        reference.model_g.dec.remove_weight_norm()
    return reference.model_g.state_dict()


def _assert_state_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        torch.testing.assert_close(value, expected[key], rtol=0, atol=0, msg=key)


def _compiled_keys(state_dict):
    """The keys of a checkpoint saved while ``model_g.dec`` was compiled."""
    prefix = "model_g.dec."
    return {
        (prefix + "_orig_mod." + k[len(prefix) :] if k.startswith(prefix) else k): v
        for k, v in state_dict.items()
    }


@pytest.mark.parametrize("tool", _TOOLS)
def test_torch_compile_checkpoint_exports_its_weights(tool, monkeypatch, tmp_path):
    model = _model()
    sd = _compiled_keys(model.state_dict())
    assert any("._orig_mod." in k for k in sd)
    ckpt = _save(sd, dict(model.hparams), tmp_path / "compiled.ckpt")

    output = _export(monkeypatch, tool, ckpt, tmp_path / "out")

    _assert_state_equal(_generator_state(tool, output), _expected_state(model))


@pytest.mark.parametrize("tool", _TOOLS)
def test_keys_the_model_does_not_have_are_ignored(tool, monkeypatch, tmp_path):
    """E.g. the weights of a discriminator of another configuration."""
    model = _model()
    sd = dict(model.state_dict())
    sd["model_d.extra_discriminator.conv.weight"] = torch.randn(4, 1, 3)
    ckpt = _save(sd, dict(model.hparams), tmp_path / "extra.ckpt")

    output = _export(monkeypatch, tool, ckpt, tmp_path / "out")

    _assert_state_equal(_generator_state(tool, output), _expected_state(model))


@pytest.mark.parametrize("tool", _TOOLS)
def test_missing_generator_weight_stops_the_export(tool, monkeypatch, tmp_path):
    model = _model()
    sd = dict(model.state_dict())
    missing = "model_g.flow.flows.0.pre.weight"
    del sd[missing]
    ckpt = _save(sd, dict(model.hparams), tmp_path / "missing.ckpt")
    output = tmp_path / "out"

    with pytest.raises(SystemExit) as excinfo:
        _export(monkeypatch, tool, ckpt, output)

    message = str(excinfo.value.code)
    assert "generator weight" in message
    assert missing in message
    assert not output.exists()


@pytest.mark.parametrize("tool", _TOOLS)
@pytest.mark.parametrize("compiled", [False, True], ids=["plain", "torch-compile"])
@pytest.mark.parametrize(
    ("bank_option", "expected"),
    [("checkpoint", "legacy"), ("canonical", "canonical")],
)
def test_pqmf_bank_is_the_one_export_onnx_exports(
    tool, compiled, bank_option, expected, monkeypatch, tmp_path
):
    """A legacy-bank checkpoint of a ``--pqmf-bank canonical`` run (#1444).

    For export_generator the bank is checked on the generator that
    infer_generator rebuilds from the file.
    """
    from piper_train.vits.mb_istft import identify_pqmf_bank, legacy_pqmf_coefficients

    model = _model(pqmf_bank=bank_option)
    model.pqmf.load_state_dict(
        dict(
            zip(
                ("analysis_filter", "synthesis_filter", "updown_filter"),
                legacy_pqmf_coefficients(),
                strict=True,
            )
        )
    )
    sd = model.state_dict()
    if compiled:
        sd = _compiled_keys(sd)
    ckpt = _save(sd, dict(model.hparams), tmp_path / "bank.ckpt")

    output = _export(monkeypatch, tool, ckpt, tmp_path / "out")

    state = _generator_state(tool, output)
    prefix = "dec.pqmf."
    bank = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
    assert identify_pqmf_bank(bank) == expected
    if tool == "export_generator":
        from piper_train.generator_file import load_generator

        assert identify_pqmf_bank(load_generator(output).dec.pqmf) == expected
