"""export_generator writes a file that infer_generator reads safely (#1512).

Since torch 2.6 ``torch.load`` defaults to ``weights_only=True``, which
refuses the whole pickled ``nn.Module`` that export_generator used to write
(``UnpicklingError: Weights only load failed``). The file now holds only
tensors and basic types (the generator state_dict and the arguments that
rebuild ``SynthesizerTrn``), and infer_generator rebuilds the generator from
them with ``weights_only=True``. A file in the old format is refused with an
error that says how to write it again; it is never unpickled.

The tests go through the CLI entry points (``main()``) of both tools.
"""

import io
import json
import pickle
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


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    """``tiny_checkpoint(num_speakers=1)`` -> (ckpt path, the VitsModel)."""
    from piper_train.vits.lightning import VitsModel

    cache = {}

    def get(num_speakers=1):
        if num_speakers not in cache:
            torch.manual_seed(0)
            model = VitsModel(
                **_TINY_CONFIG,
                num_speakers=num_speakers,
                gin_channels=32 if num_speakers > 1 else 0,
            )
            path = tmp_path_factory.mktemp(f"spk{num_speakers}") / "model.ckpt"
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "hyper_parameters": dict(model.hparams),
                    "pytorch-lightning_version": "2.5.0",
                },
                path,
            )
            cache[num_speakers] = (path, model)
        return cache[num_speakers]

    return get


def _run(monkeypatch, module, argv, stdin=""):
    monkeypatch.setattr(sys, "argv", [module.__name__, *argv])
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
    module.main()


def _export(monkeypatch, ckpt, output):
    from piper_train import export_generator

    _run(monkeypatch, export_generator, [str(ckpt), str(output)])
    return output


@pytest.fixture
def torch_load_calls(monkeypatch):
    """Record the keyword arguments of every ``torch.load`` call."""
    calls = []
    original = torch.load

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "load", spy)
    return calls


def test_infer_generator_synthesizes_from_export_generator_output(
    tiny_checkpoint, monkeypatch, tmp_path
):
    """The failing command pair of #1512, through both CLIs."""
    from piper_train import infer_generator

    ckpt, _model = tiny_checkpoint()
    generator = _export(monkeypatch, ckpt, tmp_path / "generator.pt")
    out_dir = tmp_path / "wav"
    stdin = "".join(
        json.dumps({"phoneme_ids": ids}) + "\n" for ids in ([1, 5, 7, 9, 2], [1, 3, 2])
    )
    _run(
        monkeypatch,
        infer_generator,
        ["--model", str(generator), "--output-dir", str(out_dir)],
        stdin=stdin,
    )
    for name in ("0.wav", "1.wav"):
        assert (out_dir / name).stat().st_size > 44


def test_generator_file_holds_only_tensors_and_basic_types(
    tiny_checkpoint, monkeypatch, tmp_path
):
    ckpt, _model = tiny_checkpoint()
    generator = _export(monkeypatch, ckpt, tmp_path / "generator.pt")

    # No global outside torch's weights_only allowlist is pickled.
    assert torch.serialization.get_unsafe_globals_in_checkpoint(generator) == []
    data = torch.load(generator, map_location="cpu", weights_only=True)
    assert data["format"] == "piper_train.generator"
    assert data["format_version"] == 1
    assert all(isinstance(v, torch.Tensor) for v in data["state_dict"].values())

    def basic(value):
        if isinstance(value, (list, tuple)):
            return all(basic(v) for v in value)
        return value is None or isinstance(value, (bool, int, float, str))

    assert all(basic(v) for v in data["synthesizer_kwargs"].values())


@pytest.mark.parametrize("num_speakers", [1, 4])
def test_loaded_generator_matches_the_checkpoint(
    tiny_checkpoint, monkeypatch, tmp_path, torch_load_calls, num_speakers
):
    """The rebuilt generator has the checkpoint's weights, weight norm removed."""
    from piper_train.infer_generator import load_generator

    ckpt, model = tiny_checkpoint(num_speakers)
    generator = _export(monkeypatch, ckpt, tmp_path / "generator.pt")
    torch_load_calls.clear()

    loaded = load_generator(generator)

    assert torch_load_calls, "load_generator did not call torch.load"
    assert all(call.get("weights_only") is True for call in torch_load_calls)
    assert not loaded.training
    assert {p.device.type for p in loaded.parameters()} == {"cpu"}
    # The decoder weight norm is removed, as export_generator does.
    assert not any(
        k.startswith("dec.") and k.endswith("weight_g") for k in loaded.state_dict()
    )
    from piper_train.vits.lightning import VitsModel

    reference = VitsModel.load_from_checkpoint(
        ckpt, dataset=None, map_location="cpu"
    ).model_g
    torch.testing.assert_close(
        reference.state_dict(), model.model_g.state_dict(), rtol=0, atol=0
    )
    with torch.no_grad():
        reference.dec.remove_weight_norm()
    expected = reference.state_dict()
    actual = loaded.state_dict()
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        torch.testing.assert_close(value, expected[key], rtol=0, atol=0, msg=key)


def test_old_whole_module_file_is_refused_with_rewrite_hint(
    tiny_checkpoint, monkeypatch, tmp_path, torch_load_calls
):
    """A file of the old format (whole pickled module) is never unpickled."""
    from piper_train import infer_generator

    _ckpt, model = tiny_checkpoint()
    old = tmp_path / "old.pt"
    torch.save(model.model_g, old)
    torch_load_calls.clear()

    with pytest.raises(SystemExit) as excinfo:
        _run(
            monkeypatch,
            infer_generator,
            ["--model", str(old), "--output-dir", str(tmp_path / "wav")],
            stdin=json.dumps({"phoneme_ids": [1, 5, 2]}) + "\n",
        )

    message = str(excinfo.value.code)
    assert "piper_train.export_generator" in message
    assert "SynthesizerTrn" in message
    assert str(old) in message
    assert all(call.get("weights_only") is True for call in torch_load_calls)
    assert not (tmp_path / "wav" / "0.wav").exists()


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ({"state_dict": {}}, "not a generator file"),
        (
            {"format": "piper_train.generator", "format_version": 99},
            "format_version 99",
        ),
        ({"format": "other", "format_version": 1}, "not a generator file"),
        (torch.zeros(3), "not a generator file"),
    ],
    ids=["lightning-like", "newer-version", "other-format", "bare-tensor"],
)
def test_other_files_are_refused(tmp_path, content, expected):
    from piper_train.infer_generator import GeneratorFileError, load_generator

    path = tmp_path / "x.pt"
    torch.save(content, path)
    with pytest.raises(GeneratorFileError, match=expected):
        load_generator(path)


def test_non_zip_pickle_with_objects_is_refused(tmp_path):
    from piper_train.infer_generator import GeneratorFileError, load_generator

    path = tmp_path / "legacy.pt"
    torch.save({"x": object()}, path, _use_new_zipfile_serialization=False)
    with pytest.raises(GeneratorFileError, match="export_generator"):
        load_generator(path)
    # Sanity: the file really is one weights_only loading refuses.
    with pytest.raises(pickle.UnpicklingError):
        torch.load(path, weights_only=True)


def test_detect_pqmf_variant_reads_generator_without_trust(
    tiny_checkpoint, monkeypatch, tmp_path
):
    """The new file needs no --trust-checkpoint in detect_pqmf_variant."""
    from piper_train.tools import detect_pqmf_variant as det

    ckpt, _model = tiny_checkpoint()
    generator = _export(monkeypatch, ckpt, tmp_path / "generator.pt")
    report = det.detect(generator)
    assert report["variant"] in {"legacy", "canonical"}, report
