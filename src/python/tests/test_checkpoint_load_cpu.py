"""Export / inference tools load a GPU-saved checkpoint onto the CPU (#987).

A checkpoint saved during GPU training tags its storages ``cuda:0``. Without
``map_location``, ``VitsModel.load_from_checkpoint`` restores them there on a
machine that sees a GPU, and Lightning moves the model to that device; the
tools then build their dummy / input tensors on the CPU and fail with
``Expected all tensors to be on the same device`` (export_onnx on an RTX 4090).
CI runs with ``CUDA_VISIBLE_DEVICES=""`` and never saw it.

CI has no GPU, so these tests save the checkpoint with a fake device tag
(``fakegpu:0``) and register a deserializer for it that records every storage
``torch.load`` restores on that saved device (and hands back the CPU data).
That is the path ``cuda:0`` takes on a GPU machine: Lightning's default map
location remaps only devices that are unavailable and leaves the rest to the
saved tag. Every tool, run through its CLI entry point (``main()``), must load
with ``map_location="cpu"``: no storage restored on the saved device, and the
loaded model entirely on the CPU.
"""

import io
import json
import sys

import pytest


torch = pytest.importorskip("torch", reason="torch required")
pytest.importorskip("onnxruntime", reason="onnxruntime required")

# unit + inference: run by the "inference and unit" lane of python-tests.yml
# (Unix), like the other export tests that drive torch.onnx.export.
pytestmark = [pytest.mark.unit, pytest.mark.inference]

_FAKE_DEVICE = "fakegpu"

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


class _FakeDeviceTag:
    """Tag storages ``fakegpu:0`` while saving; record restores on that tag."""

    def __init__(self):
        self.saving = False
        self.restored = []

    def tag(self, storage):
        if self.saving and storage.device.type == "cpu":
            return f"{_FAKE_DEVICE}:0"
        return None

    def restore(self, storage, location):
        if location.startswith(_FAKE_DEVICE):
            # A GPU machine would put this storage on cuda:0 here.
            self.restored.append(location)
            return storage
        return None


@pytest.fixture(scope="module")
def _fake_device():
    import torch.serialization as serialization

    fake = _FakeDeviceTag()
    entry = (-100, fake.tag, fake.restore)
    serialization.register_package(*entry)
    yield fake
    # register_package has no unregister; drop the test's entry again.
    serialization._package_registry.remove(entry)


@pytest.fixture(scope="module")
def _gpu_saved_paths(_fake_device, tmp_path_factory):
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
            _fake_device.saving = True
            try:
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "hyper_parameters": dict(model.hparams),
                        "pytorch-lightning_version": "2.5.0",
                    },
                    path,
                )
            finally:
                _fake_device.saving = False
            cache[num_speakers] = path
        return cache[num_speakers]

    return get


@pytest.fixture
def gpu_saved_checkpoint(_fake_device, _gpu_saved_paths):
    """``gpu_saved_checkpoint(num_speakers=1)`` -> ckpt tagged ``fakegpu:0``."""
    _fake_device.restored.clear()
    return _gpu_saved_paths


def test_fake_tag_reproduces_restore_on_saved_device(_fake_device, _gpu_saved_paths):
    """The fixture is meaningful: without map_location the saved device is used."""
    from piper_train.vits.lightning import VitsModel

    _fake_device.restored.clear()
    VitsModel.load_from_checkpoint(_gpu_saved_paths(), dataset=None)
    assert _fake_device.restored
    _fake_device.restored.clear()


class _Loads(list):
    """Models ``VitsModel.load_from_checkpoint`` returned during a test."""

    def __init__(self, fake):
        super().__init__()
        self.fake = fake

    def assert_on_cpu(self):
        assert self.fake.restored == [], (
            f"{len(self.fake.restored)} storage(s) restored on the saved "
            "device: the checkpoint was not loaded with map_location='cpu'"
        )
        assert self, "load_from_checkpoint was not called"
        for model in self:
            devices = {t.device.type for t in model.state_dict().values()}
            assert devices == {"cpu"}, devices


@pytest.fixture
def loaded_models(monkeypatch, _fake_device):
    """Record the model every ``VitsModel.load_from_checkpoint`` returns."""
    from piper_train.vits.lightning import VitsModel

    original = VitsModel.load_from_checkpoint
    models = _Loads(_fake_device)

    def spy(*args, **kwargs):
        model = original(*args, **kwargs)
        models.append(model)
        return model

    monkeypatch.setattr(VitsModel, "load_from_checkpoint", spy)
    return models


def _run(monkeypatch, module, argv, stdin=""):
    monkeypatch.setattr(sys, "argv", [module.__name__, *argv])
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
    module.main()


def test_load_model_for_export_returns_cpu_model(gpu_saved_checkpoint, loaded_models):
    from piper_train.export_onnx import load_model_for_export

    model, _ckpt = load_model_for_export(gpu_saved_checkpoint())
    loaded_models.assert_on_cpu()
    assert loaded_models == [model]


def test_export_onnx_cli_exports_gpu_saved_checkpoint(
    gpu_saved_checkpoint, loaded_models, monkeypatch, tmp_path
):
    """The failing command of #987: ``python -m piper_train.export_onnx``."""
    import onnxruntime

    from piper_train import export_onnx

    output = tmp_path / "model.onnx"
    _run(monkeypatch, export_onnx, [str(gpu_saved_checkpoint()), str(output)])
    loaded_models.assert_on_cpu()
    session = onnxruntime.InferenceSession(str(output))
    assert "input" in {i.name for i in session.get_inputs()}


def test_export_onnx_streaming_cli_exports_gpu_saved_checkpoint(
    gpu_saved_checkpoint, loaded_models, monkeypatch, tmp_path
):
    from piper_train import export_onnx_streaming

    out_dir = tmp_path / "streaming"
    _run(
        monkeypatch, export_onnx_streaming, [str(gpu_saved_checkpoint()), str(out_dir)]
    )
    loaded_models.assert_on_cpu()
    assert (out_dir / "encoder.onnx").is_file()
    assert (out_dir / "decoder.onnx").is_file()


def test_export_torchscript_cli_exports_gpu_saved_checkpoint(
    gpu_saved_checkpoint, loaded_models, monkeypatch, tmp_path
):
    from piper_train import export_torchscript

    output = tmp_path / "model.ts"
    _run(monkeypatch, export_torchscript, [str(gpu_saved_checkpoint()), str(output)])
    loaded_models.assert_on_cpu()
    assert output.is_file()


def test_export_generator_cli_saves_cpu_generator(
    gpu_saved_checkpoint, loaded_models, monkeypatch, tmp_path
):
    from piper_train import export_generator

    output = tmp_path / "generator.pt"
    _run(monkeypatch, export_generator, [str(gpu_saved_checkpoint()), str(output)])
    loaded_models.assert_on_cpu()
    # The saved weights are CPU tensors; infer_generator reads them with
    # weights_only=True (#1512).
    data = torch.load(output, map_location=None, weights_only=True)
    assert {t.device.type for t in data["state_dict"].values()} == {"cpu"}


def test_infer_cli_synthesizes_from_gpu_saved_checkpoint(
    gpu_saved_checkpoint, loaded_models, monkeypatch, tmp_path
):
    from piper_train import infer

    out_dir = tmp_path / "wav"
    utterance = json.dumps({"phoneme_ids": [1, 5, 7, 9, 2]}) + "\n"
    _run(
        monkeypatch,
        infer,
        ["--checkpoint", str(gpu_saved_checkpoint()), "--output-dir", str(out_dir)],
        stdin=utterance,
    )
    loaded_models.assert_on_cpu()
    assert (out_dir / "0.wav").stat().st_size > 44


def test_voice_conversion_cli_loads_gpu_saved_checkpoint_on_cpu(
    gpu_saved_checkpoint, loaded_models, monkeypatch, tmp_path
):
    """voice_conversion feeds CPU spectrograms to the model it loads.

    Only the load is checked: the zero-shot generator has no speaker-ID
    embedding, so the conversion itself is out of scope here.
    """
    from piper_train import voice_conversion

    class _Loaded(Exception):
        pass

    def stop(*_args, **_kwargs):
        raise _Loaded

    monkeypatch.setattr(voice_conversion.librosa, "load", stop)
    with pytest.raises(_Loaded):
        _run(
            monkeypatch,
            voice_conversion,
            [
                str(tmp_path / "source.wav"),
                "--checkpoint",
                str(gpu_saved_checkpoint(num_speakers=2)),
                "--output-dir",
                str(tmp_path / "out"),
                "--from-speaker",
                "0",
                "--to-speaker",
                "1",
            ],
        )
    loaded_models.assert_on_cpu()
