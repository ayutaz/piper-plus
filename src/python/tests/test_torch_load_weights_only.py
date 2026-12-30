"""The export / inference / dataset readers never run code pickled into a file.

Every file below is written with ``torch.save`` and holds an object whose
``__reduce__`` calls ``open(marker, "w")``: a full unpickler runs that call
and creates ``marker``, ``torch.load(weights_only=True)`` refuses the global.

torch >= 2.6 already defaults ``weights_only`` to True, but only when the
caller does not pass it: ``TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`` turns an
unset ``weights_only`` (Lightning's ``load_from_checkpoint`` passes ``None``)
into ``False``. The checkpoint readers are therefore tested with that variable
set; they must pass ``weights_only=True`` themselves.

The training readers (resume / fine-tuning / ``--init-from-checkpoint`` /
``train_decoder_only``) go through ``checkpoint_io.load_checkpoint``, also
``weights_only=True``; the path classes of a checkpoint written on another OS
resolve through ``piper_train._compat``. ``checkpoint_io.load_trusted_checkpoint``
is the one reader left at ``weights_only=False``, for
``detect_pqmf_variant --trust-checkpoint``.
"""

from __future__ import annotations

import ast
import json
import pathlib
import pickle
import sys

import numpy as np
import pytest


torch = pytest.importorskip("torch", reason="torch required")

pytestmark = pytest.mark.unit

_PIPER_TRAIN = pathlib.Path(__file__).resolve().parents[1] / "piper_train"

# (file relative to piper_train/, enclosing function): torch.load calls that
# read trusted training checkpoints with weights_only=False on purpose.
_TRUSTED_FULL_UNPICKLE = {("checkpoint_io.py", "load_trusted_checkpoint")}

_TINY_CONFIG = {
    "num_symbols": 40,
    "num_speakers": 1,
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


class _OpensMarker:
    """Unpickling this calls ``open(marker, "w")``, which creates the file."""

    def __init__(self, marker: pathlib.Path):
        self.marker = str(marker)

    def __reduce__(self):
        return open, (self.marker, "w")


def _malicious_checkpoint(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    marker = tmp_path / "pwned"
    path = tmp_path / "evil.ckpt"
    torch.save(
        {
            "state_dict": {},
            "hyper_parameters": dict(_TINY_CONFIG),
            "pytorch-lightning_version": "2.6.0",
            "payload": _OpensMarker(marker),
        },
        path,
    )
    return path, marker


@pytest.fixture
def force_no_weights_only(monkeypatch):
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    monkeypatch.delenv("TORCH_FORCE_WEIGHTS_ONLY_LOAD", raising=False)


def _assert_refused(call, marker: pathlib.Path) -> None:
    """*call* raises ``UnpicklingError`` and the pickled ``open`` never ran.

    The marker is checked before the exception type: a reader that unpickles
    everything runs the payload and then fails on the odd object, or not at
    all.
    """
    raised = None
    try:
        call()
    except BaseException as exc:  # noqa: BLE001 - SystemExit included; checked below
        raised = exc
    assert not marker.exists(), f"the pickled payload ran (raised: {raised!r})"
    assert isinstance(raised, pickle.UnpicklingError), repr(raised)


def _run_cli(monkeypatch, module, argv):
    monkeypatch.setattr(sys, "argv", [module.__name__, *argv])
    module.main()


# ---------------------------------------------------------------------------
# Every reader in piper_train passes weights_only=True
# ---------------------------------------------------------------------------


def _calls(tree: ast.AST):
    """Yield ``(call, enclosing function name)`` for every call in *tree*."""

    def walk(node, func):
        for child in ast.iter_child_nodes(node):
            name = func
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = child.name
            if isinstance(child, ast.Call):
                yield child, name
            yield from walk(child, name)

    yield from walk(tree, None)


def _sources():
    for path in sorted(_PIPER_TRAIN.rglob("*.py")):
        yield (
            path.relative_to(_PIPER_TRAIN).as_posix(),
            ast.parse(path.read_text(encoding="utf-8")),
        )


def test_every_torch_load_passes_weights_only_true():
    offenders = []
    trusted = set()
    for rel, tree in _sources():
        for call, func in _calls(tree):
            target = call.func
            if not (
                isinstance(target, ast.Attribute)
                and target.attr == "load"
                and isinstance(target.value, ast.Name)
                and target.value.id == "torch"
            ):
                continue
            kw = {k.arg: k.value for k in call.keywords}
            value = kw.get("weights_only")
            if isinstance(value, ast.Constant) and value.value is True:
                continue
            if (rel, func) in _TRUSTED_FULL_UNPICKLE:
                trusted.add((rel, func))
                continue
            offenders.append(f"{rel}:{call.lineno} ({func})")
    assert offenders == [], (
        "torch.load without weights_only=True runs code pickled into the file: "
        f"{offenders}"
    )
    # The allowlist names only readers that still exist.
    assert trusted == _TRUSTED_FULL_UNPICKLE


def test_load_from_checkpoint_goes_through_the_weights_only_helper():
    direct = [
        f"{rel}:{call.lineno}"
        for rel, tree in _sources()
        if rel != "checkpoint_io.py"
        for call, _func in _calls(tree)
        if isinstance(call.func, ast.Attribute)
        and call.func.attr == "load_from_checkpoint"
    ]
    assert direct == [], (
        "call checkpoint_io.load_from_checkpoint_weights_only instead of "
        f"load_from_checkpoint: {direct}"
    )


# ---------------------------------------------------------------------------
# Checkpoint readers, through their entry points
# ---------------------------------------------------------------------------


def test_export_onnx_cli_refuses_pickled_code(
    tmp_path, monkeypatch, force_no_weights_only
):
    from piper_train import export_onnx

    ckpt, marker = _malicious_checkpoint(tmp_path)
    _assert_refused(
        lambda: _run_cli(
            monkeypatch, export_onnx, [str(ckpt), str(tmp_path / "m.onnx")]
        ),
        marker,
    )


def test_export_onnx_raw_checkpoint_read_refuses_pickled_code(
    tmp_path, monkeypatch, force_no_weights_only
):
    """The second read in load_model_for_export (EMA / key fixups)."""
    from piper_train import export_onnx
    from piper_train.vits.lightning import VitsModel

    model = VitsModel(**_TINY_CONFIG)
    monkeypatch.setattr(
        export_onnx,
        "load_from_checkpoint_weights_only",
        lambda *a, **k: model,
        raising=False,
    )
    ckpt, marker = _malicious_checkpoint(tmp_path)
    _assert_refused(lambda: export_onnx.load_model_for_export(ckpt), marker)


def test_apply_ema_weights_refuses_pickled_code(tmp_path, force_no_weights_only):
    from piper_train.export_onnx import apply_ema_weights

    ckpt, marker = _malicious_checkpoint(tmp_path)
    _assert_refused(lambda: apply_ema_weights(torch.nn.Linear(2, 2), ckpt), marker)


@pytest.mark.parametrize(
    ("module_name", "argv"),
    [
        ("export_onnx_streaming", ["{ckpt}", "{out}"]),
        ("export_torchscript", ["{ckpt}", "{out}"]),
        ("export_generator", ["{ckpt}", "{out}"]),
        ("infer", ["--checkpoint", "{ckpt}", "--output-dir", "{out}"]),
        (
            "voice_conversion",
            [
                "{src}",
                "--checkpoint",
                "{ckpt}",
                "--output-dir",
                "{out}",
                "--from-speaker",
                "0",
                "--to-speaker",
                "0",
            ],
        ),  # noqa: E501
    ],
)
def test_tool_clis_refuse_pickled_code(
    tmp_path, monkeypatch, force_no_weights_only, module_name, argv
):
    import importlib

    module = importlib.import_module(f"piper_train.{module_name}")
    ckpt, marker = _malicious_checkpoint(tmp_path)
    values = {
        "ckpt": str(ckpt),
        "out": str(tmp_path / "out"),
        "src": str(tmp_path / "source.wav"),
    }
    _assert_refused(
        lambda: _run_cli(monkeypatch, module, [a.format(**values) for a in argv]),
        marker,
    )


def test_single_speaker_transfer_refuses_pickled_code(tmp_path, force_no_weights_only):
    from piper_train.__main__ import transfer_single_speaker_checkpoint

    ckpt, marker = _malicious_checkpoint(tmp_path)
    _assert_refused(lambda: transfer_single_speaker_checkpoint(str(ckpt), None), marker)


def test_weights_only_helper_still_loads_lightning_checkpoint_with_paths(
    tmp_path, force_no_weights_only
):
    """A checkpoint with pathlib hparams (as the trainer writes) still loads."""
    from piper_train.checkpoint_io import load_from_checkpoint_weights_only
    from piper_train.vits.lightning import VitsModel

    torch.manual_seed(0)
    model = VitsModel(**_TINY_CONFIG)
    path = tmp_path / "model.ckpt"
    hparams = dict(model.hparams)
    hparams["dataset_dir"] = pathlib.Path("/training/dataset")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": hparams,
            "pytorch-lightning_version": "2.6.0",
        },
        path,
    )
    loaded = load_from_checkpoint_weights_only(
        VitsModel, path, dataset=None, map_location="cpu"
    )
    for key, value in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value), key


class _RecordsLoads:
    calls: list = []

    @classmethod
    def load_from_checkpoint(cls, path, **kwargs):
        cls.calls.append((path, kwargs))
        return "model"


def test_weights_only_helper_on_lightning_without_the_argument(tmp_path, monkeypatch):
    """Lightning < 2.6: the file is checked with weights_only=True first."""
    from piper_train import checkpoint_io

    monkeypatch.setattr(checkpoint_io, "_lightning_takes_weights_only", lambda: False)
    monkeypatch.setattr(_RecordsLoads, "calls", [])
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

    ckpt, marker = _malicious_checkpoint(tmp_path)
    _assert_refused(
        lambda: checkpoint_io.load_from_checkpoint_weights_only(_RecordsLoads, ckpt),
        marker,
    )
    assert _RecordsLoads.calls == []

    good = tmp_path / "good.ckpt"
    torch.save({"state_dict": {"x": torch.ones(2)}}, good)
    assert (
        checkpoint_io.load_from_checkpoint_weights_only(
            _RecordsLoads, good, dataset=None
        )
        == "model"
    )
    assert _RecordsLoads.calls == [(good, {"dataset": None})]


# ---------------------------------------------------------------------------
# Cache readers
# ---------------------------------------------------------------------------


def test_clean_cached_audio_refuses_pickled_code(
    tmp_path, monkeypatch, force_no_weights_only
):
    from piper_train import clean_cached_audio

    marker = tmp_path / "pwned"
    cache = tmp_path / "cache"
    cache.mkdir()
    torch.save(_OpensMarker(marker), cache / "evil.pt")
    torch.save(torch.zeros(1, 16), cache / "good.pt")

    _run_cli(monkeypatch, clean_cached_audio, ["--cache-dir", str(cache), "--delete"])

    assert not marker.exists()
    assert not (cache / "evil.pt").exists()
    assert (cache / "good.pt").exists()


def _write_dataset(tmp_path, audio_obj, spec_obj, **save_kwargs):
    audio_path = tmp_path / "u.pt"
    spec_path = tmp_path / "u.spec.pt"
    torch.save(audio_obj, audio_path, **save_kwargs)
    torch.save(spec_obj, spec_path, **save_kwargs)
    dataset_path = tmp_path / "dataset.jsonl"
    dataset_path.write_text(
        json.dumps(
            {
                "phoneme_ids": [1, 2, 3],
                "audio_norm_path": audio_path.name,
                "audio_spec_path": spec_path.name,
                "text": "u",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return dataset_path


def test_dataset_getitem_refuses_pickled_audio_cache(tmp_path):
    from piper_train.vits.dataset import PiperDataset

    marker = tmp_path / "pwned"
    dataset_path = _write_dataset(tmp_path, _OpensMarker(marker), torch.rand(513, 10))
    dataset = PiperDataset([dataset_path])
    _assert_refused(lambda: dataset[0], marker)


@pytest.mark.parametrize("zipped", [True, False], ids=["zip", "legacy"])
def test_dataset_spec_length_filter_refuses_pickled_spec_cache(tmp_path, zipped):
    """``max_spec_length`` reads the header of a large spec cache.

    A file that is not a plain saved tensor falls back to a full load; the
    error drops the utterance (logged), and the payload never runs.
    """
    from piper_train.vits.dataset import PiperDataset

    marker = tmp_path / "pwned"
    # Large enough that the stat-only bound does not skip the header read.
    dataset_path = _write_dataset(
        tmp_path,
        torch.rand(1, 2560),
        [_OpensMarker(marker), torch.zeros(513, 20)],
        _use_new_zipfile_serialization=zipped,
    )
    dataset = PiperDataset([dataset_path], max_spec_length=1)
    assert not marker.exists()
    assert len(dataset) == 0


@pytest.mark.parametrize("zipped", [True, False], ids=["zip", "legacy"])
def test_dataset_still_reads_tensor_and_npy_caches(tmp_path, zipped):
    from piper_train.vits.dataset import PiperDataset

    audio = torch.rand(1, 2560)
    spec = torch.rand(513, 10)
    dataset_path = _write_dataset(
        tmp_path, audio, spec, _use_new_zipfile_serialization=zipped
    )
    item = PiperDataset([dataset_path], max_spec_length=100)[0]
    assert torch.equal(item.audio_norm, audio)
    assert torch.equal(item.spectrogram, spec)

    # A .npy saved under the .pt name is still read as numpy.
    with open(tmp_path / "u.spec.pt", "wb") as f:
        np.save(f, spec.numpy())
    item = PiperDataset([dataset_path], max_spec_length=100)[0]
    assert torch.equal(item.spectrogram, spec)


def test_dataset_rejects_a_cache_that_is_not_a_tensor(tmp_path):
    from piper_train.vits.dataset import PiperDataset

    dataset_path = _write_dataset(
        tmp_path, {"audio": torch.rand(1, 8)}, torch.rand(513, 10)
    )
    with pytest.raises(ValueError, match="expected a saved tensor"):
        PiperDataset([dataset_path])[0]


# ---------------------------------------------------------------------------
# Training readers (resume / fine-tuning / --init-from-checkpoint) too
# ---------------------------------------------------------------------------


def _tiny_model():
    from piper_train.vits.lightning import VitsModel

    return VitsModel(**_TINY_CONFIG)


@pytest.mark.parametrize(
    "reader",
    [
        "load_checkpoint",
        "load_init_checkpoint",
        "load_multispeaker_checkpoint",
        "train_decoder_only.load_base",
    ],
)
def test_training_checkpoint_readers_refuse_pickled_code(
    tmp_path, force_no_weights_only, reader
):
    """A downloaded base (zs-v1 base.ckpt) must not run code it pickles."""
    ckpt, marker = _malicious_checkpoint(tmp_path)

    def call():
        if reader == "load_checkpoint":
            from piper_train.checkpoint_io import load_checkpoint

            load_checkpoint(ckpt)
        elif reader == "load_init_checkpoint":
            from piper_train.vits.init_checkpoint import load_init_checkpoint

            load_init_checkpoint(ckpt, _tiny_model())
        elif reader == "load_multispeaker_checkpoint":
            from piper_train.__main__ import load_multispeaker_checkpoint

            load_multispeaker_checkpoint(str(ckpt), _tiny_model())
        else:
            from piper_train.tools.train_decoder_only import load_base

            load_base(ckpt, pqmf_bank="checkpoint")

    _assert_refused(call, marker)


@pytest.mark.parametrize(
    ("cls", "saved"),
    [(pathlib.PosixPath, "/training/dataset"), (pathlib.WindowsPath, "C:/data")],
)
def test_load_checkpoint_reads_paths_from_either_os_with_weights_only(
    tmp_path, force_no_weights_only, cls, saved
):
    """weights_only=True still reads hparams paths saved on the other OS."""
    import io

    from piper_train.checkpoint_io import load_checkpoint

    class Saved:
        def __reduce__(self):
            return cls, (saved,)

    path = tmp_path / "model.ckpt"
    buffer = io.BytesIO()
    torch.save({"hyper_parameters": {"dataset": Saved()}, "x": torch.ones(2)}, buffer)
    path.write_bytes(buffer.getvalue())

    loaded = load_checkpoint(path)

    assert isinstance(loaded["hyper_parameters"]["dataset"], pathlib.Path)
    assert torch.equal(loaded["x"], torch.ones(2))


def test_trusted_reader_still_unpickles_everything(tmp_path):
    """detect_pqmf_variant --trust-checkpoint keeps the full unpickler."""
    from piper_train.checkpoint_io import load_trusted_checkpoint

    ckpt, marker = _malicious_checkpoint(tmp_path)
    load_trusted_checkpoint(ckpt)
    assert marker.exists()
