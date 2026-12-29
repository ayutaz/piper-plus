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


# -----------------------------------------------------------------------------
# Speakers, EMA and the sample rate (found after #1532).
#
# * A multi-speaker generator conditions on a 192-dim speaker embedding
#   (``spk_proj``; ``emb_g`` was removed, ``sid`` is ignored). infer_generator
#   passed only ``sid``, so ``SynthesizerTrn.infer`` stopped with
#   ``Missing speaker_embeddings``. It now resolves the embedding as
#   infer_onnx does (--speaker-embedding / --speaker-id lookup of
#   speaker_{id}.npy / JSONL speaker_embedding, else zeros with a warning).
# * export_generator did not apply the checkpoint's EMA weights, which
#   export_onnx applies whenever the checkpoint has them; it now does,
#   with --no-ema to keep the raw weights.
# * infer_generator wrote every WAV at 22050 Hz; the generator file now
#   records the checkpoint's sample_rate and the WAV uses it.


def _save_ckpt(model, path, **extra):
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": "2.5.0",
            **extra,
        },
        path,
    )
    return path


@pytest.fixture
def infer_calls(monkeypatch):
    """Record the ``speaker_embeddings`` of every ``SynthesizerTrn.infer`` call."""
    from piper_train.vits.models import SynthesizerTrn

    calls = []
    original = SynthesizerTrn.infer

    def spy(self, *args, **kwargs):
        emb = kwargs.get("speaker_embeddings")
        calls.append(None if emb is None else emb.detach().clone())
        return original(self, *args, **kwargs)

    monkeypatch.setattr(SynthesizerTrn, "infer", spy)
    return calls


def _infer(monkeypatch, generator, out_dir, lines, *extra):
    from piper_train import infer_generator

    stdin = "".join(json.dumps(line) + "\n" for line in lines)
    _run(
        monkeypatch,
        infer_generator,
        ["--model", str(generator), "--output-dir", str(out_dir), *extra],
        stdin=stdin,
    )


def _wav_rate(path):
    import wave

    with wave.open(str(path), "rb") as wav:
        return wav.getframerate()


def test_multi_speaker_without_speaker_uses_zero_embedding_with_warning(
    tiny_checkpoint, monkeypatch, tmp_path, infer_calls, caplog
):
    """infer_onnx's default: zeros of the model's width, and a warning."""
    ckpt, _model = tiny_checkpoint(4)
    generator = _export(monkeypatch, ckpt, tmp_path / "generator.pt")
    out_dir = tmp_path / "wav"
    caplog.set_level("WARNING")

    _infer(monkeypatch, generator, out_dir, [{"phoneme_ids": [1, 5, 7, 2]}])

    assert (out_dir / "0.wav").stat().st_size > 44
    assert len(infer_calls) == 1
    torch.testing.assert_close(infer_calls[0], torch.zeros(1, 192))
    assert "no speaker embedding" in caplog.text


def test_multi_speaker_speaker_embedding_file_is_used(
    tiny_checkpoint, monkeypatch, tmp_path, infer_calls
):
    import numpy as np

    ckpt, _model = tiny_checkpoint(4)
    generator = _export(monkeypatch, ckpt, tmp_path / "generator.pt")
    emb = np.linspace(-1.0, 1.0, 192, dtype=np.float32)
    emb_path = tmp_path / "spk.npy"
    np.save(emb_path, emb)
    other = np.full(192, 0.25, dtype=np.float32)

    _infer(
        monkeypatch,
        generator,
        tmp_path / "wav",
        [
            {"phoneme_ids": [1, 5, 7, 2]},
            # The line's own embedding wins over the CLI one, as in infer_onnx.
            {"phoneme_ids": [1, 3, 2], "speaker_embedding": other.tolist()},
        ],
        "--speaker-embedding",
        str(emb_path),
    )

    assert len(infer_calls) == 2
    torch.testing.assert_close(infer_calls[0], torch.from_numpy(emb).unsqueeze(0))
    torch.testing.assert_close(infer_calls[1], torch.from_numpy(other).unsqueeze(0))


def test_multi_speaker_speaker_id_looks_up_per_speaker_embedding(
    tiny_checkpoint, monkeypatch, tmp_path, infer_calls
):
    """--speaker-id N reads speaker_N.npy from --dataset-dir (infer_onnx)."""
    import numpy as np

    ckpt, _model = tiny_checkpoint(4)
    generator = _export(monkeypatch, ckpt, tmp_path / "generator.pt")
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    emb = np.arange(192, dtype=np.float32) / 192.0
    np.save(dataset_dir / "speaker_2.npy", emb)

    _infer(
        monkeypatch,
        generator,
        tmp_path / "wav",
        [{"phoneme_ids": [1, 5, 7, 2]}],
        "--speaker-id",
        "2",
        "--dataset-dir",
        str(dataset_dir),
    )

    assert len(infer_calls) == 1
    torch.testing.assert_close(infer_calls[0], torch.from_numpy(emb).unsqueeze(0))


def test_multi_speaker_wrong_width_embedding_stops_before_synthesis(
    tiny_checkpoint, monkeypatch, tmp_path, infer_calls
):
    import numpy as np

    ckpt, _model = tiny_checkpoint(4)
    generator = _export(monkeypatch, ckpt, tmp_path / "generator.pt")
    emb_path = tmp_path / "spk.npy"
    np.save(emb_path, np.zeros(10, dtype=np.float32))

    with pytest.raises(SystemExit) as excinfo:
        _infer(
            monkeypatch,
            generator,
            tmp_path / "wav",
            [{"phoneme_ids": [1, 5, 2]}],
            "--speaker-embedding",
            str(emb_path),
        )

    assert "piper-plus: speaker_embedding: wrong-dim" in str(excinfo.value.code)
    assert infer_calls == []
    assert not (tmp_path / "wav" / "0.wav").exists()


def test_single_speaker_ignores_speaker_embedding_with_warning(
    tiny_checkpoint, monkeypatch, tmp_path, infer_calls, caplog
):
    import numpy as np

    ckpt, _model = tiny_checkpoint()
    generator = _export(monkeypatch, ckpt, tmp_path / "generator.pt")
    emb_path = tmp_path / "spk.npy"
    np.save(emb_path, np.ones(192, dtype=np.float32))
    caplog.set_level("WARNING")

    _infer(
        monkeypatch,
        generator,
        tmp_path / "wav",
        [{"phoneme_ids": [1, 5, 2]}],
        "--speaker-embedding",
        str(emb_path),
    )

    assert infer_calls == [None]
    assert "will be ignored" in caplog.text
    assert (tmp_path / "wav" / "0.wav").stat().st_size > 44


@pytest.fixture
def ema_checkpoint(tmp_path):
    """A multi-speaker checkpoint whose EMA state differs from its weights."""
    from piper_train.vits.lightning import VitsModel

    torch.manual_seed(1)
    model = VitsModel(**_TINY_CONFIG, num_speakers=4, gin_channels=32)
    dec_shadow = {
        name: (param.detach() + 0.5).clone()
        for name, param in model.model_g.dec.named_parameters()
    }
    spk_shadow = {
        name: (param.detach() - 0.25).clone()
        for name, param in model.model_g.spk_proj.named_parameters()
    }
    path = _save_ckpt(
        model,
        tmp_path / "ema.ckpt",
        ema_generator_state={
            "decay": 0.9995,
            "num_updates": 10,
            "shadow_params": dec_shadow,
        },
        ema_spk_proj_state={
            "decay": 0.9995,
            "num_updates": 10,
            "shadow_params": spk_shadow,
        },
    )
    return path, model, dec_shadow, spk_shadow


def _expected_generator_state(ckpt, dec_shadow=None, spk_shadow=None):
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
        if spk_shadow is not None:
            params = dict(model_g.spk_proj.named_parameters())
            for name, value in spk_shadow.items():
                params[name].copy_(value)
        model_g.dec.remove_weight_norm()
    return model_g.state_dict()


def _assert_state_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        torch.testing.assert_close(value, expected[key], rtol=0, atol=0, msg=key)


def test_export_generator_applies_checkpoint_ema(ema_checkpoint, monkeypatch, tmp_path):
    """As export_onnx: the decoder and spk_proj EMA weights, when present."""
    ckpt, _model, dec_shadow, spk_shadow = ema_checkpoint
    generator = _export(monkeypatch, ckpt, tmp_path / "generator.pt")

    data = torch.load(generator, map_location="cpu", weights_only=True)
    _assert_state_equal(
        data["state_dict"], _expected_generator_state(ckpt, dec_shadow, spk_shadow)
    )


def test_export_generator_no_ema_keeps_raw_weights(
    ema_checkpoint, monkeypatch, tmp_path
):
    from piper_train import export_generator

    ckpt, _model, _dec_shadow, _spk_shadow = ema_checkpoint
    output = tmp_path / "generator.pt"
    _run(monkeypatch, export_generator, [str(ckpt), str(output), "--no-ema"])

    data = torch.load(output, map_location="cpu", weights_only=True)
    _assert_state_equal(data["state_dict"], _expected_generator_state(ckpt))


@pytest.fixture
def checkpoint_16k(tmp_path):
    from piper_train.vits.lightning import VitsModel

    torch.manual_seed(0)
    model = VitsModel(**_TINY_CONFIG, num_speakers=1, sample_rate=16000)
    return _save_ckpt(model, tmp_path / "model16k.ckpt")


def test_infer_generator_writes_the_checkpoint_sample_rate(
    checkpoint_16k, monkeypatch, tmp_path
):
    generator = _export(monkeypatch, checkpoint_16k, tmp_path / "generator.pt")
    data = torch.load(generator, map_location="cpu", weights_only=True)
    assert data["sample_rate"] == 16000

    out_dir = tmp_path / "wav"
    _infer(monkeypatch, generator, out_dir, [{"phoneme_ids": [1, 5, 7, 2]}])
    assert _wav_rate(out_dir / "0.wav") == 16000


def test_infer_generator_sample_rate_flag_overrides_the_file(
    checkpoint_16k, monkeypatch, tmp_path
):
    generator = _export(monkeypatch, checkpoint_16k, tmp_path / "generator.pt")
    out_dir = tmp_path / "wav"
    _infer(
        monkeypatch,
        generator,
        out_dir,
        [{"phoneme_ids": [1, 5, 7, 2]}],
        "--sample-rate",
        "24000",
    )
    assert _wav_rate(out_dir / "0.wav") == 24000


def test_infer_generator_file_without_sample_rate_falls_back_with_warning(
    checkpoint_16k, monkeypatch, tmp_path, caplog
):
    """A file of #1532 (no sample_rate entry) is still read, at 22050 Hz."""
    generator = _export(monkeypatch, checkpoint_16k, tmp_path / "generator.pt")
    data = torch.load(generator, map_location="cpu", weights_only=True)
    data.pop("sample_rate", None)
    old = tmp_path / "old-v1.pt"
    torch.save(data, old)
    caplog.set_level("WARNING")

    out_dir = tmp_path / "wav"
    _infer(monkeypatch, old, out_dir, [{"phoneme_ids": [1, 5, 7, 2]}])
    assert _wav_rate(out_dir / "0.wav") == 22050
    assert "--sample-rate" in caplog.text


# --- language_id / prosody_features of the JSONL line -------------------------


@pytest.fixture(scope="module")
def multilingual_generator(tmp_path_factory):
    """A 3-language single-speaker generator file (prosody_dim 16)."""
    from piper_train import export_generator
    from piper_train.vits.lightning import VitsModel

    torch.manual_seed(0)
    model = VitsModel(**_TINY_CONFIG, num_speakers=1, num_languages=3, gin_channels=32)
    root = tmp_path_factory.mktemp("lang3")
    ckpt = _save_ckpt(model, root / "model.ckpt")
    output = root / "generator.pt"
    mp = pytest.MonkeyPatch()
    try:
        _run(mp, export_generator, [str(ckpt), str(output)])
    finally:
        mp.undo()
    return output


@pytest.fixture
def infer_kwargs(monkeypatch):
    """Record ``lid`` and ``prosody_features`` of every ``infer`` call."""
    from piper_train.vits.models import SynthesizerTrn

    calls = []
    original = SynthesizerTrn.infer

    def spy(self, *args, **kwargs):
        calls.append(
            {
                key: None if kwargs.get(key) is None else kwargs[key].clone()
                for key in ("lid", "prosody_features")
            }
        )
        return original(self, *args, **kwargs)

    monkeypatch.setattr(SynthesizerTrn, "infer", spy)
    return calls


def test_multilingual_language_id_of_the_line_conditions_the_model(
    multilingual_generator, monkeypatch, tmp_path, infer_kwargs
):
    """The line's language_id reaches emb_lang, as in infer_onnx."""
    lines = [
        {"phoneme_ids": [1, 5, 7, 2], "language_id": 2},
        {"phoneme_ids": [1, 5, 7, 2]},
    ]
    _infer(monkeypatch, multilingual_generator, tmp_path / "wav", lines)

    assert len(infer_kwargs) == 2
    torch.testing.assert_close(infer_kwargs[0]["lid"], torch.LongTensor([2]))
    # Absent: language 0, the id the ONNX feed gets when none is given.
    torch.testing.assert_close(infer_kwargs[1]["lid"], torch.LongTensor([0]))


@pytest.mark.parametrize(
    ("language_id", "code"),
    [(3, "out-of-range"), (-1, "out-of-range"), ("1", "wrong-dtype")],
)
def test_multilingual_bad_language_id_stops_before_synthesis(
    multilingual_generator, monkeypatch, tmp_path, infer_kwargs, language_id, code
):
    lines = [{"phoneme_ids": [1, 5, 7, 2], "language_id": language_id}]
    with pytest.raises(SystemExit) as exc:
        _infer(monkeypatch, multilingual_generator, tmp_path / "wav", lines)

    assert f"piper-plus: language_id: {code}" in str(exc.value)
    assert "line 1" in str(exc.value)
    assert infer_kwargs == []


def test_prosody_features_of_the_line_reach_the_duration_predictor(
    multilingual_generator, monkeypatch, tmp_path, infer_kwargs
):
    lines = [
        {
            "phoneme_ids": [1, 5, 7],
            "language_id": 0,
            "prosody_features": [{"a1": -2, "a2": 1, "a3": 3}, None, [0, 2, 1]],
        }
    ]
    _infer(monkeypatch, multilingual_generator, tmp_path / "wav", lines)

    expected = torch.LongTensor([[[-2, 1, 3], [0, 0, 0], [0, 2, 1]]])
    torch.testing.assert_close(infer_kwargs[0]["prosody_features"], expected)


def test_prosody_features_of_the_wrong_length_stop_before_synthesis(
    multilingual_generator, monkeypatch, tmp_path, infer_kwargs
):
    lines = [{"phoneme_ids": [1, 5, 7], "prosody_features": [None, None]}]
    with pytest.raises(SystemExit) as exc:
        _infer(monkeypatch, multilingual_generator, tmp_path / "wav", lines)

    assert "piper-plus: prosody_features:" in str(exc.value)
    assert infer_kwargs == []
