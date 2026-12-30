"""export_torchscript decides the traced inputs from the model, as export_onnx does.

``python -m piper_train.export_torchscript`` used to trace ``model_g.infer``
with ``(sequences, lengths, sid, noise_scale, length_scale, noise_scale_w)``
bound positionally to ``infer(x, x_lengths, sid, lid, noise_scale,
length_scale, ...)``: the noise scale went to ``lid``, the length scale to
``noise_scale`` and the noise width to ``length_scale``. A multilingual model
stopped (a float ``lid`` in ``emb_lang``), a zero-shot model stopped with
``Missing speaker_embeddings``, a prosody model never got its
``prosody_features`` and a single-speaker model spoke at a doubled speed.

The traced model now takes the inputs of the ONNX graph of the same
checkpoint, in its order: ``input``, ``input_lengths``, ``scales``
(noise, length, noise width), then ``speaker_embedding`` (zero-shot),
``lid`` (multilingual) and ``prosody_features`` (prosody) when the model has
them, and returns ``(audio, durations)``. The names are stored in the
archive (``piper_train.json``) for the readers. The tests go through the CLI
entry points (``main()``) of export_torchscript and infer_torchscript.
"""

import io
import json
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

_METADATA = "piper_train.json"

# (VitsModel kwargs, the inputs export_onnx gives the same model)
_CONFIGS = {
    "single-speaker": (
        {"num_speakers": 1},
        ["input", "input_lengths", "scales", "prosody_features"],
    ),
    "single-speaker-no-prosody": (
        {"num_speakers": 1, "prosody_dim": 0},
        ["input", "input_lengths", "scales"],
    ),
    "multilingual": (
        {"num_speakers": 1, "num_languages": 3, "gin_channels": 32},
        ["input", "input_lengths", "scales", "lid", "prosody_features"],
    ),
    "zero-shot": (
        {"num_speakers": 4, "gin_channels": 32},
        ["input", "input_lengths", "scales", "speaker_embedding", "prosody_features"],
    ),
    "zero-shot-multilingual-no-prosody": (
        {"num_speakers": 4, "num_languages": 3, "gin_channels": 32, "prosody_dim": 0},
        ["input", "input_lengths", "scales", "speaker_embedding", "lid"],
    ),
    "zero-shot-multilingual": (
        {
            "num_speakers": 4,
            "num_languages": 3,
            "gin_channels": 32,
            "use_sdp": False,
        },
        [
            "input",
            "input_lengths",
            "scales",
            "speaker_embedding",
            "lid",
            "prosody_features",
        ],
    ),
}


def _save_ckpt(model, path):
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": "2.5.0",
        },
        path,
    )
    return path


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """``exported(name)`` -> (ckpt path, .ts path), one export per config."""
    from piper_train import export_torchscript
    from piper_train.vits.lightning import VitsModel

    cache = {}

    def get(name):
        if name not in cache:
            kwargs, _names = _CONFIGS[name]
            torch.manual_seed(0)
            model = VitsModel(**_TINY_CONFIG, **kwargs)
            root = tmp_path_factory.mktemp(name)
            ckpt = _save_ckpt(model, root / "model.ckpt")
            output = root / "model.ts"
            mp = pytest.MonkeyPatch()
            try:
                mp.setattr(
                    sys, "argv", [export_torchscript.__name__, str(ckpt), str(output)]
                )
                export_torchscript.main()
            finally:
                mp.undo()
            cache[name] = (ckpt, output)
        return cache[name]

    return get


def _load_ts(path):
    extra = {_METADATA: ""}
    module = torch.jit.load(str(path), map_location="cpu", _extra_files=extra)
    return module, json.loads(extra[_METADATA])


def _feeds(names, length, *, n_languages, scales, seed):
    gen = torch.Generator().manual_seed(seed)
    values = {
        "input": torch.randint(1, 40, (1, length), generator=gen),
        "input_lengths": torch.LongTensor([length]),
        "scales": torch.FloatTensor(scales),
        "speaker_embedding": torch.randn(1, 192, generator=gen),
        "lid": torch.LongTensor([n_languages - 1]),
        "prosody_features": torch.randint(-3, 4, (1, length, 3), generator=gen),
    }
    return {name: values[name] for name in names}


def _eager(ckpt, feeds):
    """``SynthesizerTrn.infer`` of the checkpoint on the same inputs."""
    from piper_train.vits.lightning import VitsModel

    model_g = VitsModel.load_from_checkpoint(
        ckpt, dataset=None, map_location="cpu"
    ).model_g.eval()
    with torch.no_grad():
        model_g.dec.remove_weight_norm()
        scales = feeds["scales"]
        out = model_g.infer(
            feeds["input"],
            feeds["input_lengths"],
            lid=feeds.get("lid"),
            noise_scale=scales[0],
            length_scale=scales[1],
            noise_scale_w=scales[2],
            prosody_features=feeds.get("prosody_features"),
            speaker_embeddings=feeds.get("speaker_embedding"),
        )
    return out[0], out[4]


@pytest.mark.parametrize("name", list(_CONFIGS))
def test_traced_inputs_follow_the_model(exported, name):
    _ckpt, ts = exported(name)
    _module, meta = _load_ts(ts)

    assert meta["format"] == "piper_train.torchscript"
    assert meta["inputs"] == _CONFIGS[name][1]
    assert meta["outputs"] == ["output", "durations"]


@pytest.mark.parametrize("name", list(_CONFIGS))
@pytest.mark.parametrize(
    ("length", "scales"),
    [(50, [0.0, 1.0, 0.0]), (17, [0.0, 2.5, 0.0])],
    ids=["traced-length", "other-length-and-speed"],
)
def test_traced_model_matches_infer(exported, name, length, scales):
    """Same inputs, same audio and durations as SynthesizerTrn.infer."""
    ckpt, ts = exported(name)
    module, meta = _load_ts(ts)
    kwargs, _names = _CONFIGS[name]
    feeds = _feeds(
        meta["inputs"],
        length,
        n_languages=kwargs.get("num_languages", 1),
        scales=scales,
        seed=length,
    )

    with torch.no_grad():
        audio, durations = module(*feeds.values())
    expected_audio, expected_durations = _eager(ckpt, feeds)

    torch.testing.assert_close(durations, expected_durations, rtol=1e-5, atol=1e-5)
    assert audio.shape == expected_audio.shape
    torch.testing.assert_close(audio, expected_audio, rtol=1e-4, atol=1e-5)


def test_multilingual_lid_and_length_scale_reach_the_model(exported):
    """The language id conditions the audio and the length scale the speed."""
    _ckpt, ts = exported("multilingual")
    module, meta = _load_ts(ts)
    feeds = _feeds(meta["inputs"], 20, n_languages=3, scales=[0.0, 1.0, 0.0], seed=3)
    with torch.no_grad():
        base, base_durations = module(*feeds.values())
        feeds["lid"] = torch.LongTensor([0])
        other_lang, _ = module(*feeds.values())
        feeds["scales"] = torch.FloatTensor([0.0, 2.0, 0.0])
        _slow, slow_durations = module(*feeds.values())

    assert not torch.equal(base, other_lang)
    assert slow_durations.sum() > base_durations.sum()


def test_metadata_records_sample_rate_and_pqmf_bank(exported):
    _ckpt, ts = exported("single-speaker")
    _module, meta = _load_ts(ts)

    assert meta["sample_rate"] == 22050
    assert meta["pqmf_bank"]["bank"] in {"legacy", "canonical", "unknown"}


@pytest.mark.inference
@pytest.mark.parametrize("name", list(_CONFIGS))
def test_traced_inputs_are_the_onnx_inputs(exported, name, tmp_path):
    """The rule export_onnx uses, checked against its own graph inputs."""
    pytest.importorskip("onnx", reason="onnx required for torch.onnx.export")
    from piper_train import export_onnx

    ckpt, ts = exported(name)
    _module, meta = _load_ts(ts)

    model, _raw = export_onnx.load_model_for_export(ckpt)
    model_g = model.model_g
    export_onnx.set_export_mode(model_g, True)
    model_g.eval()
    with torch.no_grad():
        model_g.dec.remove_weight_norm()
    _dummy, onnx_names, _scales = export_onnx.export_generator_graph(
        model_g,
        tmp_path / "model.onnx",
        stochastic=True,
        use_zero_shot=model_g.n_speakers > 1 and hasattr(model_g, "spk_proj"),
    )

    assert meta["inputs"] == onnx_names


def test_multi_speaker_without_spk_proj_is_refused():
    """A speaker-conditioned model without spk_proj cannot be traced."""
    from piper_train import export_torchscript
    from piper_train.vits.lightning import VitsModel

    model_g = VitsModel(**_TINY_CONFIG, num_speakers=4, gin_channels=32).model_g
    del model_g.spk_proj

    with pytest.raises(ValueError, match="spk_proj"):
        export_torchscript.torchscript_input_names(model_g)


def test_trace_that_does_not_reproduce_infer_is_not_written(monkeypatch, tmp_path):
    """The exporter checks the traced model against infer before saving."""
    from piper_train import export_torchscript
    from piper_train.vits.lightning import VitsModel

    torch.manual_seed(0)
    ckpt = _save_ckpt(VitsModel(**_TINY_CONFIG, num_speakers=1), tmp_path / "m.ckpt")
    original = torch.jit.trace

    class _Off(torch.nn.Module):
        def __init__(self, traced):
            super().__init__()
            self.traced = traced

        def forward(self, *args):
            audio, durations = self.traced(*args)
            return audio + 1.0, durations

    def wrong_trace(*args, **kwargs):
        return _Off(original(*args, **kwargs))

    monkeypatch.setattr(torch.jit, "trace", wrong_trace)
    output = tmp_path / "model.ts"
    monkeypatch.setattr(
        sys, "argv", [export_torchscript.__name__, str(ckpt), str(output)]
    )
    with pytest.raises(SystemExit) as excinfo:
        export_torchscript.main()

    assert "does not reproduce" in str(excinfo.value.code)
    assert not output.exists()


# --- infer_torchscript, the reader ------------------------------------------


class _Recorder:
    """Wraps a loaded TorchScript module and records the inputs of each call."""

    def __init__(self, module):
        self.module = module
        self.calls = []

    def eval(self):
        self.module.eval()
        return self

    def __call__(self, *args):
        self.calls.append([a.clone() for a in args])
        return self.module(*args)


def _infer(monkeypatch, ts, out_dir, lines, *extra):
    from piper_train import infer_torchscript

    recorders = []
    original = torch.jit.load

    def load(*args, **kwargs):
        recorder = _Recorder(original(*args, **kwargs))
        recorders.append(recorder)
        return recorder

    monkeypatch.setattr(torch.jit, "load", load)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            infer_torchscript.__name__,
            "--model",
            str(ts),
            "--output-dir",
            str(out_dir),
            *extra,
        ],
    )
    monkeypatch.setattr(
        sys, "stdin", io.StringIO("".join(json.dumps(x) + "\n" for x in lines))
    )
    infer_torchscript.main()
    assert len(recorders) == 1
    return recorders[0].calls


def _wav_rate(path):
    import wave

    with wave.open(str(path), "rb") as wav:
        return wav.getframerate()


def test_infer_torchscript_feeds_the_recorded_inputs(exported, monkeypatch, tmp_path):
    """language_id, prosody_features and speaker_embedding of the JSONL line."""
    _ckpt, ts = exported("zero-shot-multilingual")
    emb = [0.01 * i for i in range(192)]
    lines = [
        {
            "phoneme_ids": [1, 5, 7, 2],
            "language_id": 2,
            "prosody_features": [[1, 2, 3], None, {"a1": -1, "a2": 0, "a3": 4}, None],
            "speaker_embedding": emb,
        },
        {"phoneme_ids": [1, 3, 2]},
    ]
    out_dir = tmp_path / "wav"
    calls = _infer(monkeypatch, ts, out_dir, lines)

    assert len(calls) == 2
    first = dict(zip(_CONFIGS["zero-shot-multilingual"][1], calls[0], strict=True))
    torch.testing.assert_close(first["input"], torch.LongTensor([[1, 5, 7, 2]]))
    torch.testing.assert_close(first["input_lengths"], torch.LongTensor([4]))
    torch.testing.assert_close(first["scales"], torch.FloatTensor([0.4, 1.0, 0.5]))
    torch.testing.assert_close(first["lid"], torch.LongTensor([2]))
    torch.testing.assert_close(
        first["prosody_features"],
        torch.LongTensor([[[1, 2, 3], [0, 0, 0], [-1, 0, 4], [0, 0, 0]]]),
    )
    torch.testing.assert_close(
        first["speaker_embedding"], torch.FloatTensor([emb]), rtol=0, atol=1e-7
    )
    second = dict(zip(_CONFIGS["zero-shot-multilingual"][1], calls[1], strict=True))
    # Absent: language 0, zero prosody, zero embedding (as infer_onnx feeds).
    torch.testing.assert_close(second["lid"], torch.LongTensor([0]))
    torch.testing.assert_close(second["prosody_features"], torch.zeros(1, 3, 3).long())
    torch.testing.assert_close(second["speaker_embedding"], torch.zeros(1, 192))
    for name in ("0.wav", "1.wav"):
        assert (out_dir / name).stat().st_size > 44
    assert _wav_rate(out_dir / "0.wav") == 22050


def test_infer_torchscript_single_speaker_feeds_no_speaker(
    exported, monkeypatch, tmp_path
):
    _ckpt, ts = exported("single-speaker-no-prosody")
    calls = _infer(
        monkeypatch, ts, tmp_path / "wav", [{"phoneme_ids": [1, 5, 2], "speaker_id": 3}]
    )

    assert len(calls) == 1
    assert len(calls[0]) == 3  # input, input_lengths, scales


def test_infer_torchscript_bad_language_id_stops(exported, monkeypatch, tmp_path):
    _ckpt, ts = exported("multilingual")
    with pytest.raises(SystemExit) as excinfo:
        _infer(
            monkeypatch,
            ts,
            tmp_path / "wav",
            [{"phoneme_ids": [1, 5, 2], "language_id": 3}],
        )

    assert "piper-plus: language_id: out-of-range" in str(excinfo.value.code)
    assert not (tmp_path / "wav" / "0.wav").exists()


def test_infer_torchscript_refuses_a_file_without_input_names(monkeypatch, tmp_path):
    """A .ts of the old exporter (six mis-bound inputs) says how to rewrite it."""
    from piper_train import infer_torchscript

    old = tmp_path / "old.ts"
    torch.jit.save(torch.jit.trace(torch.nn.Linear(2, 2), torch.zeros(1, 2)), str(old))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            infer_torchscript.__name__,
            "--model",
            str(old),
            "--output-dir",
            str(tmp_path / "wav"),
        ],
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"phoneme_ids": [1, 2]}\n'))
    with pytest.raises(SystemExit) as excinfo:
        infer_torchscript.main()

    message = str(excinfo.value.code)
    assert "piper_train.export_torchscript" in message
    assert str(old) in message
