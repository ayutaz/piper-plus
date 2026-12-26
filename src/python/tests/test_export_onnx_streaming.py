"""Tests for the streaming (encoder / decoder split) ONNX export and its reader.

``python -m piper_train.export_onnx_streaming CKPT OUT_DIR`` writes
``encoder.onnx`` (phoneme IDs -> latent ``z`` + ``y_mask`` [+ ``g``]) and
``decoder.onnx`` (``z`` + ``y_mask`` [+ ``g``] -> audio).  The encoder must
feed the duration predictor the same input as ``SynthesizerTrn.infer`` and the
regular ``export_onnx``: the encoder output concatenated with the projected
prosody features when ``prosody_dim > 0`` (the default is 16), and the
language embedding in the global conditioning when the model is multilingual.

``python -m piper_train.infer_onnx_streaming`` (``SpeechStreamer``) reads the
pair; it must feed the inputs the encoder declares.

Every test goes through the CLI entry points (``main()``) on a real Lightning
checkpoint and runs the exported graphs with onnxruntime.
"""

import io
import json
import sys

import numpy as np
import pytest


torch = pytest.importorskip("torch", reason="torch required")
ort = pytest.importorskip("onnxruntime", reason="onnxruntime required")

# unit + inference: run by the "inference and unit" lane of python-tests.yml
# (Unix), like the other ONNX export tests that drive torch.onnx.export.
pytestmark = [pytest.mark.unit, pytest.mark.inference]

_BASE_CONFIG = {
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

# name -> (prosody_dim, num_speakers, num_languages, gin_channels)
_CONFIGS = {
    "prosody16-single": (16, 1, 1, 0),
    "prosody0-single": (0, 1, 1, 0),
    "prosody16-multilingual": (16, 1, 2, 32),
    "prosody16-zero-shot": (16, 2, 1, 32),
    "prosody16-zero-shot-multilingual": (16, 2, 2, 32),
}
_ALL = list(_CONFIGS)

# Not the export's dummy length (50): the phoneme axis must be dynamic.
_PHONEMES = 13


def _save_checkpoint(path, name, *, ema):
    from piper_train.vits.lightning import VitsModel

    prosody_dim, num_speakers, num_languages, gin = _CONFIGS[name]
    torch.manual_seed(0)
    model = VitsModel(
        **_BASE_CONFIG,
        prosody_dim=prosody_dim,
        num_speakers=num_speakers,
        num_languages=num_languages,
        gin_channels=gin,
    )
    ckpt = {
        "state_dict": model.state_dict(),
        "hyper_parameters": dict(model.hparams),
        "pytorch-lightning_version": "2.5.0",
    }
    if ema:
        # Shadow weights that differ from the live ones, as EMACallback saves
        # them (named_parameters of model_g.dec / model_g.spk_proj).
        def shadow(module):
            return {
                n: p.detach() + 0.05 * torch.randn_like(p)
                for n, p in module.named_parameters()
            }

        ckpt["ema_generator_state"] = {"shadow_params": shadow(model.model_g.dec)}
        if num_speakers > 1:
            ckpt["ema_spk_proj_state"] = {
                "shadow_params": shadow(model.model_g.spk_proj)
            }
    torch.save(ckpt, path)
    return path


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """``exported(name, ema=False)`` -> (ckpt, streaming out_dir), cached."""
    from piper_train import export_onnx_streaming

    cache = {}

    def get(name, *, ema=False):
        key = (name, ema)
        if key not in cache:
            work = tmp_path_factory.mktemp(f"{name}-ema" if ema else name)
            ckpt = _save_checkpoint(work / "model.ckpt", name, ema=ema)
            out_dir = work / "streaming"
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(
                    sys, "argv", ["export_onnx_streaming", str(ckpt), str(out_dir)]
                )
                export_onnx_streaming.main()
            cache[key] = (ckpt, out_dir)
        return cache[key]

    return get


def _inputs(name, *, lid_value=0, phonemes=_PHONEMES):
    prosody_dim, num_speakers, num_languages, _ = _CONFIGS[name]
    rng = np.random.default_rng(7)
    phoneme_ids = rng.integers(1, 40, size=(1, phonemes), dtype=np.int64)
    feeds = {
        "input": phoneme_ids,
        "input_lengths": np.array([phonemes], dtype=np.int64),
        # noise_scale = noise_scale_w = 0 -> deterministic on both sides.
        "scales": np.array([0.0, 1.0, 0.0], dtype=np.float32),
    }
    if num_speakers > 1:
        feeds["speaker_embedding"] = rng.standard_normal((1, 192)).astype(np.float32)
    if num_languages > 1:
        feeds["lid"] = np.array([lid_value], dtype=np.int64)
    if prosody_dim > 0:
        # A1 in [-8, 8], A2/A3 in [0, 10]: non-zero so the projection matters.
        a1 = rng.integers(-8, 9, size=(1, phonemes, 1))
        a23 = rng.integers(0, 11, size=(1, phonemes, 2))
        feeds["prosody_features"] = np.concatenate([a1, a23], axis=2).astype(np.int64)
    return feeds


def _reference(ckpt, feeds):
    from piper_train.vits.lightning import VitsModel

    model_g = VitsModel.load_from_checkpoint(ckpt, dataset=None).model_g
    model_g.eval()

    def t(name):
        return torch.from_numpy(feeds[name]) if name in feeds else None

    with torch.no_grad():
        return model_g.infer(
            t("input"),
            t("input_lengths"),
            lid=t("lid"),
            noise_scale=0.0,
            length_scale=float(feeds["scales"][1]),
            noise_scale_w=0.0,
            prosody_features=t("prosody_features"),
            speaker_embeddings=t("speaker_embedding"),
        )


def _run_streaming(out_dir, feeds):
    enc = ort.InferenceSession(str(out_dir / "encoder.onnx"))
    dec = ort.InferenceSession(str(out_dir / "decoder.onnx"))
    enc_out = dict(
        zip(
            [o.name for o in enc.get_outputs()],
            enc.run(None, feeds),
            strict=True,
        )
    )
    dec_feeds = {i.name: enc_out[i.name] for i in dec.get_inputs()}
    (audio,) = dec.run(None, dec_feeds)
    return enc_out, audio


# ---------------------------------------------------------------------------
# export_onnx_streaming
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", _ALL)
def test_streaming_export_matches_pytorch_infer(exported, name):
    ckpt, out_dir = exported(name)
    feeds = _inputs(name)
    ref = _reference(ckpt, feeds)
    enc_out, audio = _run_streaming(out_dir, feeds)

    assert int(enc_out["y_mask"].sum()) == int(ref.y_mask.sum()), (
        "encoder durations differ from SynthesizerTrn.infer"
    )
    _z, z_p_ref, _m_p, _logs_p = ref.latents
    np.testing.assert_allclose(enc_out["z"], z_p_ref.numpy(), rtol=1e-4, atol=1e-5)

    ref_audio = ref.audio.numpy()
    assert audio.shape == ref_audio.shape
    np.testing.assert_allclose(audio, ref_audio, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("name", _ALL)
def test_streaming_encoder_inputs_follow_regular_export(exported, name):
    """Same optional input names, shapes and dtypes as ``export_onnx``."""
    prosody_dim, num_speakers, num_languages, _ = _CONFIGS[name]
    _, out_dir = exported(name)
    enc = ort.InferenceSession(str(out_dir / "encoder.onnx"))
    dec = ort.InferenceSession(str(out_dir / "decoder.onnx"))
    enc_inputs = {i.name: i for i in enc.get_inputs()}

    expected = ["input", "input_lengths", "scales"]
    if num_speakers > 1:
        expected.append("speaker_embedding")
    if num_languages > 1:
        expected.append("lid")
    if prosody_dim > 0:
        expected.append("prosody_features")
    assert [i.name for i in enc.get_inputs()] == expected

    if num_speakers > 1:
        spk = enc_inputs["speaker_embedding"]
        assert spk.type == "tensor(float)"
        assert spk.shape[1] == 192
    if num_languages > 1:
        assert enc_inputs["lid"].type == "tensor(int64)"
    if prosody_dim > 0:
        pf = enc_inputs["prosody_features"]
        assert pf.type == "tensor(int64)"
        assert len(pf.shape) == 3
        assert pf.shape[2] == 3
        assert not isinstance(pf.shape[0], int), "batch axis must be dynamic"
        assert not isinstance(pf.shape[1], int), "phoneme axis must be dynamic"

    # The global conditioning carries the speaker and/or language embedding;
    # the decoder (flow + vocoder) needs it whenever the encoder computes it.
    has_g = num_speakers > 1 or num_languages > 1
    assert ("g" in [o.name for o in enc.get_outputs()]) is has_g
    assert [i.name for i in dec.get_inputs()] == (
        ["z", "y_mask", "g"] if has_g else ["z", "y_mask"]
    )


@pytest.mark.parametrize("lid_value", [0, 1])
def test_streaming_export_language_and_prosody_reach_the_graph(exported, lid_value):
    """lid (incl. the per-language prosody zeroing) behaves as in ``infer``."""
    ckpt, out_dir = exported("prosody16-zero-shot-multilingual")
    feeds = _inputs("prosody16-zero-shot-multilingual", lid_value=lid_value)
    ref = _reference(ckpt, feeds)
    enc_out, audio = _run_streaming(out_dir, feeds)
    assert int(enc_out["y_mask"].sum()) == int(ref.y_mask.sum())
    np.testing.assert_allclose(audio, ref.audio.numpy(), rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("name", _ALL)
def test_streaming_export_matches_regular_export(exported, tmp_path, name):
    """Same checkpoint (with EMA weights), same inputs: same audio as export_onnx.

    Both exports apply the checkpoint's EMA weights, and both unify emb_lang
    for a single-speaker multilingual model (lid 1 here, so a missing
    unification would show). length_scale is not 1 so both graphs must scale
    the durations the same way. Both graphs sample noise from scales, so
    noise_scale and noise_scale_w are 0 to compare without randomness.
    """
    from piper_train import export_onnx

    ckpt, out_dir = exported(name, ema=True)
    regular = tmp_path / "regular.onnx"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", ["export_onnx", str(ckpt), str(regular), "--no-fp16"])
        export_onnx.main()

    feeds = _inputs(name, lid_value=1)
    feeds["scales"] = np.array([0.0, 1.2, 0.0], dtype=np.float32)
    enc_out, audio = _run_streaming(out_dir, feeds)

    session = ort.InferenceSession(str(regular))
    regular_audio, durations = session.run(["output", "durations"], feeds)

    assert int(enc_out["y_mask"].sum()) == int(np.ceil(durations).sum())
    assert audio.shape == regular_audio.shape
    np.testing.assert_allclose(audio, regular_audio, rtol=1e-3, atol=1e-4)

    # The EMA weights were really used (they move the audio away from infer).
    no_ema = _reference(ckpt, feeds).audio.numpy()
    if no_ema.shape == audio.shape:
        assert not np.allclose(audio, no_ema, rtol=1e-3, atol=1e-4)


# ---------------------------------------------------------------------------
# infer_onnx_streaming (the reader of the pair)
# ---------------------------------------------------------------------------


def _jsonl_line(feeds, *, with_speaker=True):
    utt = {"phoneme_ids": feeds["input"][0].tolist()}
    if "prosody_features" in feeds:
        utt["prosody_features"] = feeds["prosody_features"][0].tolist()
    if "lid" in feeds:
        utt["language_id"] = int(feeds["lid"][0])
    if with_speaker and "speaker_embedding" in feeds:
        utt["speaker_embedding"] = feeds["speaker_embedding"][0].tolist()
    return json.dumps(utt) + "\n"


def _run_infer_streaming_cli(out_dir, stdin_text, extra_args=()):
    from piper_train import infer_onnx_streaming

    stdout = io.TextIOWrapper(io.BytesIO())
    argv = [
        "infer_onnx_streaming",
        "--encoder",
        str(out_dir / "encoder.onnx"),
        "--decoder",
        str(out_dir / "decoder.onnx"),
        "--noise-scale",
        "0",
        "--noise-scale-w",
        "0",
        *extra_args,
    ]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", argv)
        mp.setattr(sys, "stdin", io.StringIO(stdin_text))
        mp.setattr(sys, "stdout", stdout)
        infer_onnx_streaming.main()
    return np.frombuffer(stdout.buffer.getvalue(), dtype=np.int16)


@pytest.mark.parametrize("name", _ALL)
def test_infer_streaming_cli_feeds_every_encoder_input(exported, name):
    """Chunked decoding writes exactly one hop of samples per frame."""
    _, out_dir = exported(name)
    feeds = _inputs(name, lid_value=1)
    enc_out, _audio = _run_streaming(out_dir, feeds)
    frames = int(enc_out["y_mask"].sum())

    samples = _run_infer_streaming_cli(
        out_dir,
        _jsonl_line(feeds),
        ["--chunk-size", "4", "--chunk-padding", "2"],
    )
    assert frames > 4 + 2 * 2, "fixture must be long enough to be chunked"
    assert samples.size == frames * 256
    assert np.any(samples != 0)


def test_infer_streaming_cli_short_utterance_is_written(exported):
    """An utterance too short to chunk is decoded whole and written."""
    from piper_train.vits.utils import audio_float_to_int16

    name = "prosody16-multilingual"
    _, out_dir = exported(name)
    feeds = _inputs(name, phonemes=4)
    _enc_out, audio = _run_streaming(out_dir, feeds)

    samples = _run_infer_streaming_cli(out_dir, _jsonl_line(feeds))
    expected = audio_float_to_int16(audio.squeeze())
    np.testing.assert_array_equal(samples, expected)


def test_infer_streaming_cli_requires_speaker_embedding(exported):
    name = "prosody16-zero-shot"
    _, out_dir = exported(name)
    feeds = _inputs(name)
    with pytest.raises(SystemExit, match="speaker_embedding"):
        _run_infer_streaming_cli(out_dir, _jsonl_line(feeds, with_speaker=False))
