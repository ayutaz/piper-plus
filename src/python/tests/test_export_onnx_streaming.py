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
from pathlib import Path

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
    name = "prosody16-multilingual"
    _, out_dir = exported(name)
    feeds = _inputs(name, phonemes=4)
    _enc_out, audio = _run_streaming(out_dir, feeds)

    samples = _run_infer_streaming_cli(out_dir, _jsonl_line(feeds))
    np.testing.assert_array_equal(samples, _fixed_scale_int16(audio.squeeze()))


def test_infer_streaming_cli_without_speaker_embedding_feeds_zeros(exported):
    """No ``speaker_embedding`` in the JSONL line: the encoder gets zeros of
    its width, as every runtime feeds a graph that declares the input
    (docs/spec/onnx-io-signature.toml [runtime_feed]; the streaming encoder
    declares no mask). Same audio as an explicit zero embedding."""
    name = "prosody16-zero-shot"
    _, out_dir = exported(name)
    feeds = _inputs(name)
    zero = dict(feeds, speaker_embedding=np.zeros((1, 192), dtype=np.float32))
    _enc_out, audio = _run_streaming(out_dir, zero)

    samples = _run_infer_streaming_cli(out_dir, _jsonl_line(feeds, with_speaker=False))
    np.testing.assert_array_equal(samples, _fixed_scale_int16(audio.squeeze()))


def test_infer_streaming_cli_embedding_of_another_width_is_wrong_dim(exported):
    """The encoder's width (192) is resolved at load; a JSONL embedding of
    another width is refused, never fitted to the encoder."""
    name = "prosody16-zero-shot"
    _, out_dir = exported(name)
    feeds = _inputs(name)
    utt = json.loads(_jsonl_line(feeds))
    utt["speaker_embedding"] = [0.05] * 193
    with pytest.raises(SystemExit) as excinfo:
        _run_infer_streaming_cli(out_dir, json.dumps(utt) + "\n")
    message = str(excinfo.value.code)
    assert message.startswith("piper-plus: speaker_embedding: wrong-dim"), message
    assert "192" in message and "[JSONL line 1]" in message


@pytest.mark.parametrize(
    ("config_dim", "code"),
    [
        (256, "config-dim-mismatch"),
        ("192", "invalid-config-dim"),
        (0, "invalid-config-dim"),
    ],
)
def test_infer_streaming_cli_config_dim_is_checked_at_load(
    exported, tmp_path, config_dim, code
):
    """--config speaker_embedding_dim must agree with the encoder's static
    width (docs/spec/inference-input-contract.toml
    [speaker_embedding.resolution]); one line, before any synthesis."""
    name = "prosody16-zero-shot"
    _, out_dir = exported(name)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"speaker_embedding_dim": config_dim}))
    with pytest.raises(SystemExit) as excinfo:
        _run_infer_streaming_cli(
            out_dir, _jsonl_line(_inputs(name)), ["--config", str(config)]
        )
    message = str(excinfo.value.code)
    assert message.startswith(f"piper-plus: speaker_embedding: {code} ("), message
    assert "\n" not in message


def test_infer_streaming_cli_matching_config_dim_synthesizes(exported, tmp_path):
    name = "prosody16-zero-shot"
    _, out_dir = exported(name)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"speaker_embedding_dim": 192}))
    samples = _run_infer_streaming_cli(
        out_dir, _jsonl_line(_inputs(name)), ["--config", str(config)]
    )
    assert samples.size > 0


def _run_infer_streaming_cli_capturing(
    out_dir, stdin_text, extra_args=(), *, stdin_bytes=None, encoder=None
):
    """``_run_infer_streaming_cli`` that also returns what reached stdout
    when the run stops with ``SystemExit``: ``(exit, samples)``.
    ``stdin_bytes`` replaces ``stdin_text`` with a UTF-8 text stream over
    those bytes (as ``sys.stdin`` is); ``encoder`` replaces the encoder path."""
    from piper_train import infer_onnx_streaming

    stdout = io.TextIOWrapper(io.BytesIO())
    argv = [
        "infer_onnx_streaming",
        "--encoder",
        str(out_dir / "encoder.onnx" if encoder is None else encoder),
        "--decoder",
        str(out_dir / "decoder.onnx"),
        "--noise-scale",
        "0",
        "--noise-scale-w",
        "0",
        *extra_args,
    ]
    exit_exc = None
    stdin = (
        io.StringIO(stdin_text)
        if stdin_bytes is None
        else io.TextIOWrapper(io.BytesIO(stdin_bytes), encoding="utf-8")
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", argv)
        mp.setattr(sys, "stdin", stdin)
        mp.setattr(sys, "stdout", stdout)
        try:
            infer_onnx_streaming.main()
        except SystemExit as e:
            exit_exc = e
    return exit_exc, np.frombuffer(stdout.buffer.getvalue(), dtype=np.int16)


# docs/spec/onnx-io-signature.toml [runtime_feed.jsonl_ids], as
# piper_train.infer_onnx: a JSON integer >= 0; null / absent is "not given".
_BAD_IDS = [
    ("1", "wrong-dtype"),
    (True, "wrong-dtype"),
    (1.7, "wrong-dtype"),
    (1.0, "wrong-dtype"),
    ([1], "wrong-dtype"),
    (-1, "out-of-range"),
]


@pytest.mark.parametrize("key", ["language_id", "speaker_id"])
@pytest.mark.parametrize(
    ("value", "code"), _BAD_IDS, ids=[repr(v) for v, _ in _BAD_IDS]
)
def test_infer_streaming_cli_bad_id_is_one_error_line(exported, key, value, code):
    """A bad id stops the run with one ``piper-plus: <key>: <code>`` line
    and nothing written for that line. ``speaker_id`` is checked like
    ``infer_onnx`` does, whether or not the encoder declares ``sid``."""
    name = "prosody16-zero-shot-multilingual"
    _, out_dir = exported(name)
    utt = json.loads(_jsonl_line(_inputs(name)))
    utt[key] = value
    exc, samples = _run_infer_streaming_cli_capturing(out_dir, json.dumps(utt) + "\n")
    assert exc is not None, f"{key}={value!r} was accepted"
    message = str(exc.code)
    assert message.startswith(f"piper-plus: {key}: {code} ("), message
    assert message.endswith("[JSONL line 1]"), message
    assert "\n" not in message
    assert samples.size == 0


def test_infer_streaming_cli_bad_id_on_a_later_line(exported):
    """Line 1 is synthesized and written (the output streams per line);
    line 2 stops the run before it is synthesized."""
    name = "prosody16-zero-shot-multilingual"
    _, out_dir = exported(name)
    good = _jsonl_line(_inputs(name, lid_value=1))
    bad = json.loads(good)
    bad["language_id"] = "1"
    first = _run_infer_streaming_cli(out_dir, good)
    exc, samples = _run_infer_streaming_cli_capturing(
        out_dir, good + json.dumps(bad) + "\n"
    )
    assert exc is not None
    assert str(exc.code).startswith("piper-plus: language_id: wrong-dtype (")
    assert str(exc.code).endswith("[JSONL line 2]")
    np.testing.assert_array_equal(samples, first)


@pytest.mark.parametrize("form", ["null", "absent"])
def test_infer_streaming_cli_null_or_absent_language_id_is_lid_0(exported, form):
    name = "prosody16-zero-shot-multilingual"
    _, out_dir = exported(name)
    feeds = _inputs(name, lid_value=0)
    _enc_out, audio = _run_streaming(out_dir, feeds)
    utt = json.loads(_jsonl_line(feeds))
    if form == "null":
        utt["language_id"] = None
    else:
        del utt["language_id"]
    samples = _run_infer_streaming_cli(out_dir, json.dumps(utt) + "\n")
    np.testing.assert_array_equal(samples, _fixed_scale_int16(audio.squeeze()))


def test_infer_streaming_cli_bad_id_exits_1_with_one_stderr_line(exported, tmp_path):
    """The process: exit status 1, one ``piper-plus: `` line on stderr, no
    PCM on stdout."""
    import os
    import subprocess
    from pathlib import Path

    name = "prosody16-zero-shot-multilingual"
    _, out_dir = exported(name)
    utt = json.loads(_jsonl_line(_inputs(name)))
    utt["language_id"] = "1"
    src = Path(__file__).resolve().parents[1]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(src), os.environ.get("PYTHONPATH", "")]),
        "PIPER_PLUS_DISABLE_WARMUP": "1",
    }
    proc = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "piper_train.infer_onnx_streaming",
            "--encoder",
            str(out_dir / "encoder.onnx"),
            "--decoder",
            str(out_dir / "decoder.onnx"),
        ],
        input=(json.dumps(utt) + "\n").encode(),
        capture_output=True,
        env=env,
        cwd=tmp_path,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 1
    assert proc.stdout == b""
    errors = [
        line
        for line in proc.stderr.decode().splitlines()
        if line.startswith("piper-plus: ")
    ]
    assert errors == [
        line for line in errors if line.startswith("piper-plus: language_id: ")
    ]
    assert len(errors) == 1, proc.stderr.decode()


# Invalid input (B-2), as piper_train.infer_onnx refuses it: one
# "piper-plus: <field>: <code> (...) [JSONL line N]" line before the encoder
# runs, nothing written for that line.
def _raw_streaming_line(name, key, raw):
    """A JSONL line of ``name`` with ``key`` written as the JSON text ``raw``
    (``NaN``, ``1e400``, integers past 2^63)."""
    utt = json.loads(_jsonl_line(_inputs(name)))
    utt.pop(key, None)
    body = json.dumps(utt)[:-1]
    sep = ", " if utt else ""
    return body + f'{sep}"{key}": {raw}' + "}\n"


def _raw_floats(value, n=192):
    return "[" + ", ".join([value] * n) + "]"


_STREAM_EMB_WRONG_DTYPE = [
    pytest.param('"abc"', id="string"),
    pytest.param("123", id="number"),
    pytest.param("{}", id="object"),
    pytest.param(_raw_floats('"0.5"'), id="string-elements"),
    pytest.param(_raw_floats("true"), id="bool-elements"),
    pytest.param(_raw_floats("null"), id="null-elements"),
    pytest.param("[" + _raw_floats("0.05") + "]", id="nested"),
    pytest.param("[NaN, " + _raw_floats("0.05", 191)[1:], id="nan"),
    pytest.param("[1e400, " + _raw_floats("0.05", 191)[1:], id="non-finite"),
    pytest.param('["0.5"]', id="type-before-width"),
]


def _assert_stream_refused(exc, samples, prefix):
    assert exc is not None, "the line was accepted"
    message = str(exc.code)
    assert message.startswith(prefix), message
    assert message.endswith("[JSONL line 1]"), message
    assert "\n" not in message
    assert samples.size == 0


@pytest.mark.parametrize("raw", _STREAM_EMB_WRONG_DTYPE)
def test_infer_streaming_cli_embedding_wrong_dtype(exported, raw):
    name = "prosody16-zero-shot"
    _, out_dir = exported(name)
    exc, samples = _run_infer_streaming_cli_capturing(
        out_dir, _raw_streaming_line(name, "speaker_embedding", raw)
    )
    _assert_stream_refused(exc, samples, "piper-plus: speaker_embedding: wrong-dtype (")


def test_infer_streaming_cli_embedding_type_on_an_encoder_without_the_input(
    exported,
):
    """The type is checked whether or not the encoder declares the input."""
    name = "prosody16-multilingual"
    _, out_dir = exported(name)
    exc, samples = _run_infer_streaming_cli_capturing(
        out_dir, _raw_streaming_line(name, "speaker_embedding", '"abc"')
    )
    _assert_stream_refused(exc, samples, "piper-plus: speaker_embedding: wrong-dtype (")


@pytest.mark.parametrize("key", ["language_id", "speaker_id"])
@pytest.mark.parametrize("raw", ["9223372036854775808", "18446744073709551616"])
def test_infer_streaming_cli_id_past_int64_is_out_of_range(exported, key, raw):
    name = "prosody16-zero-shot-multilingual"
    _, out_dir = exported(name)
    exc, samples = _run_infer_streaming_cli_capturing(
        out_dir, _raw_streaming_line(name, key, raw)
    )
    _assert_stream_refused(exc, samples, f"piper-plus: {key}: out-of-range (")


def test_infer_streaming_cli_speaker_id_at_num_speakers(exported, tmp_path):
    """--config num_speakers 2: speaker_id 2 is out-of-range, 1 is taken."""
    name = "prosody16-zero-shot"
    _, out_dir = exported(name)
    extra = _streaming_config(tmp_path, num_speakers=2)
    exc, samples = _run_infer_streaming_cli_capturing(
        out_dir, _raw_streaming_line(name, "speaker_id", "2"), extra
    )
    _assert_stream_refused(exc, samples, "piper-plus: speaker_id: out-of-range (")
    samples = _run_infer_streaming_cli(
        out_dir, _raw_streaming_line(name, "speaker_id", "1"), extra
    )
    assert samples.size > 0


@pytest.mark.parametrize(
    "raw",
    ['[1, "a", 2]', "[1, 4.5, 2]", "[1, null, 2]", "[1, true, 2]", '"abc"'],
    ids=["string-element", "float-element", "null-element", "bool-element", "string"],
)
def test_infer_streaming_cli_phoneme_ids_wrong_dtype(exported, raw):
    name = "prosody0-single"
    _, out_dir = exported(name)
    exc, samples = _run_infer_streaming_cli_capturing(
        out_dir, _raw_streaming_line(name, "phoneme_ids", raw)
    )
    _assert_stream_refused(exc, samples, "piper-plus: phoneme_ids: wrong-dtype (")


def test_infer_streaming_cli_language_id_outside_the_map_is_out_of_range(
    exported, tmp_path
):
    name = "prosody16-multilingual"
    _, out_dir = exported(name)
    exc, samples = _run_infer_streaming_cli_capturing(
        out_dir,
        _raw_streaming_line(name, "language_id", "4"),
        _streaming_config(tmp_path, language_id_map={"ja": 0, "en": 1}),
    )
    _assert_stream_refused(exc, samples, "piper-plus: language_id: out-of-range (")


def test_infer_streaming_cli_language_id_outside_num_languages_is_out_of_range(
    exported, tmp_path
):
    name = "prosody16-multilingual"
    _, out_dir = exported(name)
    exc, samples = _run_infer_streaming_cli_capturing(
        out_dir,
        _raw_streaming_line(name, "language_id", "5"),
        _streaming_config(tmp_path, num_languages=2),
    )
    _assert_stream_refused(exc, samples, "piper-plus: language_id: out-of-range (")


@pytest.mark.parametrize(
    "text", ["{not json", "", "[1, 2]"], ids=["syntax", "empty", "not-an-object"]
)
def test_infer_streaming_cli_broken_config_is_invalid_json(exported, tmp_path, text):
    name = "prosody0-single"
    _, out_dir = exported(name)
    config = tmp_path / "config.json"
    config.write_text(text, encoding="utf-8")
    exc, samples = _run_infer_streaming_cli_capturing(
        out_dir, _jsonl_line(_inputs(name)), ["--config", str(config)]
    )
    assert exc is not None
    message = str(exc.code)
    assert message.startswith("piper-plus: config: invalid-json ("), message
    assert str(config) in message
    assert "\n" not in message
    assert samples.size == 0


@pytest.mark.parametrize(
    "line", ['{"language_id": 0}', '{"phoneme_ids": null}'], ids=["absent", "null"]
)
def test_infer_streaming_cli_phoneme_ids_missing(exported, line):
    _, out_dir = exported("prosody0-single")
    exc, samples = _run_infer_streaming_cli_capturing(out_dir, line + "\n")
    _assert_stream_refused(exc, samples, "piper-plus: phoneme_ids: missing (")


@pytest.mark.parametrize(
    "raw", ["9223372036854775808", "-9223372036854775809"], ids=["2p63", "-2p63-1"]
)
def test_infer_streaming_cli_phoneme_id_past_int64_is_out_of_range(exported, raw):
    _, out_dir = exported("prosody0-single")
    exc, samples = _run_infer_streaming_cli_capturing(
        out_dir, '{"phoneme_ids": [1, ' + raw + ", 2]}\n"
    )
    _assert_stream_refused(exc, samples, "piper-plus: phoneme_ids: out-of-range (")


@pytest.mark.parametrize(
    ("kind", "code"), [("directory", "unreadable"), ("absent", "missing")]
)
def test_infer_streaming_cli_config_that_cannot_be_opened(
    exported, tmp_path, kind, code
):
    name = "prosody0-single"
    _, out_dir = exported(name)
    config = tmp_path / "config.json"
    if kind == "directory":
        config.mkdir()
    exc, samples = _run_infer_streaming_cli_capturing(
        out_dir, _jsonl_line(_inputs(name)), ["--config", str(config)]
    )
    assert exc is not None
    message = str(exc.code)
    assert message.startswith(f"piper-plus: config: {code} ("), message
    assert str(config) in message
    assert "\n" not in message
    assert samples.size == 0


@pytest.mark.parametrize("line", ["{bad", '{"phoneme_ids": [1, 2]'])
def test_infer_streaming_cli_line_that_is_not_json(exported, line):
    _, out_dir = exported("prosody0-single")
    exc, samples = _run_infer_streaming_cli_capturing(out_dir, line + "\n")
    _assert_stream_refused(exc, samples, "piper-plus: jsonl: invalid-json (")


@pytest.mark.parametrize(
    ("line", "kind"),
    [("[1, 2]", "list"), ("5", "int"), ('"s"', "str"), ("null", "null")],
)
def test_infer_streaming_cli_line_that_is_not_an_object(exported, line, kind):
    _, out_dir = exported("prosody0-single")
    exc, samples = _run_infer_streaming_cli_capturing(out_dir, line + "\n")
    _assert_stream_refused(
        exc,
        samples,
        f"piper-plus: jsonl: wrong-dtype (the line is {kind}, expected an object)",
    )


def test_infer_streaming_cli_blank_lines_are_still_skipped(exported):
    name = "prosody0-single"
    _, out_dir = exported(name)
    line = _jsonl_line(_inputs(name))
    once = _run_infer_streaming_cli(out_dir, line)
    with_blanks = _run_infer_streaming_cli(out_dir, "\n  \n" + line + "\n")
    np.testing.assert_array_equal(with_blanks, once)


def test_infer_streaming_cli_line_number_counts_blank_lines(exported):
    name = "prosody0-single"
    _, out_dir = exported(name)
    line = _jsonl_line(_inputs(name))
    exc, _ = _run_infer_streaming_cli_capturing(
        out_dir, "\n" + line + "  \n" + '{"phoneme_ids": "x"}\n'
    )
    assert exc is not None
    assert str(exc.code).startswith("piper-plus: phoneme_ids: wrong-dtype (")
    assert str(exc.code).endswith("[JSONL line 4]"), exc.code


def test_infer_streaming_cli_phoneme_ids_empty(exported):
    _, out_dir = exported("prosody0-single")
    exc, samples = _run_infer_streaming_cli_capturing(out_dir, '{"phoneme_ids": []}\n')
    _assert_stream_refused(exc, samples, "piper-plus: phoneme_ids: empty (")


def _num_symbols_config(tmp_path, **config):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return ["--config", str(path)]


@pytest.mark.parametrize(
    ("raw", "config"),
    [
        pytest.param("[1, -1, 2]", None, id="negative-without-config"),
        pytest.param("[1, 40, 2]", {"num_symbols": 40}, id="num-symbols"),
        pytest.param(
            "[1, 40, 2]",
            {"phoneme_id_map": {"_": [0], "a": [39]}},
            id="map-max-plus-1",
        ),
    ],
)
def test_infer_streaming_cli_phoneme_id_outside_the_vocabulary(
    exported, tmp_path, raw, config
):
    _, out_dir = exported("prosody0-single")
    extra = _num_symbols_config(tmp_path, **config) if config else []
    exc, samples = _run_infer_streaming_cli_capturing(
        out_dir, f'{{"phoneme_ids": {raw}}}\n', extra
    )
    _assert_stream_refused(exc, samples, "piper-plus: phoneme_ids: out-of-range (")


def test_infer_streaming_cli_phoneme_id_below_num_symbols_is_accepted(
    exported, tmp_path
):
    _, out_dir = exported("prosody0-single")
    samples = _run_infer_streaming_cli(
        out_dir,
        '{"phoneme_ids": [1, 39, 0, 2]}\n',
        _num_symbols_config(tmp_path, num_symbols=40),
    )
    assert samples.size > 0


@pytest.mark.parametrize("value", ["9223372036854775808", "-9223372036854775809"])
def test_infer_streaming_cli_prosody_value_outside_int64(exported, value):
    name = "prosody16-multilingual"
    _, out_dir = exported(name)
    utt = json.loads(_jsonl_line(_inputs(name)))
    rows = utt.pop("prosody_features")
    text = ", ".join(json.dumps(r) for r in rows[:-1]) + f", [{value}, 0, 0]"
    line = json.dumps(utt)[:-1] + f', "prosody_features": [{text}]}}\n'
    exc, samples = _run_infer_streaming_cli_capturing(out_dir, line)
    _assert_stream_refused(exc, samples, "piper-plus: prosody_features: out-of-range (")


def _assert_stream_flag_refused(exc, samples, expected):
    assert exc is not None, "the run was accepted"
    message = str(exc.code)
    assert message.startswith(expected), message
    assert "\n" not in message
    assert samples.size == 0


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (
            ["--noise-scale", "nan"],
            "piper-plus: scales: noise-scale-out-of-range "
            "(noise_scale=nan, expected [0, 5])",
        ),
        (
            ["--length-scale", "0"],
            "piper-plus: scales: length-scale-out-of-range "
            "(length_scale=0.0, expected (0, 5])",
        ),
        (
            ["--noise-scale-w", "inf"],
            "piper-plus: scales: noise-w-out-of-range (noise_w=inf, expected [0, 5])",
        ),
        (
            ["--sample-rate", "0"],
            "piper-plus: sample-rate: out-of-range (--sample-rate 0; must be >= 1)",
        ),
        (
            ["--chunk-size", "0"],
            "piper-plus: chunk-size: out-of-range (--chunk-size 0; must be >= 1)",
        ),
        (
            ["--chunk-size", "-1"],
            "piper-plus: chunk-size: out-of-range (--chunk-size -1; must be >= 1)",
        ),
        (
            ["--chunk-padding", "-1"],
            "piper-plus: chunk-padding: out-of-range "
            "(--chunk-padding -1; must be >= 0)",
        ),
    ],
    ids=[
        "noise-nan",
        "length-0",
        "noise-w-inf",
        "sample-rate-0",
        "chunk-size-0",
        "chunk-size-neg",
        "chunk-padding-neg",
    ],
)
def test_infer_streaming_cli_flag_out_of_range(exported, argv, expected):
    name = "prosody0-single"
    _, out_dir = exported(name)
    exc, samples = _run_infer_streaming_cli_capturing(
        out_dir, _jsonl_line(_inputs(name)), argv
    )
    _assert_stream_flag_refused(exc, samples, expected)


def test_infer_streaming_cli_encoder_missing(exported, tmp_path):
    name = "prosody0-single"
    _, out_dir = exported(name)
    missing = tmp_path / "missing.onnx"
    exc, samples = _run_infer_streaming_cli_capturing(
        out_dir, _jsonl_line(_inputs(name)), encoder=missing
    )
    _assert_stream_flag_refused(exc, samples, f"piper-plus: model: missing ({missing}")


def test_infer_streaming_cli_encoder_that_is_not_onnx(exported, tmp_path):
    name = "prosody0-single"
    _, out_dir = exported(name)
    bad = tmp_path / "bad.onnx"
    bad.write_bytes(b"not an onnx model")
    exc, samples = _run_infer_streaming_cli_capturing(
        out_dir, _jsonl_line(_inputs(name)), encoder=bad
    )
    _assert_stream_flag_refused(exc, samples, f"piper-plus: model: invalid-onnx ({bad}")


def test_infer_streaming_cli_stdin_that_is_not_utf8(exported):
    name = "prosody0-single"
    _, out_dir = exported(name)
    line = _jsonl_line(_inputs(name)).encode()
    exc, _ = _run_infer_streaming_cli_capturing(
        out_dir, "", stdin_bytes=line + b'{"phoneme_ids": [1], "x": "\xff"}\n'
    )
    assert exc is not None
    message = str(exc.code)
    assert message.startswith("piper-plus: jsonl: invalid-utf8 ("), message
    assert message.endswith("[JSONL line 2]"), message


# docs/spec/cli-flag-contract.toml [language_resolution], as infer_onnx and
# the runtime CLIs read a JSONL line's language_id when --config is given:
# an id the config's language_id_map lacks stops the run; a config without a
# map and num_languages <= 1 warns once and lid gets 0; without a map but
# num_languages N > 1 an id in [0, N) is fed and one outside it stops the run;
# without --config the id goes unchecked.
@pytest.fixture
def lid_spy(monkeypatch):
    """The ``lid`` of every feed passed to ``onnxruntime.InferenceSession.run``
    (the real run still happens). The export unifies emb_lang for a
    single-speaker model, so the audio cannot tell the ids apart."""
    lids: list[list[int]] = []
    real_run = ort.InferenceSession.run
    # The warmup feeds lid 0 before any line.
    monkeypatch.setenv("PIPER_PLUS_DISABLE_WARMUP", "1")

    def run(self, output_names, input_feed, run_options=None):
        if "lid" in input_feed:
            lids.append(np.asarray(input_feed["lid"]).tolist())
        return real_run(self, output_names, input_feed, run_options)

    monkeypatch.setattr(ort.InferenceSession, "run", run)
    return lids


def _streaming_config(tmp_path, **keys):
    config = tmp_path / "config.json"
    config.write_text(json.dumps(keys), encoding="utf-8")
    return ["--config", str(config)]


def test_infer_streaming_cli_language_id_without_map_warns_and_feeds_lid_0(
    exported, tmp_path, caplog, lid_spy
):
    name = "prosody16-multilingual"
    _, out_dir = exported(name)
    lid_spy.clear()  # the export checks its graphs with lid 0
    line = _jsonl_line(_inputs(name, lid_value=1))
    with caplog.at_level("WARNING"):
        samples = _run_infer_streaming_cli(
            out_dir, line + line, _streaming_config(tmp_path)
        )
    assert samples.size > 0
    assert lid_spy == [[0], [0]]
    warnings = [
        r.getMessage()
        for r in caplog.records
        if "has no language_id_map" in r.getMessage()
    ]
    assert len(warnings) == 1, warnings
    assert "language_id 1" in warnings[0]


@pytest.mark.parametrize(
    "config_keys",
    [None, {"num_languages": 2}, {"language_id_map": {"ja": 0, "en": 1}}],
    ids=["no-config", "no-map-two-languages", "map"],
)
def test_infer_streaming_cli_language_id_is_fed(
    exported, tmp_path, caplog, lid_spy, config_keys
):
    name = "prosody16-multilingual"
    _, out_dir = exported(name)
    lid_spy.clear()  # the export checks its graphs with lid 0
    extra = [] if config_keys is None else _streaming_config(tmp_path, **config_keys)
    with caplog.at_level("WARNING"):
        samples = _run_infer_streaming_cli(
            out_dir, _jsonl_line(_inputs(name, lid_value=1)), extra
        )
    assert samples.size > 0
    assert lid_spy == [[1]]
    assert "has no language_id_map" not in caplog.text


def test_infer_streaming_cli_language_id_outside_the_map_stops(
    exported, tmp_path, lid_spy
):
    name = "prosody16-multilingual"
    _, out_dir = exported(name)
    lid_spy.clear()  # the export checks its graphs with lid 0
    utt = json.loads(_jsonl_line(_inputs(name)))
    utt["language_id"] = 4
    exc, samples = _run_infer_streaming_cli_capturing(
        out_dir,
        json.dumps(utt) + "\n",
        _streaming_config(tmp_path, language_id_map={"ja": 0, "en": 1}),
    )
    assert exc is not None, "language_id 4 was accepted"
    message = str(exc.code)
    assert "language_id 4 is not in this model's language_id_map" in message
    assert "available: ja, en" in message
    assert message.endswith("[JSONL line 1]"), message
    assert "\n" not in message
    assert samples.size == 0
    assert lid_spy == []


# The shared cases (docs/spec/cli-flag-contract.toml [language_resolution]
# .jsonl_language_id): each case's config is <model>.onnx.json of the fixture
# after config_patch (a null value removes the key), its JSONL line goes to
# this CLI with --config, and the exported multilingual pair (emb_lang of 2,
# as the fixture models) stands in for the fixture's single-graph model.
_LID_CASES_FILE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "onnx_io_kinds"
    / "jsonl_language_id_cases.json"
)
_LID_CASES = (
    json.loads(_LID_CASES_FILE.read_text(encoding="utf-8"))["cases"]
    if _LID_CASES_FILE.exists()
    else []
)


def _lid_case_config(case, tmp_path):
    fixture_config = _LID_CASES_FILE.parent / f"{case['model']}.onnx.json"
    config = json.loads(fixture_config.read_text(encoding="utf-8"))
    for key, value in case["config_patch"].items():
        if value is None:
            config.pop(key, None)
        else:
            config[key] = value
    path = tmp_path / f"{case['model']}.onnx.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return ["--config", str(path)]


@pytest.mark.skipif(not _LID_CASES, reason=f"no fixture at {_LID_CASES_FILE}")
@pytest.mark.parametrize("case", _LID_CASES, ids=[c["id"] for c in _LID_CASES])
def test_infer_streaming_cli_jsonl_language_id_case(
    exported, tmp_path, caplog, lid_spy, case
):
    """warn: one warning, lid gets expect.lid (0); pass: no warning, lid gets
    expect.lid; error: one line (the SystemExit message), no PCM, no
    inference. This CLI has no --quiet."""
    _, out_dir = exported("prosody16-multilingual")
    lid_spy.clear()  # the export checks its graphs with lid 0
    expect = case["expect"]
    with caplog.at_level("WARNING"):
        exc, samples = _run_infer_streaming_cli_capturing(
            out_dir,
            json.dumps(case["jsonl"]) + "\n",
            _lid_case_config(case, tmp_path),
        )
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    if expect["result"] == "error":
        assert exc is not None, f"{case['id']} was accepted"
        message = str(exc.code)
        assert exc.code != 0 and isinstance(exc.code, str), exc.code
        assert "\n" not in message
        assert message.startswith(expect["line_prefix"]), message
        if case["jsonl"].get("language_id") is not None:
            assert f"language_id {case['jsonl']['language_id']} " in message, message
        else:
            assert repr(case["jsonl"]["language"]) in message, message
        assert message.endswith("[JSONL line 1]"), message
        assert samples.size == 0
        assert lid_spy == []
        assert warnings == []
        return
    assert exc is None, exc
    assert samples.size > 0
    assert lid_spy == [[expect["lid"]]]
    if expect["result"] == "warn":
        assert len(warnings) == 1, warnings
        assert "has no language_id_map" in warnings[0]
    else:
        assert warnings == [], warnings


class _ProxySession:
    """A real session whose outputs are presented in another order, with an
    extra output first, renamed or cast (what another exporter could write)."""

    def __init__(self, session, *, reverse=False, extra=False, rename=None, cast=None):
        self._session = session
        self.feeds: list[dict] = []
        names = [o.name for o in session.get_outputs()]
        if reverse:
            names = names[::-1]
        if extra:
            names = ["aux", *names]
        self._rename = rename or {}
        self._cast = cast or {}
        self._names = [self._rename.get(n, n) for n in names]

    def get_inputs(self):
        return self._session.get_inputs()

    def get_outputs(self):
        from types import SimpleNamespace

        return [SimpleNamespace(name=n) for n in self._names]

    def __getattr__(self, name):
        return getattr(self._session, name)

    def run(self, output_names, feed, *args, **kwargs):
        self.feeds.append(dict(feed))
        real = dict(
            zip(
                [o.name for o in self._session.get_outputs()],
                self._session.run(None, feed),
                strict=True,
            )
        )
        back = {v: k for k, v in self._rename.items()}
        out = {}
        for n in self._names:
            if n == "aux":
                out[n] = np.full((1, 7), 3.0, dtype=np.float32)
                continue
            value = real[back.get(n, n)]
            if n in self._cast:
                value = value.astype(self._cast[n])
            out[n] = value
        return [out[n] for n in (output_names or self._names)]


def _patch_sessions(mp, encoder=None, decoder=None):
    """Wrap the sessions infer_onnx_streaming opens (by path)."""
    import onnxruntime

    real = onnxruntime.InferenceSession
    made = {}

    def make(path, *args, **kwargs):
        session = real(path, *args, **kwargs)
        which = "encoder" if str(path).endswith("encoder.onnx") else "decoder"
        wrap = encoder if which == "encoder" else decoder
        if wrap is not None:
            session = wrap(session)
        made[which] = session
        return session

    mp.setattr(onnxruntime, "InferenceSession", make)
    return made


@pytest.mark.parametrize(
    "name", ["prosody16-zero-shot-multilingual", "prosody0-single"]
)
def test_infer_streaming_cli_reads_the_outputs_by_name(exported, name):
    """Encoder outputs in reverse order and a decoder whose ``output`` is
    not first: ``z`` / ``y_mask`` / ``g`` and ``output`` are read by name,
    and the decoder gets only the inputs it declares."""
    _, out_dir = exported(name)
    feeds = _inputs(name, lid_value=1)
    _enc_out, audio = _run_streaming(out_dir, feeds)
    with pytest.MonkeyPatch.context() as mp:
        made = _patch_sessions(
            mp,
            encoder=lambda s: _ProxySession(s, reverse=True),
            decoder=lambda s: _ProxySession(s, extra=True),
        )
        samples = _run_infer_streaming_cli(out_dir, _jsonl_line(feeds))
        declared = {i.name for i in made["decoder"].get_inputs()}
        assert all(set(f) == declared for f in made["decoder"].feeds)
    np.testing.assert_array_equal(samples, _fixed_scale_int16(audio.squeeze()))


def test_infer_streaming_cli_encoder_feed_is_the_declared_inputs(exported):
    """The encoder gets exactly the inputs it declares, with the training-side
    rule (``build_conditioning_feed``): lid of the line, the zero embedding
    of the resolved width when the line has none."""
    name = "prosody16-zero-shot-multilingual"
    _, out_dir = exported(name)
    feeds = _inputs(name, lid_value=1)
    with pytest.MonkeyPatch.context() as mp:
        made = _patch_sessions(mp, encoder=_ProxySession)
        _run_infer_streaming_cli(
            out_dir,
            _jsonl_line(feeds, with_speaker=False),
            ["--chunk-size", "4", "--chunk-padding", "2"],
        )
        feed = made["encoder"].feeds[-1]
        declared = {i.name for i in made["encoder"].get_inputs()}
    assert set(feed) == declared
    assert feed["lid"].dtype == np.int64 and feed["lid"].tolist() == [1]
    assert feed["speaker_embedding"].dtype == np.float32
    assert feed["speaker_embedding"].shape == (1, 192)
    assert not feed["speaker_embedding"].any()


@pytest.mark.parametrize(
    ("proxy", "prefix"),
    [
        ({"cast": {"output": np.float16}}, "piper-plus: output: wrong-dtype"),
        ({"rename": {"output": "audio"}}, "piper-plus: output: missing"),
    ],
    ids=["fp16-output", "missing-output"],
)
def test_infer_streaming_cli_decoder_output_error(exported, proxy, prefix):
    """The decoder's audio follows [runtime_feed]: a non-float32 ``output``
    or none at all is one ``piper-plus: output:`` line and no PCM."""
    name = "prosody16-multilingual"
    _, out_dir = exported(name)
    with pytest.MonkeyPatch.context() as mp:
        _patch_sessions(mp, decoder=lambda s: _ProxySession(s, **proxy))
        exc, samples = _run_infer_streaming_cli_capturing(
            out_dir, _jsonl_line(_inputs(name))
        )
    assert exc is not None
    message = str(exc.code)
    assert message.startswith(prefix), message
    assert "\n" not in message
    assert samples.size == 0


def _fixed_scale_int16(audio):
    """float [-1, 1] -> int16 with one fixed scale (no per-utterance peak)."""
    return np.clip(audio * 32767.0, -32767.0, 32767.0).astype(np.int16)


@pytest.mark.parametrize("name", ["prosody16-single", "prosody16-multilingual"])
def test_infer_streaming_cli_chunks_keep_one_amplitude(exported, name):
    """Chunked output has the amplitude of the whole utterance decoded at once.

    Each chunk used to be peak-normalised on its own, so every chunk reached
    full scale and quiet parts of the utterance became as loud as loud ones.
    """
    _, out_dir = exported(name)
    feeds = _inputs(name, lid_value=1)
    _enc_out, whole = _run_streaming(out_dir, feeds)
    expected = _fixed_scale_int16(whole.squeeze()).astype(np.float64)

    samples = _run_infer_streaming_cli(
        out_dir,
        _jsonl_line(feeds),
        ["--chunk-size", "4", "--chunk-padding", "2"],
    ).astype(np.float64)

    assert samples.size == expected.size
    hop = 256
    for start in range(0, expected.size, 4 * hop):
        piece, ref = samples[start : start + 4 * hop], expected[start : start + 4 * hop]
        ref_rms = np.sqrt(np.mean(ref**2))
        if ref_rms < 50:  # too quiet to compare a level
            continue
        ratio = np.sqrt(np.mean(piece**2)) / ref_rms
        assert 0.8 < ratio < 1.25, f"chunk at sample {start}: level ratio {ratio:.2f}"


# ---------------------------------------------------------------------------
# --simplify, checkpoint loading, ONNX validation, --no-stochastic
# (both export CLIs, so the streaming export keeps export_onnx's behaviour)
# ---------------------------------------------------------------------------


def _run_streaming_export(ckpt, out_dir, *extra):
    from piper_train import export_onnx_streaming

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            sys,
            "argv",
            ["export_onnx_streaming", str(ckpt), str(out_dir), *extra],
        )
        export_onnx_streaming.main()


def _run_regular_export(ckpt, out_path, *extra):
    from piper_train import export_onnx

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            sys,
            "argv",
            ["export_onnx", str(ckpt), str(out_path), "--no-fp16", *extra],
        )
        export_onnx.main()


def _spy_simplify(monkeypatch, module):
    """Record every simplify_onnx_model result of ``module``."""
    results = []
    original = module.simplify_onnx_model

    def spy(*args, **kwargs):
        result = original(*args, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(module, "simplify_onnx_model", spy)
    return results


def test_streaming_simplify_simplifies_both_graphs(exported, tmp_path, monkeypatch):
    """--simplify really simplifies encoder and decoder (dynamic axes kept)."""
    pytest.importorskip("onnxsim", reason="onnxsim-prebuilt (train extra) required")
    from piper_train import export_onnx_streaming

    name = "prosody0-single"
    ckpt, plain_dir = exported(name)
    results = _spy_simplify(monkeypatch, export_onnx_streaming)
    out_dir = tmp_path / "simplified"
    _run_streaming_export(ckpt, out_dir, "--simplify")
    assert results == [True, True]

    for phonemes in (7, 21):
        feeds = _inputs(name, phonemes=phonemes)
        plain_enc, plain_audio = _run_streaming(plain_dir, feeds)
        simp_enc, simp_audio = _run_streaming(out_dir, feeds)
        assert int(simp_enc["y_mask"].sum()) == int(plain_enc["y_mask"].sum())
        np.testing.assert_allclose(simp_audio, plain_audio, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("cli", ["streaming", "regular"])
def test_simplify_failure_is_not_reported_as_success(
    exported, tmp_path, monkeypatch, cli
):
    """A requested --simplify that fails ends the CLI with a non-zero status."""
    from piper_train import export_onnx, export_onnx_streaming

    ckpt, _ = exported("prosody0-single")
    module = export_onnx_streaming if cli == "streaming" else export_onnx
    monkeypatch.setattr(module, "simplify_onnx_model", lambda *a, **k: False)
    with pytest.raises(SystemExit) as excinfo:
        if cli == "streaming":
            _run_streaming_export(ckpt, tmp_path / "out", "--simplify")
        else:
            _run_regular_export(ckpt, tmp_path / "model.onnx", "--simplify")
    assert excinfo.value.code not in (0, None)


def test_regular_simplify_simplifies(exported, tmp_path, monkeypatch):
    pytest.importorskip("onnxsim", reason="onnxsim-prebuilt (train extra) required")
    from piper_train import export_onnx

    name = "prosody0-single"
    ckpt, _ = exported(name)
    plain = tmp_path / "plain.onnx"
    _run_regular_export(ckpt, plain)
    results = _spy_simplify(monkeypatch, export_onnx)
    simplified = tmp_path / "simplified.onnx"
    _run_regular_export(ckpt, simplified, "--simplify")
    assert results == [True]

    feeds = _inputs(name, phonemes=21)
    (plain_audio,) = ort.InferenceSession(str(plain)).run(["output"], feeds)
    (simp_audio,) = ort.InferenceSession(str(simplified)).run(["output"], feeds)
    np.testing.assert_allclose(simp_audio, plain_audio, rtol=1e-3, atol=1e-4)


def test_regular_simplify_only(exported, tmp_path, monkeypatch):
    """--simplify-only simplifies an existing export, and fails loudly."""
    pytest.importorskip("onnxsim", reason="onnxsim-prebuilt (train extra) required")
    from piper_train import export_onnx

    ckpt, _ = exported("prosody0-single")
    model = tmp_path / "model.onnx"
    _run_regular_export(ckpt, model)
    results = _spy_simplify(monkeypatch, export_onnx)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            sys, "argv", ["export_onnx", "--simplify-only", str(model), "x", "y"]
        )
        export_onnx.main()
    assert results == [True]

    monkeypatch.setattr(export_onnx, "simplify_onnx_model", lambda *a, **k: False)
    with pytest.raises(SystemExit) as excinfo:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                sys, "argv", ["export_onnx", "--simplify-only", str(model), "x", "y"]
            )
            export_onnx.main()
    assert excinfo.value.code not in (0, None)


def _edited_checkpoint(src, dst, *, drop=None, add=None):
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    if drop is not None:
        del ckpt["state_dict"][drop]
    if add is not None:
        ckpt["state_dict"].update(add)
    torch.save(ckpt, dst)
    return dst


@pytest.mark.parametrize("cli", ["streaming", "regular"])
def test_checkpoint_extra_keys_are_ignored(exported, tmp_path, cli):
    """Keys the model no longer has (e.g. the removed emb_g) do not stop export."""
    ckpt, _ = exported("prosody16-single")
    edited = _edited_checkpoint(
        ckpt,
        tmp_path / "extra.ckpt",
        add={"model_g.emb_g.weight": torch.zeros(4, 8)},
    )
    if cli == "streaming":
        _run_streaming_export(edited, tmp_path / "out")
        assert (tmp_path / "out" / "decoder.onnx").exists()
    else:
        _run_regular_export(edited, tmp_path / "model.onnx")
        assert (tmp_path / "model.onnx").exists()


@pytest.mark.parametrize("cli", ["streaming", "regular"])
def test_checkpoint_missing_generator_key_fails(exported, tmp_path, cli):
    """A generator weight missing from the checkpoint is not left random."""
    ckpt, _ = exported("prosody16-single")
    state = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    key = next(k for k in state if k.startswith("model_g.enc_p."))
    edited = _edited_checkpoint(ckpt, tmp_path / "missing.ckpt", drop=key)
    with pytest.raises(SystemExit, match=key.replace(".", r"\.")):
        if cli == "streaming":
            _run_streaming_export(edited, tmp_path / "out")
        else:
            _run_regular_export(edited, tmp_path / "model.onnx")


def test_streaming_export_runs_the_onnx_checker(exported, tmp_path, monkeypatch):
    import onnx

    ckpt, _ = exported("prosody16-multilingual")
    checked = []
    original = onnx.checker.check_model

    def spy(model, *args, **kwargs):
        checked.append(tuple(i.name for i in model.graph.input))
        return original(model, *args, **kwargs)

    monkeypatch.setattr(onnx.checker, "check_model", spy)
    _run_streaming_export(ckpt, tmp_path / "out")
    assert ("input", "input_lengths", "scales", "lid", "prosody_features") in checked
    assert ("z", "y_mask", "g") in checked

    def broken(model, *args, **kwargs):
        raise onnx.checker.ValidationError("broken graph")

    monkeypatch.setattr(onnx.checker, "check_model", broken)
    with pytest.raises(onnx.checker.ValidationError):
        _run_streaming_export(ckpt, tmp_path / "out2")


def _noisy_runs(cli, out, feeds, runs=3):
    """Run one session several times with non-zero noise scales.

    One session: the random ops of an exported graph are seeded per session,
    so fresh sessions repeat the same draw and would hide the noise.
    """
    feeds = dict(feeds)
    feeds["scales"] = np.array([0.667, 1.0, 0.8], dtype=np.float32)
    if cli == "streaming":
        session, output = ort.InferenceSession(str(out / "encoder.onnx")), "z"
    else:
        session, output = ort.InferenceSession(str(out)), "output"
    return [session.run([output], feeds)[0] for _ in range(runs)]


@pytest.mark.parametrize("cli", ["streaming", "regular"])
@pytest.mark.parametrize("stochastic", [True, False], ids=["default", "no-stochastic"])
def test_no_stochastic_is_deterministic(exported, tmp_path, cli, stochastic):
    """--no-stochastic: same output for the same input whatever the scales.

    Default (stochastic): noise_scale / noise_scale_w sample noise, so runs
    differ. --no-stochastic drops the noise of both the prior (z_p = m_p) and
    the stochastic duration predictor.
    """
    name = "prosody16-single"
    ckpt, _ = exported(name)
    extra = () if stochastic else ("--no-stochastic",)
    if cli == "streaming":
        out = tmp_path / "out"
        _run_streaming_export(ckpt, out, *extra)
    else:
        out = tmp_path / "model.onnx"
        _run_regular_export(ckpt, out, *extra)

    outputs = _noisy_runs(cli, out, _inputs(name))
    same = all(
        o.shape == outputs[0].shape and np.array_equal(o, outputs[0]) for o in outputs
    )
    assert same is (not stochastic)
