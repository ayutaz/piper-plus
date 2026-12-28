"""Band-split multi-resolution discriminator, opt-in (Issue #1446).

``--band-split-mrd`` adds a DAC-style band-split MRD
(``vits/band_split_discriminator.py``) next to the MPD. Each STFT resolution
splits the spectrogram into frequency bands and gives every band its own conv
stack, so the quiet bands above 2.8 kHz get adversarial pressure of their own.

Contract pinned here:

* Off (the default): nothing changes. No new module, state_dict key, logged
  loss or optimizer parameter; the discriminator optimizer holds exactly
  ``model_d``'s parameters in one group, and the band-split class is never
  built or called.
* On: the G and D losses are finite; G gets a gradient through the new term
  and D's band stacks get one from the D loss; the D optimizer (and the D
  gradient clip) owns the new parameters; a checkpoint round trip restores
  them and their AdamW moments; EMA still tracks only the decoder; the PQMF
  and STFT-window buffers never change; the exported ONNX graph is the same
  as without it.
* CLI: ``--band-split-mrd`` / ``--c-band-split-mrd`` reach ``VitsModel``, and
  resuming a run trained with it keeps it on.
"""

from __future__ import annotations

import io
import itertools
import sys
from pathlib import Path

import pytest


torch = pytest.importorskip("torch", reason="torch required")
pytest.importorskip("pytorch_lightning", reason="pytorch_lightning required")

from piper_train.vits.band_split_discriminator import (  # noqa: E402
    DEFAULT_BAND_FRACTIONS,
    BandSplitDiscriminatorR,
    BandSplitSpectrogramDiscriminator,
    band_bin_ranges,
)


pytestmark = [pytest.mark.unit, pytest.mark.training]

N_SYMBOLS = 60
_BASE_ARGS = ["--dataset-dir", "/tmp/test", "--batch-size", "4"]

# Top-level state_dict prefixes VitsModel had before #1446 (single speaker,
# WavLM off). A new top-level module would show up as a new prefix.
_KNOWN_PREFIXES = ("model_g.", "model_d.", "pqmf.", "sub_stft_loss.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_vits(**overrides):
    try:
        from piper_train.vits.lightning import VitsModel
    except ImportError as e:  # pragma: no cover - train extra missing
        pytest.skip(f"Training dependencies not available: {e}")

    torch.manual_seed(0)
    kwargs = {
        "num_symbols": N_SYMBOLS,
        "num_speakers": 1,
        "num_languages": 2,
        "dataset": None,
        "batch_size": 2,
        "learning_rate": 1e-3,
        "use_wavlm_discriminator": False,
        "use_sdp": False,
        "hidden_channels": 32,
        "inter_channels": 32,
        "filter_channels": 64,
        "n_layers": 1,
        "upsample_rates": (4, 4),
        "upsample_kernel_sizes": (16, 16),
        "upsample_initial_channel": 64,
    }
    kwargs.update(overrides)
    model = VitsModel(**kwargs)
    model.train()
    model.logged = {}

    def _log(key, value, *_a, **_k):
        model.logged[key] = value

    model._log_with_batch_info = _log  # no Trainer attached
    return model


def _batch():
    from piper_train.vits.dataset import Batch

    gen = torch.Generator().manual_seed(1)
    n, t, frames, hop = 2, 9, 48, 256
    return Batch(
        phoneme_ids=torch.randint(1, N_SYMBOLS, (n, t), generator=gen),
        phoneme_lengths=torch.tensor([t, 6]),
        spectrograms=torch.randn(n, 513, frames, generator=gen).abs(),
        spectrogram_lengths=torch.tensor([frames, 40]),
        audios=torch.randn(n, 1, frames * hop, generator=gen) * 0.1,
        audio_lengths=torch.tensor([frames * hop, 40 * hop]),
        language_ids=torch.tensor([0, 0]),
        prosody_features=torch.randint(-3, 10, (n, t, 3), generator=gen),
        speaker_embeddings=None,
    )


def _g_loss(model, seed: int = 5):
    torch.manual_seed(seed)
    return model.training_step_g(_batch())


def _train_steps(model, opt_g, opt_d, steps: int = 2):
    """G then D, as ``VitsModel.training_step`` orders them."""
    losses = []
    for step in range(steps):
        loss_g = _g_loss(model, seed=10 + step)
        opt_g.zero_grad()
        loss_g.backward()
        opt_g.step()
        opt_d.zero_grad()
        loss_d = model.training_step_d(_batch())
        loss_d.backward()
        opt_d.step()
        losses.append((loss_g.detach(), loss_d.detach()))
    return losses


def _bmrd_params(model) -> list:
    return list(model.model_d_bmrd.parameters())


# ---------------------------------------------------------------------------
# The discriminator module
# ---------------------------------------------------------------------------


def test_band_ranges_tile_the_bins_without_overlap():
    for n_fft in (512, 1024, 2048):
        n_bins = n_fft // 2 + 1
        ranges = band_bin_ranges(n_bins)
        assert len(ranges) == len(DEFAULT_BAND_FRACTIONS) - 1
        assert ranges[0][0] == 0
        assert ranges[-1][1] == n_bins
        for (_, stop), (start, _) in itertools.pairwise(ranges):
            assert stop == start
        assert all(stop > start for start, stop in ranges)


def test_discriminator_output_layout():
    disc = BandSplitSpectrogramDiscriminator(fft_sizes=(1024, 512))
    y = torch.randn(2, 1, 8192)
    y_hat = torch.randn(2, 1, 8192)
    y_d_rs, y_d_gs, fmap_rs, fmap_gs = disc(y, y_hat)
    assert len(y_d_rs) == len(y_d_gs) == len(fmap_rs) == len(fmap_gs) == 2
    n_bands = len(DEFAULT_BAND_FRACTIONS) - 1
    for score_r, score_g, fmap_r, fmap_g in zip(
        y_d_rs, y_d_gs, fmap_rs, fmap_gs, strict=True
    ):
        assert score_r.shape == score_g.shape
        assert score_r.shape[0] == 2
        assert len(fmap_r) == len(fmap_g) == n_bands * 5 + 1
        assert torch.isfinite(score_r).all() and torch.isfinite(score_g).all()


def test_real_and_fake_are_scored_independently():
    """The batch is concatenated for speed; each half must stay its own."""
    disc = BandSplitSpectrogramDiscriminator(fft_sizes=(512,))
    y = torch.randn(2, 1, 4096)
    y_hat = torch.randn(2, 1, 4096)
    r1, g1, _, _ = disc(y, y_hat)
    r2, g2, _, _ = disc(y, torch.randn(2, 1, 4096))
    torch.testing.assert_close(r1[0], r2[0])
    assert not torch.equal(g1[0], g2[0])


def test_window_is_a_non_persistent_buffer():
    """Nothing but conv weights is learnable or saved; the STFT is fixed."""
    disc = BandSplitDiscriminatorR(512)
    assert "window" not in disc.state_dict()
    assert not any("window" in n for n, _ in disc.named_parameters())
    assert all(
        n.startswith(("band_convs.", "conv_post.")) for n, _ in disc.named_parameters()
    )


# ---------------------------------------------------------------------------
# Off (default): training is exactly what it was
# ---------------------------------------------------------------------------


def test_off_by_default():
    model = _make_vits()
    assert model.hparams.use_band_split_mrd is False
    assert model.model_d_bmrd is None


def test_off_adds_no_state_dict_key():
    model = _make_vits()
    keys = list(model.state_dict().keys())
    assert all(k.startswith(_KNOWN_PREFIXES) for k in keys), [
        k for k in keys if not k.startswith(_KNOWN_PREFIXES)
    ]
    assert not any("bmrd" in k for k in keys)


def test_off_keeps_the_discriminator_optimizer():
    model = _make_vits()
    (opt_g, opt_d), _ = model.configure_optimizers()
    assert len(opt_d.param_groups) == 1
    d_params = opt_d.param_groups[0]["params"]
    expected = list(model.model_d.parameters())
    assert len(d_params) == len(expected)
    assert all(a is b for a, b in zip(d_params, expected, strict=True))
    assert len(opt_g.param_groups) == 1
    g_expected = [p for p in model.model_g.parameters() if p.requires_grad]
    assert all(
        a is b for a, b in zip(opt_g.param_groups[0]["params"], g_expected, strict=True)
    )


def test_off_never_builds_or_runs_the_band_split_discriminator(monkeypatch):
    from piper_train.vits import band_split_discriminator as bsd

    def _boom(*_a, **_k):
        raise AssertionError("band-split MRD must not run when disabled")

    monkeypatch.setattr(bsd.BandSplitSpectrogramDiscriminator, "__init__", _boom)
    monkeypatch.setattr(bsd.BandSplitSpectrogramDiscriminator, "forward", _boom)
    model = _make_vits(c_band_split_mrd=3.0)  # the coefficient alone is inert
    loss_g = _g_loss(model)
    loss_d = model.training_step_d(_batch())
    assert torch.isfinite(loss_g) and torch.isfinite(loss_d)
    assert not any("bmrd" in k for k in model.logged)


def test_enabled_term_is_purely_additive():
    """With the coefficient at 0 the G and D losses equal the disabled ones.

    The band-split discriminator is built after every existing module, so the
    other weights start from the same random numbers in both models.
    """
    off = _make_vits()
    on = _make_vits(use_band_split_mrd=True, c_band_split_mrd=0.0)
    for name, tensor in off.state_dict().items():
        torch.testing.assert_close(on.state_dict()[name], tensor, rtol=0, atol=0)

    loss_off = _g_loss(off)
    loss_on = _g_loss(on)
    assert torch.equal(loss_off.detach(), loss_on.detach())
    assert torch.equal(
        off.training_step_d(_batch()).detach(), on.training_step_d(_batch()).detach()
    )


# ---------------------------------------------------------------------------
# On
# ---------------------------------------------------------------------------


def test_on_builds_the_discriminator_with_the_research_resolutions():
    model = _make_vits(use_band_split_mrd=True)
    assert isinstance(model.model_d_bmrd, BandSplitSpectrogramDiscriminator)
    assert [d.n_fft for d in model.model_d_bmrd.discriminators] == [2048, 1024, 512]
    assert model.hparams.c_band_split_mrd == 1.0


def test_on_losses_are_finite_and_logged():
    model = _make_vits(use_band_split_mrd=True)
    loss_g = _g_loss(model)
    loss_d = model.training_step_d(_batch())
    assert torch.isfinite(loss_g) and torch.isfinite(loss_d)
    for key in ("loss_gen_bmrd", "loss_fm_bmrd", "loss_disc_bmrd"):
        assert key in model.logged
        assert torch.isfinite(torch.as_tensor(model.logged[key]))


def test_on_generator_gets_a_gradient_through_the_band_split_term():
    def dec_grads(coef: float) -> list:
        model = _make_vits(use_band_split_mrd=True, c_band_split_mrd=coef)
        model.zero_grad(set_to_none=True)
        _g_loss(model).backward()
        grads = [p.grad.clone() for p in model.model_g.dec.parameters()]
        assert all(torch.isfinite(g).all() for g in grads)
        return grads

    with_term = dec_grads(1.0)
    without_term = dec_grads(0.0)
    assert any(
        not torch.allclose(a, b) for a, b in zip(with_term, without_term, strict=True)
    )


def test_on_discriminator_loss_trains_only_the_discriminators():
    model = _make_vits(use_band_split_mrd=True)
    _g_loss(model)
    model.zero_grad(set_to_none=True)
    model.training_step_d(_batch()).backward()
    for p in _bmrd_params(model):
        assert p.grad is not None and torch.isfinite(p.grad).all()
    assert any(p.grad.abs().sum() > 0 for p in _bmrd_params(model))
    assert all(p.grad is None for p in model.model_g.parameters())


def test_on_optimizers_and_clip_own_the_new_parameters():
    model = _make_vits(use_band_split_mrd=True)
    (opt_g, opt_d), _ = model.configure_optimizers()
    assert len(opt_d.param_groups) == 1
    d_params = opt_d.param_groups[0]["params"]
    expected = list(model.model_d.parameters()) + _bmrd_params(model)
    # The existing parameters keep their positions (optimizer-state indices).
    assert all(a is b for a, b in zip(d_params, expected, strict=True))
    g_ids = {id(p) for p in opt_g.param_groups[0]["params"]}
    assert not any(id(p) in g_ids for p in _bmrd_params(model))

    model.optimizers = lambda use_pl_optimizer=True: (opt_g, opt_d)
    clipped = {id(p) for p in model._grad_clip_parameters(opt_d)}
    assert {id(p) for p in expected} == clipped


def test_on_smoke_a_few_steps_on_cpu():
    model = _make_vits(use_band_split_mrd=True)
    (opt_g, opt_d), _ = model.configure_optimizers()
    before = [p.detach().clone() for p in _bmrd_params(model)]
    for loss_g, loss_d in _train_steps(model, opt_g, opt_d, steps=3):
        assert torch.isfinite(loss_g) and torch.isfinite(loss_d)
    after = _bmrd_params(model)
    assert any(not torch.equal(a, b) for a, b in zip(before, after, strict=True))


def test_on_filters_are_never_updated():
    model = _make_vits(use_band_split_mrd=True)
    assert model.model_g.dec.pqmf is model.pqmf
    fixed = {
        **{f"pqmf.{n}": b for n, b in model.pqmf.named_buffers()},
        **{f"bmrd.{n}": b for n, b in model.model_d_bmrd.named_buffers()},
    }
    assert any(n.startswith("pqmf.") for n in fixed)
    assert any(n.endswith("window") for n in fixed)
    snapshot = {n: b.clone() for n, b in fixed.items()}

    (opt_g, opt_d), _ = model.configure_optimizers()
    opt_ids = {
        id(p) for opt in (opt_g, opt_d) for g in opt.param_groups for p in g["params"]
    }
    assert not any(id(b) in opt_ids for b in fixed.values())
    _train_steps(model, opt_g, opt_d, steps=2)
    for name, buf in fixed.items():
        assert torch.equal(buf, snapshot[name]), name


def test_on_resume_restores_weights_and_optimizer_state():
    model = _make_vits(use_band_split_mrd=True)
    (opt_g, opt_d), _ = model.configure_optimizers()
    _train_steps(model, opt_g, opt_d, steps=2)

    buf = io.BytesIO()
    torch.save(
        {
            "state_dict": model.state_dict(),
            "optimizer_states": [opt_g.state_dict(), opt_d.state_dict()],
            "hyper_parameters": dict(model.hparams),
        },
        buf,
    )
    buf.seek(0)
    ckpt = torch.load(buf, weights_only=False)
    assert any(k.startswith("model_d_bmrd.") for k in ckpt["state_dict"])

    resumed = _make_vits(use_band_split_mrd=True)
    resumed.on_load_checkpoint(ckpt)  # Lightning runs this before loading
    resumed.load_state_dict(ckpt["state_dict"], strict=True)
    (new_g, new_d), _ = resumed.configure_optimizers()
    new_g.load_state_dict(ckpt["optimizer_states"][0])
    new_d.load_state_dict(ckpt["optimizer_states"][1])

    for a, b in zip(_bmrd_params(model), _bmrd_params(resumed), strict=True):
        assert torch.equal(a, b)
    n_mpd = len(list(model.model_d.parameters()))
    state = new_d.state_dict()["state"]
    old_state = opt_d.state_dict()["state"]
    for i in range(n_mpd, n_mpd + len(_bmrd_params(model))):
        assert float(state[i]["step"]) == 2.0
        assert torch.equal(state[i]["exp_avg"], old_state[i]["exp_avg"])

    # And training continues from there.
    for loss_g, loss_d in _train_steps(resumed, new_g, new_d, steps=1):
        assert torch.isfinite(loss_g) and torch.isfinite(loss_d)
    assert float(new_d.state_dict()["state"][n_mpd]["step"]) == 3.0


def test_on_ema_tracks_only_the_generator():
    from piper_train.vits.ema import EMACallback

    class _Trainer:
        global_step = 0

    model = _make_vits(use_band_split_mrd=True)
    callback = EMACallback(decay=0.5)
    callback.on_fit_start(_Trainer(), model)
    shadow = callback.ema_generator.shadow_params
    assert set(shadow) == {n for n, _ in model.model_g.dec.named_parameters()}

    (opt_g, opt_d), _ = model.configure_optimizers()
    _train_steps(model, opt_g, opt_d, steps=1)
    callback.on_train_batch_end(_Trainer(), model, None, None, 0)
    bmrd_before = [p.detach().clone() for p in _bmrd_params(model)]
    callback.on_validation_epoch_start(_Trainer(), model)
    callback.on_validation_epoch_end(_Trainer(), model)
    for a, b in zip(bmrd_before, _bmrd_params(model), strict=True):
        assert torch.equal(a, b)

    ckpt: dict = {}
    callback.on_save_checkpoint(_Trainer(), model, ckpt)
    assert ckpt["ema_discriminator_state"] is None
    assert not any("bmrd" in k for k in ckpt["ema_generator_state"]["shadow_params"])


# ---------------------------------------------------------------------------
# ONNX export: the discriminator is training-only
# ---------------------------------------------------------------------------


def _export(tmp_path: Path, model, *extra: str):
    onnx = pytest.importorskip("onnx")
    import pytorch_lightning as pl

    from piper_train import export_onnx

    tmp_path.mkdir(parents=True, exist_ok=True)
    checkpoint = tmp_path / "model.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": pl.__version__,
        },
        checkpoint,
    )
    output = tmp_path / "model.onnx"
    argv = sys.argv
    sys.argv = ["export_onnx", str(checkpoint), str(output), *extra]
    try:
        export_onnx.main()
    finally:
        sys.argv = argv
    return onnx.load(str(output))


@pytest.mark.parametrize(
    "extra", [(), ("--no-fp16", "--no-stochastic")], ids=["default", "fp32-det"]
)
def test_export_graph_is_unchanged(tmp_path, extra):
    off = _export(tmp_path / "off", _make_vits(), *extra)
    on = _export(tmp_path / "on", _make_vits(use_band_split_mrd=True), *extra)

    def _io(graph):
        return [(v.name, v.type.SerializeToString()) for v in graph]

    assert _io(on.graph.input) == _io(off.graph.input)
    assert _io(on.graph.output) == _io(off.graph.output)
    assert [n.op_type for n in on.graph.node] == [n.op_type for n in off.graph.node]
    assert sorted(i.name for i in on.graph.initializer) == sorted(
        i.name for i in off.graph.initializer
    )
    assert not any("bmrd" in i.name for i in on.graph.initializer)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_defaults_leave_it_off():
    from piper_train.__main__ import apply_transfer_defaults, create_parser

    args = create_parser().parse_args(_BASE_ARGS)
    apply_transfer_defaults(args, num_speakers=1, num_languages=1)
    assert args.use_band_split_mrd is False
    assert args.c_band_split_mrd == 1.0


def test_cli_flags_reach_the_model():
    from piper_train.__main__ import apply_transfer_defaults, create_parser

    args = create_parser().parse_args(
        [*_BASE_ARGS, "--band-split-mrd", "--c-band-split-mrd", "0.5"]
    )
    apply_transfer_defaults(args, num_speakers=1, num_languages=1)
    assert args.use_band_split_mrd is True
    assert args.c_band_split_mrd == 0.5
    model = _make_vits(
        use_band_split_mrd=args.use_band_split_mrd,
        c_band_split_mrd=args.c_band_split_mrd,
    )
    assert model.model_d_bmrd is not None
    assert model.hparams.c_band_split_mrd == 0.5


@pytest.mark.parametrize("bad", ["-1", "nan", "inf"])
def test_cli_rejects_a_bad_coefficient(bad):
    from piper_train.__main__ import create_parser

    with pytest.raises(SystemExit):
        create_parser().parse_args([*_BASE_ARGS, "--c-band-split-mrd", bad])


def _saved_checkpoint(tmp_path: Path, hparams: dict) -> Path:
    path = tmp_path / "last.ckpt"
    torch.save({"hyper_parameters": hparams, "state_dict": {}}, path)
    return path


def test_resume_keeps_the_band_split_mrd_on(tmp_path):
    """A run trained with it resumes with it, so its D state loads strictly."""
    from piper_train.__main__ import apply_transfer_defaults, create_parser

    ckpt = _saved_checkpoint(
        tmp_path, {"use_band_split_mrd": True, "c_band_split_mrd": 0.25}
    )
    args = create_parser().parse_args(
        [*_BASE_ARGS, "--resume_from_checkpoint", str(ckpt)]
    )
    apply_transfer_defaults(args, num_speakers=1, num_languages=1)
    assert args.use_band_split_mrd is True
    assert args.c_band_split_mrd == 0.25


def test_resume_explicit_coefficient_wins(tmp_path):
    from piper_train.__main__ import apply_transfer_defaults, create_parser

    ckpt = _saved_checkpoint(
        tmp_path, {"use_band_split_mrd": True, "c_band_split_mrd": 0.25}
    )
    args = create_parser().parse_args(
        [
            *_BASE_ARGS,
            "--resume_from_checkpoint",
            str(ckpt),
            "--c-band-split-mrd",
            "2.0",
        ]
    )
    apply_transfer_defaults(args, num_speakers=1, num_languages=1)
    assert args.use_band_split_mrd is True
    assert args.c_band_split_mrd == 2.0


def test_resume_of_a_run_without_it_stays_off(tmp_path):
    from piper_train.__main__ import apply_transfer_defaults, create_parser

    ckpt = _saved_checkpoint(tmp_path, {"freeze_dp": False})
    args = create_parser().parse_args(
        [*_BASE_ARGS, "--resume_from_checkpoint", str(ckpt)]
    )
    apply_transfer_defaults(args, num_speakers=1, num_languages=1)
    assert args.use_band_split_mrd is False
    assert args.c_band_split_mrd == 1.0
