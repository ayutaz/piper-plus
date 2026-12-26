"""Gradient clipping under ``--precision 16-mixed`` acts on unscaled gradients.

VitsModel uses manual optimization. ``training_step`` used to call
``clip_grad_norm_`` right after ``manual_backward`` and before ``opt.step()``.
With ``16-mixed`` the GradScaler multiplies the loss by its scale before
backward, and Lightning unscales the gradients only inside ``opt.step()``
(``MixedPrecision.optimizer_step`` -> ``scaler.unscale_``). The clip therefore
measured ``scale * |g|`` (65536x by default), always fired, and shrank the
update by the scale. For a fused optimizer (``AdamW(fused=True)``, the GPU
default) Lightning does not unscale at all and leaves it to the optimizer
kernel, so the clip saw scaled gradients there too.

These tests run a real ``pl.Trainer`` on CPU with a CPU GradScaler. The host
module reuses VitsModel's ``training_step`` and clipping hook with tiny
elementwise generator / discriminator / WavLM parameters, so autocast does not
change any value: the scale is a power of two, unscaling is exact, and the
correct result is bit-identical to an fp32 run that clips the true gradients.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")
pl = pytest.importorskip("pytorch_lightning")

from pytorch_lightning.plugins.precision import MixedPrecision  # noqa: E402

from piper_train.vits.lightning import VitsModel  # noqa: E402


pytestmark = [pytest.mark.unit, pytest.mark.training]

MAX_NORM = 1.0
# Per-element loss weights: |grad| = |K_*| = 30+ >> MAX_NORM, so the clip fires
# on true (unscaled) gradients too.
K_G = torch.tensor([30.0, -40.0, 12.0, 5.0])
K_D = torch.tensor([-8.0, 20.0, 3.0])
K_W = torch.tensor([25.0, -6.0])


class _Vec(torch.nn.Module):
    def __init__(self, init: torch.Tensor):
        super().__init__()
        self.w = torch.nn.Parameter(init.clone())


def _initial():
    return (
        torch.linspace(0.5, 1.5, K_G.numel()),
        torch.linspace(-1.0, 1.0, K_D.numel()),
        torch.linspace(0.2, 0.9, K_W.numel()),
    )


class _Host(VitsModel):
    """VitsModel's training loop over three tiny parameter vectors."""

    def __init__(
        self,
        *,
        optimizer: str,
        fused: bool,
        k_g=K_G,
        grad_clip=MAX_NORM,
        d_update_interval: int = 1,
        wavlm: bool = True,
        batches: int = 1,
    ):
        pl.LightningModule.__init__(self)
        self.automatic_optimization = False
        self.save_hyperparameters(
            {"grad_clip": grad_clip, "d_update_interval": d_update_interval}
        )
        g0, d0, w0 = _initial()
        self.model_g = _Vec(g0)
        self.model_d = _Vec(d0)
        self.model_d_wavlm = _Vec(w0) if wavlm else None
        self._optimizer_name = optimizer
        self._fused = fused
        self._k_g = k_g
        self._batches = batches

    def training_step_g(self, batch):
        self._y = torch.zeros(1, 1, 4)
        self._y_hat = torch.zeros(1, 1, 4)
        return (self.model_g.w * self._k_g).sum()

    def training_step_d(self, batch):
        loss = (self.model_d.w * K_D).sum()
        if self.model_d_wavlm is not None:
            loss = loss + (self.model_d_wavlm.w * K_W).sum()
        return loss

    def configure_optimizers(self):
        d_params = list(self.model_d.parameters())
        if self.model_d_wavlm is not None:
            d_params += list(self.model_d_wavlm.parameters())
        return _make_optimizers(
            self._optimizer_name, self._fused, list(self.model_g.parameters()), d_params
        )

    def on_train_epoch_end(self):
        pass  # no LR schedulers in this host

    def train_dataloader(self):
        data = torch.utils.data.TensorDataset(torch.zeros(self._batches, 1))
        return torch.utils.data.DataLoader(data, batch_size=1, collate_fn=_batch)


def _batch(_items):
    """The Batch fields training_step reads for its logs."""
    return SimpleNamespace(
        phoneme_ids=torch.zeros(1, 4, dtype=torch.long),
        phoneme_lengths=torch.tensor([4]),
        audio_lengths=torch.tensor([64]),
        spectrogram_lengths=torch.tensor([8]),
    )


def _make_optimizers(name, fused, g_params, d_params):
    if name == "adamw":
        return [
            torch.optim.AdamW(g_params, lr=0.1, eps=1e-9, fused=fused),
            torch.optim.AdamW(d_params, lr=0.1, eps=1e-9, fused=fused),
        ]
    return [
        torch.optim.SGD(g_params, lr=1.0, fused=fused),
        torch.optim.SGD(d_params, lr=1.0, fused=fused),
    ]


def _fit(host, tmp_path, *, precision="32-true", scale=None):
    # CPU has no fp16 AMP through Trainer(precision="16-mixed") (Lightning
    # switches it to bf16-mixed), so the 16-mixed plugin is passed directly
    # with a CPU GradScaler. It is the same MixedPrecision class the GPU uses.
    kwargs = {}
    if scale is not None:
        scaler = torch.amp.GradScaler("cpu", init_scale=scale)
        kwargs["plugins"] = [MixedPrecision("16-mixed", "cpu", scaler=scaler)]
    else:
        kwargs["precision"] = precision
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        limit_train_batches=host._batches,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
        **kwargs,
    )
    trainer.fit(host)
    return trainer


def _params(host):
    return (
        host.model_g.w.detach().clone(),
        host.model_d.w.detach().clone(),
        (host.model_d_wavlm.w if host.model_d_wavlm is not None else torch.empty(0))
        .detach()
        .clone(),
    )


def _reference(
    optimizer, fused, k_g=K_G, *, d_update_interval=1, batches=1, wavlm=True
):
    """The fp32 algorithm: backward, clip the true gradients, step (G then D)."""
    g0, d0, w0 = _initial()
    g = torch.nn.Parameter(g0.clone())
    d = torch.nn.Parameter(d0.clone())
    w = torch.nn.Parameter(w0.clone())
    d_params = [d, w] if wavlm else [d]
    opt_g, opt_d = _make_optimizers(optimizer, fused, [g], d_params)
    for batch_idx in range(batches):
        if batch_idx % d_update_interval == 0:
            opt_g.zero_grad()
            (g * k_g).sum().backward()
            torch.nn.utils.clip_grad_norm_([g], MAX_NORM)
            opt_g.step()
        opt_d.zero_grad()
        loss_d = (d * K_D).sum()
        if wavlm:
            loss_d = loss_d + (w * K_W).sum()
        loss_d.backward()
        torch.nn.utils.clip_grad_norm_(d_params, MAX_NORM)
        opt_d.step()
    return g.detach(), d.detach(), w.detach()


_OPTIMIZERS = [
    pytest.param("adamw", False, id="adamw"),
    pytest.param("adamw", True, id="adamw-fused"),
    pytest.param("sgd", False, id="sgd"),
    pytest.param("sgd", True, id="sgd-fused"),
]


@pytest.mark.parametrize(("optimizer", "fused"), _OPTIMIZERS)
@pytest.mark.parametrize("scale", [2.0**4, 2.0**16])
def test_16_mixed_clips_unscaled_gradients(tmp_path, optimizer, fused, scale):
    """G, D and WavLM updates under 16-mixed equal the fp32 clip of true grads."""
    host = _Host(optimizer=optimizer, fused=fused)
    _fit(host, tmp_path, scale=scale)
    got = _params(host)
    want = _reference(optimizer, fused)
    for name, g, w in zip(
        ("generator", "discriminator", "wavlm"), got, want, strict=True
    ):
        assert torch.equal(g, w), f"{name}: {g.tolist()} != {w.tolist()}"


@pytest.mark.parametrize("fused", [False, True], ids=["sgd", "sgd-fused"])
def test_16_mixed_update_norm_is_max_norm(tmp_path, fused):
    """With SGD(lr=1) the update is the clipped gradient: its norm is max_norm.

    Clipping the scaled gradient shrank it to max_norm / scale instead.
    """
    host = _Host(optimizer="sgd", fused=fused)
    _fit(host, tmp_path, scale=2.0**16)
    g1, d1, w1 = _params(host)
    g0, d0, w0 = _initial()
    g_norm = torch.linalg.vector_norm(g1 - g0).item()
    d_norm = torch.linalg.vector_norm(torch.cat([d1 - d0, w1 - w0])).item()
    assert g_norm == pytest.approx(MAX_NORM, rel=1e-5)
    assert d_norm == pytest.approx(MAX_NORM, rel=1e-5)


@pytest.mark.parametrize(("optimizer", "fused"), _OPTIMIZERS)
@pytest.mark.parametrize("precision", ["32-true", "bf16-mixed"])
def test_no_scaler_precisions_match_fp32_algorithm(
    tmp_path, optimizer, fused, precision
):
    """32-true / bf16-mixed (no GradScaler) stay bit-identical to the old order."""
    host = _Host(optimizer=optimizer, fused=fused)
    _fit(host, tmp_path, precision=precision)
    got = _params(host)
    want = _reference(optimizer, fused)
    for name, g, w in zip(
        ("generator", "discriminator", "wavlm"), got, want, strict=True
    ):
        assert torch.equal(g, w), f"{name}: {g.tolist()} != {w.tolist()}"


@pytest.mark.parametrize("fused", [False, True], ids=["adamw", "adamw-fused"])
def test_16_mixed_overflow_skips_generator_step(tmp_path, fused):
    """Scaled G gradients overflow: the G step is skipped, D still updates."""
    k_g = torch.tensor([1e36, 1.0, 1.0, 1.0])  # finite unscaled, inf once scaled
    host = _Host(optimizer="adamw", fused=fused, k_g=k_g)
    trainer = _fit(host, tmp_path, scale=2.0**16)
    g1, d1, w1 = _params(host)
    g0, _, _ = _initial()
    _, want_d, want_w = _reference("adamw", fused)
    assert torch.equal(g1, g0)
    assert torch.equal(d1, want_d)
    assert torch.equal(w1, want_w)
    # The skipped step halves the scale; the D step that follows does not.
    assert trainer.precision_plugin.scaler.get_scale() == 2.0**15


def test_grad_clip_none_leaves_fused_unscaling_to_the_optimizer(tmp_path):
    """Without --gradient-clip-val nothing is clipped or unscaled early."""
    host = _Host(optimizer="sgd", fused=True, grad_clip=None)
    _fit(host, tmp_path, scale=2.0**16)
    g1, d1, w1 = _params(host)
    g0, d0, w0 = _initial()
    assert torch.equal(g1, g0 - K_G)
    assert torch.equal(d1, d0 - K_D)
    assert torch.equal(w1, w0 - K_W)


@pytest.mark.parametrize("fused", [False, True], ids=["adamw", "adamw-fused"])
def test_16_mixed_d_only_batches_and_no_wavlm(tmp_path, fused):
    """--d-update-interval 2 (a D-only batch) and no WavLM discriminator."""
    host = _Host(
        optimizer="adamw", fused=fused, d_update_interval=2, wavlm=False, batches=3
    )
    _fit(host, tmp_path, scale=2.0**16)
    got_g, got_d, _ = _params(host)
    want_g, want_d, _ = _reference(
        "adamw", fused, d_update_interval=2, batches=3, wavlm=False
    )
    assert torch.equal(got_g, want_g)
    assert torch.equal(got_d, want_d)


def test_unknown_optimizer_is_not_clipped_and_warns_once(caplog):
    """An optimizer that is neither G nor D is left alone, with one warning."""
    host = _Host(optimizer="sgd", fused=False)
    opt_g, opt_d = host.configure_optimizers()
    other = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=1.0)
    host.optimizers = lambda use_pl_optimizer=True: [opt_g, opt_d]
    with caplog.at_level("WARNING", logger="vits.lightning"):
        assert host._grad_clip_parameters(other) is None
        assert host._grad_clip_parameters(other) is None
    assert host._grad_clip_parameters(opt_g) == [host.model_g.w]
    assert host._grad_clip_parameters(opt_d) == [host.model_d.w, host.model_d_wavlm.w]
    warnings = [r for r in caplog.records if "gradient clipping" in r.getMessage()]
    assert len(warnings) == 1
