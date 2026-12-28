"""Tests for PQMF (Pseudo Quadrature Mirror Filterbank).

Verifies analysis/synthesis round-trip reconstruction, output shapes,
buffer registration, and batch processing of piper_train.vits.mb_istft.PQMF.
"""

import pytest


torch = pytest.importorskip("torch", reason="torch required")


def _roundtrip_snr_db(pqmf, x: "torch.Tensor") -> float:
    """Analysis->synthesis round-trip SNR, excluding filter edge artefacts."""
    subbands = pqmf.analysis(x)
    x_hat = pqmf.synthesis(subbands)
    trim = 31  # taps // 2
    error = x[..., trim:-trim] - x_hat[..., trim:-trim]
    snr = 10 * torch.log10(torch.sum(x[..., trim:-trim] ** 2) / torch.sum(error**2))
    return float(snr)


def _legacy_buggy_coefficients():
    """Pre-2026-08 (buggy) PQMF coefficients, from the library.

    Every MB-iSTFT checkpoint shipped before the v9 fix was trained against
    this bank and restores these values via state_dict. The generator lives in
    ``piper_train.vits.mb_istft.legacy_pqmf_coefficients`` so that
    ``piper_train.tools.detect_pqmf_variant`` can use the same reference
    (issue #1444). Do NOT use for new banks.
    """
    from piper_train.vits.mb_istft import legacy_pqmf_coefficients

    return legacy_pqmf_coefficients()


@pytest.mark.unit
def test_pqmf_reconstruction_matches_canonical():
    """Near-perfect reconstruction: round-trip SNR must be >= 55 dB.

    This is the criterion the original requirements specified (residual
    aliasing at -90 dB — later wrongly relaxed to 5 dB by mistaking the buggy
    implementation's 7-8 dB for a "theoretical limit"; see root-cause doc §4
    and the ``test-threshold-relaxation`` pre-commit gate born from it).
    Band-edge tones are the sharpest probe: harmonics crossing
    2756/5512/8268 Hz are exactly where a broken phase term leaks mirror
    images.
    """
    import math

    from piper_train.vits.mb_istft import PQMF

    pqmf = PQMF(subbands=4)
    sr = 22050
    t = torch.arange(8192, dtype=torch.float32) / sr

    x = torch.randn(1, 1, 8192)
    assert _roundtrip_snr_db(pqmf, x) >= 55, "white-noise round-trip below 55 dB"

    for freq in (2756.25, 5512.5, 8268.75):  # PQMF band edges @ 22.05 kHz
        tone = torch.sin(2 * math.pi * freq * t).reshape(1, 1, -1)
        snr = _roundtrip_snr_db(pqmf, tone)
        assert snr >= 50, (
            f"band-edge tone {freq:.0f} Hz round-trip {snr:.1f} dB < 50 dB"
        )


@pytest.mark.unit
def test_pqmf_legacy_checkpoint_coefficients_restore():
    """Legacy (pre-fix) checkpoints must keep their trained bank behaviour.

    Buffer shapes are intentionally unchanged by the v9 fix, so loading an
    old checkpoint's state_dict restores the old (buggy) coefficients and the
    model behaves exactly as trained. This pins that compatibility contract:
    (1) legacy buffers load without shape errors, (2) the restored bank
    reproduces the legacy round-trip characteristic (~7-8 dB — NOT the
    canonical ~60 dB), proving the coefficients came from the checkpoint
    rather than the new constructor.
    """
    from piper_train.vits.mb_istft import PQMF

    pqmf = PQMF(subbands=4)
    ana, syn, ud = _legacy_buggy_coefficients()
    pqmf.load_state_dict(
        {"analysis_filter": ana, "synthesis_filter": syn, "updown_filter": ud}
    )

    torch.manual_seed(0)
    x = torch.randn(1, 1, 8192)
    snr = _roundtrip_snr_db(pqmf, x)
    assert 4 < snr < 20, (
        f"legacy coefficients should reproduce the legacy ~7-8 dB round-trip, "
        f"got {snr:.1f} dB (restore from checkpoint is broken if this is ~60 dB)"
    )


@pytest.mark.unit
def test_pqmf_analysis_output_shape():
    """analysis output shape is [B, subbands, T // subbands]."""
    from piper_train.vits.mb_istft import PQMF

    pqmf = PQMF(subbands=4)
    x = torch.randn(2, 1, 8192)
    out = pqmf.analysis(x)
    assert out.shape == (2, 4, 2048)


@pytest.mark.unit
def test_pqmf_synthesis_output_shape():
    """synthesis output shape is [B, 1, T_sub * subbands]."""
    from piper_train.vits.mb_istft import PQMF

    pqmf = PQMF(subbands=4)
    x = torch.randn(2, 4, 2048)
    out = pqmf.synthesis(x)
    assert out.shape == (2, 1, 8192)


@pytest.mark.unit
def test_pqmf_buffers_registered():
    """analysis_filter, synthesis_filter, updown_filter are registered buffers."""
    from piper_train.vits.mb_istft import PQMF

    pqmf = PQMF()
    buffers = dict(pqmf.named_buffers())
    assert "analysis_filter" in buffers
    assert "synthesis_filter" in buffers
    assert "updown_filter" in buffers
    # No trainable parameters
    assert len(list(pqmf.parameters())) == 0


@pytest.mark.unit
def test_pqmf_batch_processing():
    """Batch size > 1 produces correct output shape after round-trip."""
    from piper_train.vits.mb_istft import PQMF

    pqmf = PQMF()
    x = torch.randn(4, 1, 4096)
    subbands = pqmf.analysis(x)
    x_hat = pqmf.synthesis(subbands)
    assert x_hat.shape == (4, 1, 4096)


_PQMF_BUFFERS = ("analysis_filter", "synthesis_filter", "updown_filter")


def _legacy_source_checkpoint(tmp_path, make_vits_model):
    """A tiny Lightning checkpoint whose shared PQMF holds the legacy bank.

    It stands in for the published zs-v1 ``base.ckpt`` / ``tsukuyomi.ckpt``
    (issue #1444): both store the bank under ``model_g.dec.pqmf.*`` and
    ``pqmf.*``, bit-identical to ``legacy_pqmf_coefficients()``, so CI needs
    no download.
    """
    import pytorch_lightning as pl

    torch.manual_seed(0)
    source = make_vits_model(num_speakers=2)
    ana, syn, ud = _legacy_buggy_coefficients()
    source.pqmf.load_state_dict(
        {"analysis_filter": ana, "synthesis_filter": syn, "updown_filter": ud}
    )
    sd = source.state_dict()
    assert all(
        f"{p}{n}" in sd for p in ("model_g.dec.pqmf.", "pqmf.") for n in _PQMF_BUFFERS
    )
    path = tmp_path / "legacy.ckpt"
    torch.save(
        {
            "state_dict": sd,
            "hyper_parameters": dict(source.hparams),
            "pytorch-lightning_version": pl.__version__,
        },
        path,
    )
    return path, sd


def _load_by_multispeaker_finetune(path, sd, make_vits_model):
    """``--resume-from-multispeaker-checkpoint`` (Template B fine-tune)."""
    from piper_train import __main__ as train_main

    model = make_vits_model(num_speakers=1)
    _assert_bank(model, "canonical")  # the load, not the constructor, sets it
    train_main.load_multispeaker_checkpoint(str(path), model)
    return model


def _load_by_load_from_checkpoint(path, sd, make_vits_model):
    """``VitsModel.load_from_checkpoint`` (export_onnx / infer)."""
    from piper_train.vits.lightning import VitsModel

    return VitsModel.load_from_checkpoint(str(path), dataset=None, strict=False)


def _load_by_single_speaker_transfer(path, sd, make_vits_model):
    """``--resume_from_single_speaker_checkpoint``: only ``model_g`` is copied."""
    from piper_train import __main__ as train_main

    model = make_vits_model(num_speakers=2)
    _assert_bank(model, "canonical")
    g_dict = {
        k[len("model_g.") :]: v for k, v in sd.items() if k.startswith("model_g.")
    }
    train_main.load_state_dict(model.model_g, g_dict)
    return model


def _assert_bank(model, variant):
    from piper_train.vits.mb_istft import PQMF

    if variant == "legacy":
        expected = dict(zip(_PQMF_BUFFERS, _legacy_buggy_coefficients(), strict=True))
    else:
        expected = PQMF(subbands=4).state_dict()
    assert model.model_g.dec.pqmf is model.pqmf, "decoder and loss PQMF diverged"
    state = model.state_dict()
    for prefix in ("model_g.dec.pqmf.", "pqmf."):
        for name in _PQMF_BUFFERS:
            assert torch.equal(state[prefix + name], expected[name]), (
                f"{prefix}{name} is not the {variant} bank"
            )


@pytest.mark.unit
@pytest.mark.parametrize(
    "load",
    [
        _load_by_multispeaker_finetune,
        _load_by_load_from_checkpoint,
        _load_by_single_speaker_transfer,
    ],
    ids=["multispeaker-finetune", "load_from_checkpoint", "single-speaker-transfer"],
)
def test_legacy_bank_survives_every_checkpoint_load_path(
    tmp_path, make_vits_model, load
):
    """Each entry that loads a checkpoint keeps its legacy bank (issue #1444).

    The published MB-iSTFT checkpoints were all trained against the legacy
    bank. The fine-tune and export paths load with ``strict=False``, so if the
    PQMF buffers stopped being restored (for example ``persistent=False``),
    the keys would be dropped as "unexpected" without an error and the model
    would silently get the canonical bank its decoder was never trained for.
    The decoder (synthesis) and the sub-band loss target (analysis) share one
    module and must both carry the checkpoint's bank.
    """
    path, sd = _legacy_source_checkpoint(tmp_path, make_vits_model)
    model = load(path, sd, make_vits_model)
    _assert_bank(model, "legacy")

    from piper_train.vits.mb_istft import PQMF

    reference = PQMF(subbands=4)
    reference.load_state_dict(
        dict(zip(_PQMF_BUFFERS, _legacy_buggy_coefficients(), strict=True))
    )
    torch.manual_seed(1)
    y = torch.randn(1, 1, 4096)
    with torch.no_grad():
        assert torch.equal(model.pqmf.analysis(y), reference.analysis(y))
